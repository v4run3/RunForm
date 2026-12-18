"""FastAPI Backend Server for RunForm.

Provides REST endpoints for account-based running-form analysis, saved results,
and media/report downloads.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
import secrets
import shutil
import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from threading import BoundedSemaphore, Lock
from typing import Any, Iterator, Literal
from uuid import UUID

import cv2
import numpy as np
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.concurrency import run_in_threadpool
from starlette.websockets import WebSocketDisconnect

from runform.pose.acquisition import ImageQualityConfig, assess_frame, prepare_frame
from runform.pose.live import LivePosePreview
from runform.pose.service import (
    analyze_pose_frame_image,
    analyze_pose_video_file,
    encode_frame_as_data_url,
    frame_metrics_to_dict,
    summary_to_dict,
)
from runform.pose.signals import VIEWS

app = FastAPI(
    title="RunForm API",
    description="Video-based running-form and movement analysis",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_analysis_slots = BoundedSemaphore(2)
_preview_slots = BoundedSemaphore(1)
_progress_lock = Lock()
_secret_lock = Lock()
_progress: dict[UUID, tuple[float, dict]] = {}
DATA_DIR = Path("data")
DB_PATH = DATA_DIR / "runform.db"
MEDIA_DIR = DATA_DIR / "user_media"
POSE_MEDIA_DIR = DATA_DIR / "pose_media"
SECRET_PATH = DATA_DIR / ".auth_secret"
TOKEN_TTL_SECONDS = 60 * 60 * 24 * 7

DATA_DIR.mkdir(parents=True, exist_ok=True)
MEDIA_DIR.mkdir(parents=True, exist_ok=True)
POSE_MEDIA_DIR.mkdir(parents=True, exist_ok=True)


@contextmanager
def db() -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def init_db() -> None:
    with db() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                created_at INTEGER NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS runner_profiles (
                user_id TEXT PRIMARY KEY,
                height_cm REAL,
                weight_kg REAL,
                FOREIGN KEY(user_id) REFERENCES users(id)
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS analyses (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                filename TEXT NOT NULL,
                created_at INTEGER NOT NULL,
                source_type TEXT NOT NULL,
                summary_json TEXT NOT NULL,
                feedback_json TEXT NOT NULL,
                video_path TEXT NOT NULL,
                report_path TEXT NOT NULL,
                FOREIGN KEY(user_id) REFERENCES users(id)
            )
            """
        )


init_db()


def get_secret() -> bytes:
    with _secret_lock:
        if not SECRET_PATH.exists():
            SECRET_PATH.write_text(secrets.token_urlsafe(48), encoding="utf-8")
        return SECRET_PATH.read_text(encoding="utf-8").strip().encode("utf-8")


def b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("utf-8").rstrip("=")


def b64url_decode(data: str) -> bytes:
    padding = "=" * (-len(data) % 4)
    return base64.urlsafe_b64decode(data + padding)


def hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    rounds = 210_000
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), rounds)
    return f"pbkdf2_sha256${rounds}${salt}${digest.hex()}"


def verify_password(password: str, password_hash: str) -> bool:
    try:
        algorithm, rounds, salt, expected = password_hash.split("$", 3)
        if algorithm != "pbkdf2_sha256":
            return False
        digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), int(rounds))
        return hmac.compare_digest(digest.hex(), expected)
    except ValueError:
        return False


def create_token(user_id: str) -> str:
    payload = {
        "sub": user_id,
        "exp": int(time.time()) + TOKEN_TTL_SECONDS,
        "nonce": secrets.token_urlsafe(12),
    }
    payload_b64 = b64url_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    signature = hmac.new(get_secret(), payload_b64.encode("utf-8"), hashlib.sha256).digest()
    return f"{payload_b64}.{b64url_encode(signature)}"


def read_token(token: str) -> str:
    try:
        payload_b64, signature_b64 = token.split(".", 1)
        expected = hmac.new(get_secret(), payload_b64.encode("utf-8"), hashlib.sha256).digest()
        if not hmac.compare_digest(b64url_decode(signature_b64), expected):
            raise ValueError("bad signature")
        payload = json.loads(b64url_decode(payload_b64))
        if int(payload.get("exp", 0)) < int(time.time()):
            raise ValueError("expired")
        return str(payload["sub"])
    except Exception as exc:
        raise HTTPException(status_code=401, detail="Invalid or expired session") from exc


def current_user(authorization: str | None = Header(default=None)) -> dict[str, str]:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Login required")
    user_id = read_token(authorization.removeprefix("Bearer ").strip())
    with db() as conn:
        user = conn.execute("SELECT id, name, email FROM users WHERE id = ?", (user_id,)).fetchone()
    if user is None:
        raise HTTPException(status_code=401, detail="User no longer exists")
    return {"id": user["id"], "name": user["name"], "email": user["email"]}


class AuthRequest(BaseModel):
    name: str | None = None
    email: str
    password: str


class RunnerMeasurements(BaseModel):
    model_config = ConfigDict(extra="forbid")

    height_cm: float | None = Field(strict=True, ge=30, le=300)
    weight_kg: float | None = Field(strict=True, ge=2, le=700)


class RunnerProfile(RunnerMeasurements):
    bmi: float | None


def runner_profile(height_cm: float | None, weight_kg: float | None) -> RunnerProfile:
    bmi = round(weight_kg / (height_cm / 100) ** 2, 1) if height_cm is not None and weight_kg is not None else None
    return RunnerProfile(height_cm=height_cm, weight_kg=weight_kg, bmi=bmi)


class FrameAnalysisRequest(BaseModel):
    image_base64: str
    frame_idx: int = 0
    enhancement_filter: str = "none"
    enhancement_strength: float = 1.0


class EnhancePreviewRequest(BaseModel):
    image_base64: str
    filter_type: str | list[str] = "unblur"
    strength: float = 1.0
    strengths: dict[str, float] | None = None


class MeasurementResponse(BaseModel):
    name: str
    value: float | None
    unit: str
    definition: str
    status: Literal["available", "unavailable"]
    valid_sample_count: int
    coverage: float
    reliability: str
    unavailable_reason: str | None
    statistics: dict[str, float] | None


class MLPredictionResponse(BaseModel):
    target: str
    predicted_class: Literal["present", "absent"] | None
    score: float | None
    score_type: Literal["uncalibrated_model_score"] | None
    status: Literal["available", "unavailable"]
    supporting_features: list[dict[str, Any]]
    analysis_interval: tuple[float, float] | None
    model_version: str | None
    unavailable_reason: str | None
    explanation: str | None = None


class MovementFeatureResponse(BaseModel):
    reference_difference: float | None = None
    shap_contribution: float | None = None
    name: str
    unit: str
    definition: str
    value: float
    reference_mean: float
    standard_deviations: float
    score_difference: float


class MovementComparisonResponse(BaseModel):
    feature_schema_version: str | None = None
    reference_percentile: float | None = None
    shap_baseline: float | None = None
    model_name: str | None
    model_version: str | None
    dataset_version: str
    prediction_status: Literal["available", "unavailable"]
    predicted_labels: list[str]
    prediction_probabilities: dict[str, float]
    reliability_information: dict[str, Any]
    supporting_features: list[MovementFeatureResponse]
    unavailable_reason: str | None
    deviation_score: float | None
    score_type: str | None
    reference_median: float | None
    reference_count: int | None


class MLAssessmentResponse(BaseModel):
    movement_comparison: MovementComparisonResponse | None = None
    status: Literal["available", "unavailable"]
    model_version: str | None
    supported_targets: list[str]
    predictions: list[MLPredictionResponse]
    measurement_quality: dict[str, Any]
    warnings: list[str]
    limitations: list[str]


class AnalysisResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    analysis_id: UUID
    video_id: UUID
    analysis_status: Literal["insufficient_data", "measurements_only", "estimated_running_gait"] | None = None
    biomechanical_metrics: dict[str, MeasurementResponse] | None = None
    time_series: dict[str, list[tuple[float, float | None]]] | None = None
    output_artifacts: dict[str, str]
    ml_assessment: MLAssessmentResponse | None = None


@app.get("/api/health")
def health_check() -> dict[str, str]:
    return {"status": "healthy", "service": "RunForm API"}


@app.websocket("/api/pose-preview")
async def pose_preview_socket(socket: WebSocket):
    view = socket.query_params.get("view", "unknown")
    direction = socket.query_params.get("direction", "unknown")
    if view not in VIEWS or direction not in {"unknown", "left", "right"}:
        await socket.close(code=1008)
        return
    if not _preview_slots.acquire(blocking=False):
        await socket.close(code=1013)
        return
    preview = LivePosePreview(view, direction)
    try:
        await socket.accept()
        origin = time.monotonic()
        while True:
            encoded = await asyncio.wait_for(socket.receive_bytes(), timeout=15)
            if len(encoded) > 256_000:
                await socket.close(code=1009)
                return
            sample = await run_in_threadpool(preview.process, encoded, time.monotonic() - origin)
            await socket.send_json(sample)
    except WebSocketDisconnect:
        pass
    except asyncio.TimeoutError:
        await socket.close(code=1000)
    except ValueError:
        await socket.close(code=1007)
    finally:
        await run_in_threadpool(preview.close)
        _preview_slots.release()


@app.post("/api/auth/register")
def register(payload: AuthRequest) -> dict[str, Any]:
    email = payload.email.strip().lower()
    name = (payload.name or email.split("@", 1)[0]).strip()
    if not email or "@" not in email:
        raise HTTPException(status_code=400, detail="Enter a valid email address")
    if len(payload.password) < 6:
        raise HTTPException(status_code=400, detail="Password must be at least 6 characters")

    user_id = str(uuid.uuid4())
    try:
        with db() as conn:
            conn.execute(
                "INSERT INTO users (id, name, email, password_hash, created_at) VALUES (?, ?, ?, ?, ?)",
                (user_id, name, email, hash_password(payload.password), int(time.time())),
            )
    except sqlite3.IntegrityError as exc:
        raise HTTPException(status_code=409, detail="An account with this email already exists") from exc

    return {"token": create_token(user_id), "user": {"id": user_id, "name": name, "email": email}}


@app.post("/api/auth/login")
def login(payload: AuthRequest) -> dict[str, Any]:
    email = payload.email.strip().lower()
    with db() as conn:
        user = conn.execute("SELECT id, name, email, password_hash FROM users WHERE email = ?", (email,)).fetchone()
    if user is None or not verify_password(payload.password, user["password_hash"]):
        raise HTTPException(status_code=401, detail="Incorrect email or password")
    return {
        "token": create_token(user["id"]),
        "user": {"id": user["id"], "name": user["name"], "email": user["email"]},
    }


@app.get("/api/auth/me")
def me(user: dict[str, str] = Depends(current_user)) -> dict[str, str]:
    return user


@app.get("/api/profile")
def get_runner_profile(user: dict[str, str] = Depends(current_user)) -> RunnerProfile:
    with db() as conn:
        row = conn.execute(
            "SELECT height_cm, weight_kg FROM runner_profiles WHERE user_id = ?", (user["id"],)
        ).fetchone()
    return runner_profile(row["height_cm"], row["weight_kg"]) if row else runner_profile(None, None)


@app.put("/api/profile")
def update_runner_profile(
    measurements: RunnerMeasurements, user: dict[str, str] = Depends(current_user)
) -> RunnerProfile:
    height, weight = measurements.height_cm, measurements.weight_kg
    with db() as conn:
        if height is None and weight is None:
            conn.execute("DELETE FROM runner_profiles WHERE user_id = ?", (user["id"],))
        else:
            conn.execute(
                """
                INSERT INTO runner_profiles (user_id, height_cm, weight_kg) VALUES (?, ?, ?)
                ON CONFLICT(user_id) DO UPDATE SET height_cm = excluded.height_cm, weight_kg = excluded.weight_kg
                """,
                (user["id"], height, weight),
            )
    return runner_profile(height, weight)


@app.post("/api/analyze-frame")
def analyze_frame_endpoint(payload: FrameAnalysisRequest) -> dict[str, Any]:
    result = pose_analysis_frame_endpoint(payload)
    metrics = result["metrics"]
    left, right = metrics["left_knee_angle"], metrics["right_knee_angle"]
    return {
        **result,
        "timestamp_sec": metrics["timestamp"],
        "primary_strike": "unknown",
        "metrics": {
            **metrics,
            "knee_flexion_left": 180 - left if left is not None else None,
            "knee_flexion_right": 180 - right if right is not None else None,
        },
    }


@app.post("/api/analyze-video", response_model=AnalysisResponse, response_model_exclude_unset=True)
def analyze_video_endpoint(
    file: UploadFile = File(...),
    camera_view: str = Form("unknown"),
    facing_direction: str = Form("unknown"),
    enhancement_filter: str = Form("none"),
    enhancement_strength: float = Form(1.0),
    enhancement_strengths: str = Form("{}"),
    source_type: Literal["upload", "camera"] = Form("upload"),
    progress_id: UUID | None = Form(None),
    user: dict[str, str] = Depends(current_user),
) -> dict[str, Any]:
    return analyze_upload(file, camera_view, facing_direction, enhancement_filter,
                          enhancement_strength, enhancement_strengths, progress_id, user, source_type)



@app.get("/api/analyses")
def list_analyses(user: dict[str, str] = Depends(current_user)) -> list[dict[str, Any]]:
    with db() as conn:
        rows = conn.execute(
            """
            SELECT id, filename, created_at, source_type, summary_json, feedback_json
            FROM analyses
            WHERE user_id = ?
            ORDER BY created_at DESC
            """,
            (user["id"],),
        ).fetchall()
    return [
        {
            "id": row["id"],
            "filename": row["filename"],
            "created_at": row["created_at"],
            "source_type": row["source_type"],
            "summary": json.loads(row["summary_json"]),
            "feedback": json.loads(row["feedback_json"]),
            "annotated_video_url": f"/api/analyses/{row['id']}/video",
            "report_download_url": f"/api/analyses/{row['id']}/report",
            "export_download_url": (
                f"/api/analyses/{row['id']}/artifacts/measurements"
                if json.loads(row["summary_json"]).get("analysis_status") else None
            ),
        }
        for row in rows
    ]


def get_owned_analysis(analysis_id: str, user: dict[str, str]) -> sqlite3.Row:
    with db() as conn:
        row = conn.execute(
            "SELECT * FROM analyses WHERE id = ? AND user_id = ?",
            (analysis_id, user["id"]),
        ).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="Analysis not found")
    return row


@app.get("/api/analyses/{analysis_id}/video")
def get_analysis_video(
    analysis_id: str, authorization: str | None = Header(None),
    expires: int | None = None, access: str | None = None,
):
    if access and expires and expires >= time.time() and hmac.compare_digest(
        access.encode(), playback_token(analysis_id, expires).encode()
    ):
        with db() as conn:
            row = conn.execute("SELECT video_path FROM analyses WHERE id = ?", (analysis_id,)).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="Analysis not found")
    else:
        row = get_owned_analysis(analysis_id, current_user(authorization))
    return analysis_video_response(analysis_id, row)


def analysis_video_response(analysis_id, row):
    video_path = Path(row["video_path"])
    if not video_path.is_file():
        raise HTTPException(status_code=404, detail="Processed video not found")
    return FileResponse(
        path=video_path,
        media_type="video/mp4",
        filename=f"runform_{analysis_id}.mp4",
        headers={"Accept-Ranges": "bytes"},
    )


@app.get("/api/analyses/{analysis_id}/report")
def get_analysis_report(analysis_id: str, user: dict[str, str] = Depends(current_user)):
    row = get_owned_analysis(analysis_id, user)
    report_path = Path(row["report_path"])
    if not report_path.exists():
        raise HTTPException(status_code=404, detail="Report not found")
    return FileResponse(path=report_path, media_type="application/json", filename=f"runform_{analysis_id}.json")


@app.get("/api/video/{video_id}")
def get_processed_video(video_id: str, user: dict[str, str] = Depends(current_user)):
    return analysis_video_response(video_id, get_owned_analysis(video_id, user))


# ---------------------------------------------------------------------------
@app.get("/api/analysis-progress/{progress_id}")
def analysis_progress(progress_id: UUID):
    with _progress_lock:
        status = _progress.get(progress_id)
    return status[1] if status else {"stage": "uploading"}


def playback_token(analysis_id: str, expiry: int) -> str:
    message = f"playback:{analysis_id}:{expiry}".encode()
    return hmac.new(get_secret(), message, hashlib.sha256).hexdigest()


def analyze_upload(file, camera_view, facing_direction, enhancement_filter,
                   enhancement_strength, enhancement_strengths, progress_id, user=None, source_type="upload"):
    if not file.filename:
        raise HTTPException(status_code=400, detail="No video file provided.")
    try:
        strengths = json.loads(enhancement_strengths)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail="Invalid enhancement intensity values.") from exc
    if not isinstance(strengths, dict):
        raise HTTPException(status_code=400, detail="Per-filter intensity values must be an object.")
    analysis_id = str(uuid.uuid4())
    directory = MEDIA_DIR / user["id"] / analysis_id if user else POSE_MEDIA_DIR / analysis_id
    filename = Path(file.filename).name
    input_path = directory / f"source_{filename}"
    output_path = directory / "annotated.mp4"
    report_path = directory / "report.json"
    export_path = directory / "measurements.zip"
    temporal_path = directory / "temporal_windows.csv"

    def progress(stage, processed, total):
        if progress_id is None:
            return
        with _progress_lock:
            _progress[progress_id] = (time.monotonic(), {
                "stage": stage, "processed_frames": processed, "reported_frames": total,
            })

    if file.size is not None and file.size > 150 * 1024**2:
        raise HTTPException(status_code=413, detail="Video uploads are limited to 150 MB.")
    if not _analysis_slots.acquire(blocking=False):
        raise HTTPException(status_code=503, detail="Analysis workers are busy. Try again when a slot is available.")
    if progress_id is not None:
        with _progress_lock:
            for key, (updated, status) in list(_progress.items()):
                if status["stage"] in {"complete", "failed"} and time.monotonic() - updated > 300:
                    del _progress[key]
    finished = False
    try:
        progress("validating_video", None, None)
        directory.mkdir(parents=True)
        with input_path.open("wb") as handle:
            shutil.copyfileobj(file.file, handle)
        result = analyze_pose_video_file(
            input_path=input_path, output_path=output_path, temporal_csv_path=temporal_path, export_path=export_path,
            camera_view=camera_view, facing_direction=facing_direction, enhancement_filter=enhancement_filter,
            enhancement_strength=enhancement_strength, enhancement_strengths=strengths, progress=progress,
            analysis_id=analysis_id,
        )
        base = f"/api/analyses/{analysis_id}"
        if user:
            expiry = int(time.time()) + 3600
            stable_video_url = f"{base}/video"
            video_url = f"{stable_video_url}?expires={expiry}&access={playback_token(analysis_id, expiry)}"
            temporal_url = f"{base}/artifacts/windows"
            export_url = f"{base}/artifacts/measurements"
            report_url = f"{base}/report"
        else:
            video_url = stable_video_url = f"/api/pose-video/{analysis_id}"
            temporal_url = f"/api/pose-temporal-csv/{analysis_id}"
            export_url = f"/api/pose-export/{analysis_id}"
            report_url = f"/api/pose-report/{analysis_id}"
        summary = summary_to_dict(result.summary)
        summary.update(total_frames=result.summary.frames_processed, fps=result.fps)
        structured = result.report or {}
        if structured:
            summary.update(duration_sec=structured["video_metadata"]["duration_sec"],
                           camera_view=structured["camera_view"]["value"],
                           analysis_status=structured["analysis_status"],
                           valid_cycle_count=structured["gait_cycles"]["count"])
        feedback = {"observations": summary["observations"]}
        temporal = result.temporal_analysis.to_dict() if result.temporal_analysis else None
        if temporal and len(temporal["windows"]) > 60:
            temporal["windows"] = temporal["windows"][:60]
            temporal["windows_preview"] = True
        response = {
            **structured, "analysis_id": analysis_id, "video_id": analysis_id, "video_url": video_url,
            "annotated_video_url": video_url, "temporal_csv_url": temporal_url,
            "report_download_url": report_url, "metrics": summary, "summary": summary, "feedback": feedback,
            "observations": summary["observations"], "temporal_analysis": temporal,
            "quality_info": result.quality_info,
            "output_artifacts": {"overlay_video": video_url, "report": report_url, "measurements": export_url,
                                 "temporal_windows": temporal_url},
        }
        saved = {**response, "video_url": stable_video_url, "annotated_video_url": stable_video_url,
                 "output_artifacts": {**response["output_artifacts"], "overlay_video": stable_video_url}}
        report_path.write_text(json.dumps(saved, allow_nan=False, indent=2), encoding="utf-8")
        if user:
            with db() as conn:
                conn.execute(
                    """INSERT INTO analyses
                    (id, user_id, filename, created_at, source_type, summary_json, feedback_json, video_path, report_path)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (analysis_id, user["id"], filename, int(time.time()), source_type, json.dumps(summary),
                     json.dumps(feedback), str(output_path), str(report_path)),
                )
        finished = True
        progress("complete", None, None)
        return response
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except (OSError, RuntimeError, cv2.error) as exc:
        raise HTTPException(status_code=500, detail="The server could not process or render the video.") from exc
    finally:
        _analysis_slots.release()
        input_path.unlink(missing_ok=True)
        if not finished:
            progress("failed", None, None)
            shutil.rmtree(directory, ignore_errors=True)


@app.post("/api/pose-analysis", response_model=AnalysisResponse, response_model_exclude_unset=True)
def pose_analysis_endpoint(
    file: UploadFile = File(...),
    camera_view: str = Form("unknown"),
    facing_direction: str = Form("unknown"),
    enhancement_filter: str = Form("none"),
    enhancement_strength: float = Form(1.0),
    enhancement_strengths: str = Form("{}"),
    progress_id: UUID | None = Form(None),
) -> dict[str, Any]:
    """Compatibility endpoint for standalone MediaPipe clients."""
    return analyze_upload(file, camera_view, facing_direction, enhancement_filter, enhancement_strength,
                          enhancement_strengths, progress_id)


@app.get("/api/analyses/{analysis_id}/artifacts/{artifact}")
def get_owned_artifact(analysis_id: str, artifact: Literal["measurements", "windows"],
                       user: dict[str, str] = Depends(current_user)):
    record = get_owned_analysis(analysis_id, user)
    return artifact_response(Path(record["report_path"]).parent, artifact)


@app.get("/api/pose-export/{analysis_id}")
def get_pose_export(analysis_id: UUID):
    return artifact_response(POSE_MEDIA_DIR / str(analysis_id), "measurements")


@app.get("/api/pose-report/{analysis_id}")
def get_pose_report(analysis_id: UUID):
    path = POSE_MEDIA_DIR / str(analysis_id) / "report.json"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Report not found")
    return FileResponse(path, media_type="application/json", filename="runform_report.json")


def artifact_response(directory, artifact):
    name, media_type = {
        "measurements": ("measurements.zip", "application/zip"),
        "windows": ("temporal_windows.csv", "text/csv"),
    }[artifact]
    path = directory / name
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Artifact not found")
    return FileResponse(path, media_type=media_type, filename=f"runform_{name}")



@app.get("/api/pose-video/{analysis_id}")
def get_pose_video(analysis_id: str):
    """Serve the annotated video produced by the MediaPipe pose analysis."""
    video_path = POSE_MEDIA_DIR / analysis_id / "annotated.mp4"
    if not video_path.exists():
        raise HTTPException(status_code=404, detail="Annotated video not found")
    return FileResponse(
        path=video_path,
        media_type="video/mp4",
        filename=f"runform_pose_{analysis_id}.mp4",
        headers={"Accept-Ranges": "bytes"},
    )


@app.get("/api/pose-temporal-csv/{analysis_id}")
def get_pose_temporal_csv(analysis_id: str):
    """Serve the CSV file containing temporal movement features for each time window."""
    csv_path = POSE_MEDIA_DIR / analysis_id / "temporal_windows.csv"
    if not csv_path.exists():
        raise HTTPException(status_code=404, detail="Temporal features CSV not found")
    return FileResponse(
        path=csv_path,
        media_type="text/csv",
        filename=f"runform_temporal_{analysis_id}.csv",
    )


@app.post("/api/pose-analysis-frame")
def pose_analysis_frame_endpoint(payload: FrameAnalysisRequest) -> dict[str, Any]:
    """Analyze a single frame using MediaPipe pose detection with optional quality enhancement.

    Returns annotated image, per-frame metrics, and pose detection status.
    This is independent of the existing YOLO pipeline.
    """
    try:
        header_split = payload.image_base64.split(",")
        encoded_data = header_split[-1]
        img_bytes = base64.b64decode(encoded_data)
        np_arr = np.frombuffer(img_bytes, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        if frame is None:
            raise HTTPException(status_code=400, detail="Invalid image data")

        frame_metrics, annotated = analyze_pose_frame_image(
            frame,
            frame_index=payload.frame_idx,
            enhancement_filter=payload.enhancement_filter,
            enhancement_strength=payload.enhancement_strength,
        )

        annotated_b64 = encode_frame_as_data_url(annotated) if annotated is not None else ""
        metrics_dict = frame_metrics_to_dict(frame_metrics)

        return {
            "frame_index": payload.frame_idx,
            "annotated_image": annotated_b64,
            "pose_detected": frame_metrics.pose_detected,
            "metrics": metrics_dict,
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.post("/api/pose-enhance-preview")
def pose_enhance_preview_endpoint(payload: EnhancePreviewRequest) -> dict[str, Any]:
    """Generate an enhanced preview of a single frame with quality diagnostics."""
    try:
        header_split = payload.image_base64.split(",")
        encoded_data = header_split[-1]
        img_bytes = base64.b64decode(encoded_data)
        np_arr = np.frombuffer(img_bytes, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        if frame is None:
            raise HTTPException(status_code=400, detail="Invalid image data")

        config = ImageQualityConfig()
        init_metrics = assess_frame(frame, config)
        filters = payload.filter_type if isinstance(payload.filter_type, list) else payload.filter_type.split(",")
        enhanced, _ = prepare_frame(
            frame, init_metrics, filters, payload.strength, payload.strengths or {}, config,
        )
        enh_metrics = assess_frame(enhanced, config)

        enhanced_b64 = encode_frame_as_data_url(enhanced)

        sharpness_diff = 0.0
        if init_metrics.blur_score > 0:
            sharpness_diff = round(((enh_metrics.blur_score - init_metrics.blur_score) / init_metrics.blur_score) * 100.0, 1)

        return {
            "filter_type": payload.filter_type,
            "strength": payload.strength,
            "strengths": payload.strengths or {},
            "enhanced_image": enhanced_b64,
            "initial_quality": init_metrics.to_dict(),
            "enhanced_quality": enh_metrics.to_dict(),
            "sharpness_improvement_pct": sharpness_diff,
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e
