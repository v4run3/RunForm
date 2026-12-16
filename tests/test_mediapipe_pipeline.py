"""Geometry, signal handling and end-to-end checks for the active pipeline."""

from __future__ import annotations

import csv
import io
import json
import sqlite3
from pathlib import Path
from uuid import uuid4
from zipfile import ZipFile

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from runform import api
from runform.pose.acquisition import ImageQualityConfig, VideoClock, assess_frame, prepare_frame
from runform.pose.biomechanics import extract_features, statistics
from runform.pose.gait import (
    GaitConfig,
    analyze_gait,
    cadence_from_intervals,
    normalize_cycle,
    phase_comparison,
)
from runform.pose.offline import DecodedClip
from runform.pose.service import analyze_pose_video_file
from runform.pose.signals import (
    INDEX,
    SignalConfig,
    assess_view,
    frontal_torso_conflicts,
    smooth_trajectories,
    validate_trajectory,
)


def test_decoder_time_and_nominal_fallback():
    clock = VideoClock(25)
    assert [clock.timestamp(ms) for ms in [200, 240, 310, 310, 410]] == pytest.approx([0, .04, .11, .15, .21])
    assert clock.fallback_frames == 1
    with pytest.raises(ValueError, match="timestamps"):
        missing = VideoClock(float("nan"))
        missing.timestamp(0)
        missing.timestamp(0)
    malformed = VideoClock(30_000)
    assert malformed.reported_fps == 30_000
    assert malformed.fps is None
    assert [malformed.timestamp(ms) for ms in [0, 33, 67]] == pytest.approx([0, .033, .067])
    with pytest.raises(ValueError, match="timestamps"):
        malformed.timestamp(67)


def test_pixel_geometry_and_view_gate():
    raw = np.full((1, 33, 8), np.nan)
    for joint, coordinates in {
        "left_shoulder": (.55, .20), "left_hip": (.50, .40), "left_knee": (.50, .60),
        "left_ankle": (.55, .65),
    }.items():
        raw[0, INDEX[joint], :5] = (*coordinates, 0, .95, .99)
    cfg = SignalConfig()
    for width, expected in ((100, 135), (200, 116.565)):
        pixels, valid, _ = validate_trajectory(raw, np.array([[width, 100]]), np.array([0]), np.array([1]), cfg)
        points = np.where(valid[..., None], pixels, np.nan)
        side, _ = extract_features(points, "side", "right", cfg)
        left, _ = extract_features(points, "side", "left", cfg)
        front, reasons = extract_features(points, "front", "right", cfg)
        assert side["left_knee_angle"][0] == pytest.approx(expected, abs=.002)
        assert side["left_knee_flexion"][0] == pytest.approx(180 - expected, abs=.002)
        assert side["forward_lean"][0] == -left["forward_lean"][0] > 0
        assert np.isnan(front["left_knee_flexion"][0])
        assert "side" in reasons["left_knee_flexion"]
    raw[0, INDEX["left_ankle"], 4] = .2
    assert not validate_trajectory(raw, np.array([[100, 100]]), np.array([0]), np.array([1]), cfg)[1][0, INDEX["left_ankle"]]


def test_camera_view_change_and_override():
    pts = np.full((60, 33, 2), np.nan)
    for name, xy in {
        "left_shoulder": (100, 100), "right_shoulder": (40, 100),
        "left_hip": (95, 160), "right_hip": (45, 160),
    }.items():
        pts[:, INDEX[name]] = xy
    observed = np.isfinite(pts).all(axis=2)
    t = np.arange(60) / 25
    args = (pts, pts, observed, t)
    assert assess_view(*args, "unknown", "unknown", SignalConfig())[0]["value"] == "front"
    assert assess_view(*args, "rear", "unknown", SignalConfig())[0]["source"] == "override"
    pts[25:, :, 0] *= -1
    report, _ = assess_view(*args, "front", "unknown", SignalConfig())
    assert report["changed"] and report["value"] == "unknown"


def test_tracking_distinguishes_hip_visibility_from_a_true_jump():
    raw = np.full((4, 33, 8), np.nan)
    raw[0, INDEX["left_hip"], :5] = (.18, .55, 0, .99, .99)
    raw[0, INDEX["left_shoulder"], :5] = (.18, .35, 0, .99, .99)
    raw[1:, INDEX["right_hip"], :5] = [(.8, .55, 0, .99, .99), (.4, .55, 0, .99, .99), (.4, .55, 0, .99, .99)]
    raw[1:, INDEX["right_shoulder"], :5] = [(.8, .35, 0, .99, .99), (.4, .35, 0, .99, .99), (.4, .35, 0, .99, .99)]
    _, valid, rejected = validate_trajectory(
        raw, np.tile([100, 100], (4, 1)), np.arange(4) / 30, np.ones(4), SignalConfig(),
    )
    assert valid[1, INDEX["right_hip"]]
    assert rejected.all(axis=1).tolist() == [False, False, True, False]


def test_side_view_direction_uses_the_visible_shoulder_and_hip():
    points = np.full((12, 33, 2), np.nan)
    for name, position in {
        "left_shoulder": (40, 30), "left_hip": (36, 75), "left_ear": (40, 15), "nose": (49, 17),
    }.items():
        points[:, INDEX[name]] = position
    visible = np.isfinite(points).all(axis=2)
    view, direction = assess_view(points, points, visible, np.arange(12) / 30, "side", "unknown", SignalConfig())
    assert view["source"] == "override" and direction["source"] == "automatic"
    assert direction["value"] == "right"


def test_frontal_posture_rejects_torso_label_flips_in_either_image_orientation():
    points = np.full((20, 33, 2), np.nan)
    indices = [INDEX[name] for name in ("left_shoulder", "right_shoulder", "left_hip", "right_hip")]
    points[:, indices] = [(30, 35), (65, 36), (34, 70), (63, 70)]
    points[8, indices] = [(66, 65), (31, 72), (60, 74), (39, 74)]
    points[9, indices[:2]] = [(29, 74), (65, 76)]
    points[12, indices[0]] = np.nan
    valid = np.isfinite(points).all(axis=2)

    for direction in (1, -1):
        oriented = points * [direction, 1]
        assert np.flatnonzero(frontal_torso_conflicts(oriented, valid, SignalConfig())).tolist() == [8, 9]


def test_statistics_and_smoothing_respect_missing_samples():
    values = np.array([np.nan, 1, 3, 5, np.nan])
    stats = statistics(values)
    assert stats["mean"] == stats["median"] == 3
    assert stats["std"] == pytest.approx(np.std([1, 3, 5]))
    assert stats["range_of_motion"] == 4
    assert statistics([None, np.nan]) is None
    t = np.arange(90) / 30
    trajectory = np.repeat((np.sin(2 * np.pi * 2 * t) + .4 * np.sin(2 * np.pi * 12 * t))[:, None, None], 2, axis=2)
    observed = np.ones((len(t), 1), dtype=bool)
    observed[14] = False
    observed[40:46] = False
    smoothed, filled, cutoff, segments = smooth_trajectories(trajectory, observed, t, SignalConfig())
    assert cutoff == 6 and segments == 2
    assert filled.sum() == 1 and filled[14, 0]
    assert np.isnan(smoothed[40:46]).all()
    assert np.std(np.diff(smoothed[:40, 0, 0])) < np.std(np.diff(trajectory[:40, 0, 0]))


def _synthetic_tracks(with_flight=True):
    t = np.arange(301) / 60
    points = np.zeros((len(t), 33, 2))
    for name, height in {
        "left_shoulder": 50, "right_shoulder": 50, "left_hip": 150, "right_hip": 150,
    }.items():
        points[:, INDEX[name], 1] = height
    features = {}
    for side, offset in (("left", .15), ("right", .45)):
        phase = (t - offset) % .6
        stance = .18 if with_flight else .34
        height = np.where(phase < stance, 300, 300 - 55 * np.sin(np.pi * (phase - stance) / (.6 - stance)))
        fore_aft = np.where(phase < stance, 50 - 100 * phase / stance, -50 + 100 * (phase - stance) / (.6 - stance))
        for name, adjustment in (("heel", 0), ("foot_index", -1), ("ankle", -10)):
            points[:, INDEX[f"{side}_{name}"], 0] = fore_aft
            points[:, INDEX[f"{side}_{name}"], 1] = height + adjustment
        features[f"{side}_knee_flexion"] = 60 - 40 * np.cos(2 * np.pi * phase / .6)
        features[f"{side}_elbow_angle"] = 90 + 8 * np.sin(2 * np.pi * phase / .6)
    features["pelvis_vertical"] = .1 * np.sin(2 * np.pi * t / .3)
    return points, t, features


def test_gait_derives_timing_and_phase_from_observed_trajectories():
    points, t, features = _synthetic_tracks()
    timing, cycles, events, phase, curves = analyze_gait(points, t, features, "side", "right")
    assert timing["status"] == "estimated" and timing["cadence_spm"] == pytest.approx(200, abs=3)
    assert len(cycles) >= 4 and phase["status"] == "available"
    assert phase["waveform_rmse"] < 6
    assert len(curves["left"]) == 101
    assert {event["type"] for event in events} == {"initial_contact", "toe_off"}
    assert all(c["end_frame"] > c["toe_off_frame"] > c["contact_frame"] for c in cycles)
    assert cadence_from_intervals([.25, .35]) == pytest.approx(200)
    assert normalize_cycle(np.array([0, .5, 1]), [1, 2, 3], 5).tolist() == [1, 1.5, 2, 2.5, 3]
    assert normalize_cycle(np.array([0, .5, 1]), [1, np.nan, 3]) is None
    assert phase_comparison({"left": [], "right": []}, GaitConfig())["status"] == "unavailable"


@pytest.mark.parametrize("condition", ["no_flight", "occlusion", "front", "still", "low_fps"])
def test_gait_withheld_when_running_evidence_is_missing(condition):
    points, t, features = _synthetic_tracks(with_flight=condition != "no_flight")
    if condition == "occlusion":
        points[:, INDEX["left_heel"]] = np.nan
    if condition == "still":
        points[:] = points[0]
    if condition == "low_fps":
        t = t * 3
    timing, cycles, events, _, _ = analyze_gait(
        points, t, features, "front" if condition == "front" else "side", "right",
    )
    assert timing["cadence_spm"] is None and timing["status"] == "unavailable"
    assert not cycles and not events


def test_selective_adaptive_enhancement():
    frame = np.tile(np.arange(320, dtype=np.uint8), (180, 1))
    frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    cfg = ImageQualityConfig()
    original, names = prepare_frame(frame, assess_frame(frame, cfg), ["auto"], 1, {}, cfg)
    assert not names and np.array_equal(frame, original)
    dark = frame // 6
    output, names = prepare_frame(dark, assess_frame(dark, cfg), ["auto"], 1, {}, cfg)
    assert names == ["low_light"] and output.mean() > dark.mean()


@pytest.mark.parametrize("crowded_frames, blocked", [(2, False), (3, True)])
def test_bystander_frames_and_clip_rejection_are_reported_separately(tmp_path, monkeypatch, crowded_frames, blocked):
    source = tmp_path / "synthetic.mp4"
    source.write_bytes(b"placeholder for decoded fixture")
    frame_count = 40
    raw = np.full((frame_count, 33, 8), np.nan)
    for joint, point in {
        "left_shoulder": (.6, .25), "right_shoulder": (.4, .25),
        "left_hip": (.6, .5), "right_hip": (.4, .5),
        "left_elbow": (.6, .4), "left_wrist": (.72, .4),
    }.items():
        raw[:, INDEX[joint], :5] = (*point, 0, .99, .99)
    people = np.ones(frame_count, dtype=int)
    people[15:15 + crowded_frames] = 2
    clip = DecodedClip(
        timestamps=np.arange(frame_count) / 30,
        raw=raw,
        people=people,
        dimensions=np.tile([320, 240], (frame_count, 1)),
        image_quality=np.tile([100, 30, 150], (frame_count, 1)),
        filters=[""] * frame_count,
        metadata={"fps": 30},
        model={},
        warnings=[],
    )
    monkeypatch.setattr("runform.pose.service.ensure_supported_input_video", lambda path: (path, False))
    monkeypatch.setattr("runform.pose.service.extract_clip", lambda *_: clip)

    report = analyze_pose_video_file(source).report
    quality = report["quality_assessment"]
    elbow = report["biomechanical_metrics"]["left_elbow_angle"]
    assert quality["multiple_person_frames"] == crowded_frames
    assert quality["multiple_people_blocked_measurements"] is blocked
    if blocked:
        assert report["analysis_status"] == "insufficient_data"
        assert all(metric["value"] is None for metric in report["biomechanical_metrics"].values())
        assert report["temporal_metrics"]["cadence_spm"] is None
        assert "Multiple people" in report["temporal_metrics"]["unavailable_reason"]
        assert report["posture_review"] == {"recommendations": [], "capture_guidance": None}
    else:
        assert report["analysis_status"] == "measurements_only"
        assert elbow["value"] == pytest.approx(90)
        assert elbow["valid_sample_count"] == frame_count - crowded_frames
        recommendations = report["posture_review"]["recommendations"]
        assert [item["metric"] for item in recommendations] == ["lateral_lean"]
        example_frame = round(recommendations[0]["example_time_sec"] * 30)
        assert people[example_frame] == 1


@pytest.fixture
def local_client(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "DB_PATH", tmp_path / "runform.db")
    monkeypatch.setattr(api, "MEDIA_DIR", tmp_path / "accounts")
    monkeypatch.setattr(api, "POSE_MEDIA_DIR", tmp_path / "anonymous")
    monkeypatch.setattr(api, "SECRET_PATH", tmp_path / "secret")
    api.init_db()
    return TestClient(api.app)


def test_runner_profile_is_optional_and_account_scoped(local_client):
    path = "/api/profile"
    values = {"height_cm": 175, "weight_kg": 70}
    empty_profile = {"height_cm": None, "weight_kg": None, "bmi": None}

    assert local_client.get(path).status_code == 401
    assert local_client.put(path, json=values).status_code == 401

    accounts = []
    for email in ("profile-a@example.test", "profile-b@example.test"):
        response = local_client.post("/api/auth/register", json={"email": email, "password": "testing-only"})
        assert response.status_code == 200
        accounts.append({"Authorization": f'Bearer {response.json()["token"]}'})
    owner, other = accounts

    assert local_client.get(path, headers=owner).json() == empty_profile
    saved = local_client.put(path, headers=owner, json=values)
    assert saved.status_code == 200
    assert saved.json() == {**values, "bmi": 22.9}
    assert local_client.put(path, headers=owner, json={**values, "height_cm": 0}).status_code == 422
    assert local_client.get(path, headers=owner).json() == saved.json()
    assert local_client.get(path, headers=other).json() == empty_profile

    partial = local_client.put(path, headers=owner, json={"height_cm": 175, "weight_kg": None})
    assert partial.json() == {**empty_profile, "height_cm": 175}
    cleared = local_client.put(path, headers=owner, json={"height_cm": None, "weight_kg": None})
    assert cleared.json() == empty_profile
    assert local_client.get(path, headers=owner).json() == empty_profile


def test_real_upload_no_person_and_authenticated_artifacts(local_client, tmp_path):
    video = tmp_path / "no_person.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 25, (100, 160))
    assert writer.isOpened()
    for _ in range(9):
        writer.write(np.zeros((160, 100, 3), dtype=np.uint8))
    writer.release()
    account = local_client.post("/api/auth/register", json={"email": "runner@example.test", "password": "testing-only"})
    headers = {"Authorization": f'Bearer {account.json()["token"]}'}
    progress_id = uuid4()
    response = local_client.post(
        "/api/analyze-video", headers=headers, files={"file": (video.name, video.read_bytes())},
        data={"progress_id": str(progress_id)},
    )
    assert response.status_code == 200
    report = response.json()
    assert report["analysis_status"] == "insufficient_data"
    assert report["processing_summary"]["frames_analyzed"] == 9
    assert report["video_metadata"]["height"] == 160
    assert report["quality_assessment"]["pose_detection_coverage"] == 0
    assert not report["posture_review"]["recommendations"]
    assert report["posture_review"]["capture_guidance"]
    assert all(metric["value"] is None for metric in report["biomechanical_metrics"].values())
    assert report["temporal_metrics"]["cadence_spm"] is None
    assert report["ml_assessment"]["status"] == "unavailable"
    movement = report["ml_assessment"]["movement_comparison"]
    assert movement["prediction_status"] == "unavailable"
    assert movement["deviation_score"] is None and movement["unavailable_reason"]
    assert movement["predicted_labels"] == [] and movement["prediction_probabilities"] == {}
    assert all(row["predicted_class"] is None for row in report["ml_assessment"]["predictions"])
    assert local_client.get(f"/api/analysis-progress/{progress_id}").json()["stage"] == "complete"
    json.dumps(report, allow_nan=False)
    paths = report["output_artifacts"]
    assert local_client.get(paths["overlay_video"]).status_code == 200
    assert local_client.get(paths["overlay_video"].split("?")[0]).status_code == 401
    assert local_client.get(paths["measurements"]).status_code == 401
    data = local_client.get(paths["measurements"], headers=headers)
    with ZipFile(io.BytesIO(data.content)) as archive:
        cached_report = json.loads(archive.read("analysis.json"))
        assert cached_report["ml_features"] == report["ml_features"]
        assert cached_report["ml_assessment"]["movement_comparison"] == movement
        frames = list(csv.DictReader(io.StringIO(archive.read("frames.csv").decode())))
        points = list(csv.DictReader(io.StringIO(archive.read("landmarks.csv").decode())))
        assert len(frames) == 9 and len(points) == 9 * 33
        assert frames[0]["left_knee_flexion"] == "" and points[0]["x_px"] == ""
    history = local_client.get("/api/analyses", headers=headers).json()
    assert history[0]["id"] == report["analysis_id"]
    assert not list(Path(api.MEDIA_DIR).rglob("source_*"))
    with api.db() as connection:
        assert connection.execute("SELECT count(*) FROM analyses").fetchone()[0] == 1
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        connection.execute("SELECT 1")


@pytest.mark.parametrize("filename,body", [("empty.mp4", b""), ("bad.mp4", b"not a video"), ("other.jpg", b"image")])
def test_invalid_video_has_no_media(local_client, filename, body):
    response = local_client.post("/api/pose-analysis", files={"file": (filename, body)})
    assert response.status_code == 422
    assert "detail" in response.json()
    assert not list(Path(api.POSE_MEDIA_DIR).glob("*"))


def test_live_websocket_with_real_blank_frame(local_client):
    ok, jpg = cv2.imencode(".jpg", np.zeros((96, 128, 3), dtype=np.uint8))
    assert ok
    with local_client.websocket_connect("/api/pose-preview") as live:
        live.send_bytes(jpg.tobytes())
        first = live.receive_json()
        live.send_bytes(jpg.tobytes())
        second = live.receive_json()
    assert second["timestamp"] > first["timestamp"]
    assert second["samples"] == 2
    assert second["landmark_coverage"] == 0
    assert second["metrics"]["left_knee_flexion"] is None
