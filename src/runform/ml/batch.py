"""Resumable per-video caches using the exact MediaPipe service used by FastAPI."""

from __future__ import annotations

import csv
import hashlib
import json
import platform
import re
from importlib.metadata import version
from pathlib import Path
from zipfile import ZipFile

from .features import SCHEMA_VERSION
from .inference import sha256

IDENTITY = ("dataset_id", "runner_id", "session_id", "video_id")
SAFE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,100}")


def read_rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".part")
    temp.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf8")
    temp.replace(path)


def _cache_key(video, options):
    digest = hashlib.sha256(sha256(video).encode())
    package = Path(__file__).resolve().parents[1]
    for code in [*sorted((package / "pose").glob("*.py")), package / "ml" / "features.py", Path(__file__)]:
        digest.update(code.read_bytes())
    for name in ("mediapipe", "numpy", "opencv-contrib-python", "scipy", "pandas", "pyarrow"):
        digest.update(version(name).encode())
    digest.update(platform.platform().encode())
    model = options.get("model_path")
    if model:
        digest.update(sha256(model).encode())
    digest.update(json.dumps(options, sort_keys=True).encode())
    return digest.hexdigest()


def process_manifest(manifest, cache, *, model_path, enhancement="none", keep_going=False):
    import pandas as pd

    from runform.pose.service import analyze_pose_video_file

    manifest, cache = Path(manifest).resolve(), Path(cache)
    inventory = read_rows(manifest)
    clips = [(row["dataset_id"], row["video_id"]) for row in inventory]
    if len(set(clips)) != len(clips):
        raise ValueError("Duplicate dataset/video IDs in the manifest.")
    cache.mkdir(parents=True, exist_ok=True)
    index = []
    for row in inventory:
        dataset, video_id = row["dataset_id"], row["video_id"]
        if not all(SAFE_ID.fullmatch(identifier) for identifier in (dataset, video_id)):
            raise ValueError("Dataset and video identifiers must be safe path components.")
        folder = cache / dataset / video_id
        folder.mkdir(parents=True, exist_ok=True)
        stamp = folder / "manifest.json"
        files = ["measurements.zip", "frames.parquet", "landmarks.parquet", "report.json"]
        options = {"model_path": str(Path(model_path).resolve()), "enhancement_filter": enhancement,
                   "camera_view": row["camera_view"], "facing_direction": row["facing_direction"]}
        identity = {key: row.get(key) or None for key in (*IDENTITY, "activity", "dataset_version", "source_reference")}
        try:
            source = (manifest.parent / row["video_path"]).resolve()
            key = _cache_key(source, options)
            cached = json.loads(stamp.read_text(encoding="utf8")) if stamp.exists() else {}
            if cached.get("key") != key or cached.get("identity") != identity or not all(
                (folder / name).is_file() for name in files
            ):
                # Move the prior success marker out of the way before replacing any data.
                if stamp.exists():
                    stamp.replace(folder / "previous-manifest.json")
                archive = folder / "measurements.zip"
                result = analyze_pose_video_file(source, export_path=archive, **options)
                report = result.report
                with ZipFile(archive) as export:
                    for name in ("frames", "landmarks"):
                        with export.open(f"{name}.csv") as stream:
                            table = pd.read_csv(stream, low_memory=False, float_precision="round_trip")
                        for field, value in identity.items():
                            table[field] = value
                        table["camera_view"] = report["camera_view"]["value"]
                        table["facing_direction"] = report["running_direction"]["value"]
                        table["effective_fps"] = report["video_metadata"]["effective_sampling_hz"]
                        table["pose_model"] = report["model_information"]["version"]
                        table["processing_fingerprint"] = report["ml_features"]["processing_fingerprint"]
                        table.to_parquet(folder / f"{name}.parquet.part", index=False)
                        (folder / f"{name}.parquet.part").replace(folder / f"{name}.parquet")
                write_json(folder / "report.json", report)
                write_json(stamp, {"key": key, "identity": identity, "feature_schema": SCHEMA_VERSION,
                                   "video_sha256": sha256(source), "options": options,
                                   "model": report["model_information"], "files": files})
            index.append({**identity, "status": "complete", "folder": str(folder.resolve())})
        except Exception as error:
            index.append({**identity, "status": "failed", "error": str(error)})
            if not keep_going:
                write_json(cache / "index.json", index)
                raise
        write_json(cache / "index.json", index)
    return index
