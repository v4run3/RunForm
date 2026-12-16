"""Run the existing full-resolution pose pipeline on linkable v1 recordings."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .batch import process_manifest
from .posture_data import DATASET, DOI, LICENSE, PROCESSED, inventory, verified, video_path

MODEL = Path("data/models/pose_landmarker_lite.task")


def group_token(name):
    """Conservative filename grouping only. Never treat a camera counter as a person."""
    match = re.fullmatch(r"(Runner(?:[1-9]|1[0-5])|Axl|JC|Marc|Miguel|Rap|RJ)(?:\(\d+\))?\s*-\s*\d+km_?h.*\.MOV", name)
    if match:
        return hashlib.sha256(f"{DATASET}/{match[1]}".encode()).hexdigest()[:12]
    if name.startswith("IMG_"):
        return None
    raise ValueError("Unreviewed filename convention.")


def write_table(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def cache_folder(recording):
    return PROCESSED / "cache" / recording / DATASET / recording


def extract_one(item):
    import cv2

    cv2.setNumThreads(1)
    recording = item["id"]
    cache = PROCESSED / "cache" / recording
    table = cache / "source.csv"
    write_table(table, [{
        "dataset_id": DATASET, "video_id": recording, "runner_id": group_token(item["filename"]),
        "video_path": str(video_path(item).resolve()), "camera_view": "unknown",
        "facing_direction": "unknown", "activity": "running", "dataset_version": "1",
        "source_reference": DOI,
    }])
    process_manifest(table, cache, model_path=MODEL)
    report = json.loads((cache_folder(recording) / "report.json").read_bytes())
    print(recording, report["analysis_status"], report["camera_view"]["value"],
          report["video_metadata"]["decoded_frames"],
          round(report["processing_time"]["total_seconds"], 1), flush=True)


def manifest():
    import cv2

    rows = []
    for item in inventory():
        if not verified(item):
            raise ValueError(f"Unverified source {item['id']}")
        token = group_token(item["filename"])
        cap = cv2.VideoCapture(str(video_path(item)))
        fps, frames = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
        ok, image = cap.read()
        cap.release()
        if not ok or image.ndim != 3 or fps <= 0 or frames <= 0:
            raise ValueError("Invalid source video.")
        rows.append({
            "participant_id": None, "filename_group": token, "recording_id": item["id"],
            "source_file": item["filename"], "sha256": item["content_details"]["sha256_hash"],
            "camera_view": "unspecified", "frame_rate": fps, "duration": frames / fps,
            "label_source": None, "verified_labels": None, "license": LICENSE,
            "processing_status": "pending" if token else "excluded_no_group",
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    rows = manifest()
    write_table(PROCESSED / "manifest.csv", rows)
    items = [i for i in inventory() if group_token(i["filename"])]
    if args.workers == 1:
        for item in items:
            extract_one(item)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(extract_one, items))
    for row in rows:
        if row["filename_group"]:
            folder = cache_folder(row["recording_id"])
            report = json.loads((folder / "report.json").read_bytes())
            row.update(camera_view=report["camera_view"]["value"],
                       processing_status=report["analysis_status"])
    write_table(PROCESSED / "manifest.csv", rows)


if __name__ == "__main__":
    main()
