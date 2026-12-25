"""Prepare a blind, local pixel review and evaluate only a completed human export."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from runform.pose.biomechanics import extract_features
from runform.pose.signals import INDEX, SignalConfig

from .batch import write_json
from .phase3_baseline import ROOT
from .posture_data import FEATURES, PROCESSED, RAW
from .posture_extract import cache_folder
from .posture_trial import REPORTS, split_data
from .reference import error_stats, evaluate_export

LOCAL = PROCESSED / "blind_review"
POINTS = ("right_shoulder", "right_hip", "right_knee", "right_ankle", "right_elbow",
          "right_wrist", "left_shoulder", "left_hip")
METRICS = ("right_knee_angle", "right_hip_angle", "forward_lean", "right_elbow_angle")
OUTPUT = REPORTS / "reference_validation_results.json"


def selection():
    table = pd.read_csv(ROOT / FEATURES.name, dtype={"filename_group": str})
    dev, _ = split_data(table)
    groups = set()
    tasks = []
    for gait in (True, False):
        for ascending in (True, False):
            subset = dev[((dev.cycles > 0) == gait) & ~dev.filename_group.isin(groups)]
            row = subset.sort_values("landmark_coverage", ascending=ascending).iloc[0]
            groups.add(row.filename_group)
            rid = row.recording_id
            frames = pd.read_parquet(cache_folder(rid) / "frames.parquet")
            chosen = []
            # Spread the sample across time and the observed angle distribution.
            for indices, q in zip(np.array_split(np.arange(len(frames)), 6), (.1, .9, .5, .25, .75, .4)):
                block = frames.loc[indices, "right_knee_angle"].dropna()
                chosen.append(int((block - block.quantile(q)).abs().idxmin()) if len(block) else int(indices[0]))
            tasks.append(dict(recording_id=rid, frames=chosen, width=int(frames.width_px.iloc[0]),
                              height=int(frames.height_px.iloc[0]), fps=30, count=len(frames),
                              times=frames.timestamp_sec.to_list()))
    return tasks


def prepare():
    tasks = selection()
    template = []
    cv2.setNumThreads(1)
    for task in tasks:
        rid = task["recording_id"]
        folder = LOCAL / rid
        folder.mkdir(parents=True, exist_ok=True)
        video = cv2.VideoCapture(str(RAW / f"{rid}.mov"))
        try:
            for i in range(task["count"]):
                out = folder / f"{i}.jpg"
                if out.is_file() and out.stat().st_size:
                    if not video.grab():
                        raise ValueError("Incomplete review source.")
                    continue
                ok, frame = video.read()
                if not ok or frame.shape[:2] != (task["height"], task["width"]):
                    raise ValueError("Decoded review frame mismatch.")
                if i not in task["frames"]:
                    scale = min(1, 720 / task["height"])
                    frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                if not cv2.imwrite(str(out), frame, [cv2.IMWRITE_JPEG_QUALITY, 93]):
                    raise OSError("Failed to write review frame.")
        finally:
            video.release()
        for i in task["frames"]:
            template.append(dict(recording_id=rid, frame=i, timestamp_sec=task["times"][i],
                                 width=task["width"], height=task["height"],
                                 convention="source pixels from top left, x right, y down, frame zero based",
                                 **{f"{key}_{axis}": None for key in POINTS for axis in "xy"}))
    pd.DataFrame(template).to_csv(REPORTS / "reference_frames.csv", index=False)
    pd.DataFrame([dict(recording_id=t["recording_id"], start_sec=10, end_exclusive_sec=15,
                       side=None, event=None, frame=None, timestamp_sec=None, steps_in_29s=None)
                  for t in tasks]).to_csv(REPORTS / "reference_events.csv", index=False)
    html = Path("scripts/blind_review.html").read_text(encoding="utf8")
    (LOCAL / "index.html").write_text(html.replace("/*TASKS*/[]", json.dumps(tasks))
                                     .replace("/*POINTS*/[]", json.dumps(POINTS)), encoding="utf8")
    if not OUTPUT.exists():
        write_json(OUTPUT, {"status": "awaiting_human_review", "scheduled_frames": len(template),
                            "reviewed_frames": 0, "independent_accuracy": None})
    print(LOCAL / "index.html", len(template), "scheduled frames")


def measured_points(points, task):
    if set(points) != set(POINTS):
        raise ValueError("Mark every joint or explicitly mark it invisible.")
    coords = np.full((1, len(INDEX), 2), np.nan)
    for key, pair in points.items():
        if pair is not None:
            x, y = pair
            if not (0 <= x < task["width"] and 0 <= y < task["height"]):
                raise ValueError("Point outside original frame.")
            coords[0, INDEX[key]] = (x, y)
    # Use the same geometric definitions on independently marked points only.
    signals, _ = extract_features(coords, "side", "right", SignalConfig())
    return {key: float(signals[key][0]) for key in METRICS if math.isfinite(signals[key][0])}


def evaluate(path, *, output=None, agreement_dir=None):
    export = json.loads(path.read_bytes())
    tasks = selection()
    if export.get("reviewed") is not True or set(export["records"]) != {t["recording_id"] for t in tasks}:
        raise ValueError("Expected a complete independent review.")
    results, pairs, coverage = {}, [], {}
    for task in tasks:
        rid = task["recording_id"]
        entry = export["records"][rid]
        if set(entry["points"]) != {str(i) for i in task["frames"]}:
            raise ValueError("Mismatched frame identity.")
        rows = []
        for i in task["frames"]:
            for key, value in measured_points(entry["points"][str(i)], task).items():
                rows.append(dict(frame=i, metric=key, unit="deg", value=value))
        events = []
        seen = set()
        for event in entry["events"]:
            frame = event["frame"]
            if type(frame) is not int or not 300 <= frame < 450:
                raise ValueError("Event outside the exhaustive 5 s window.")
            identity = (frame, event["side"], event["type"])
            if identity in seen:
                raise ValueError("Duplicate event.")
            seen.add(identity)
            events.append({**event, "timestamp": task["times"][frame]})
        count = entry["steps"]
        if count is not None and (type(count) is not int or count < 0):
            raise ValueError("Step counts must be nonnegative integers or null.")
        folder = cache_folder(rid)
        reviewable = entry["events_complete"] is True
        result = evaluate_export(folder / "measurements.zip", metrics=rows,
                                 events=events if reviewable else [],
                                 event_window=(10, 15) if reviewable else None, tolerance=2/30,
                                 cadence=None if count is None else count * 60 / 29)
        for value in result.get("events", {}).values():
            value.update(missed=value["reference_events"]-value["matched"],
                         unmatched=value["estimated_events"]-value["matched"])
        pairs.extend(p for p in result.pop("reference_pairs") if p["metric"] in METRICS)
        results[rid] = result
        df = pd.read_parquet(folder / "frames.parquet").loc[task["frames"]]
        for key in METRICS:
            c = coverage.setdefault(key, dict(scheduled=0, reference=0, estimated=0))
            c["scheduled"] += len(df)
            c["reference"] += sum(row["metric"] == key for row in rows)
            c["estimated"] += int(df[key].count())
    for key, c in coverage.items():
        c.update(error_stats([p["error"] for p in pairs if p["metric"] == key]))
    if pairs:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 2, figsize=(9, 7), layout="constrained")
        for key, ax in zip(METRICS, axes.flat):
            group = [p for p in pairs if p["metric"] == key]
            ax.scatter([(p["reference"] + p["measured"])/2 for p in group], [p["error"] for p in group])
            ax.axhline(0, color="gray")
            ax.set(title=key, xlabel="Pair mean (deg)", ylabel="RunForm minus reviewer (deg)")
        directory = agreement_dir or LOCAL
        directory.mkdir(parents=True, exist_ok=True)
        fig.savefig(directory / "reference_agreement.pdf")
        plt.close(fig)
    write_json(output or OUTPUT, {"status": "review_uploaded", "coverage": coverage, "recordings": results})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--review", type=Path)
    args = parser.parse_args()
    if args.review:
        evaluate(args.review)
    else:
        prepare()
