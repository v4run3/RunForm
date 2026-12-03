"""Compare a RunForm measurements ZIP with independent reference annotations."""

from __future__ import annotations

import argparse
import csv
import io
import json
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.optimize import linear_sum_assignment


def error_statistics(errors):
    errors = np.asarray(errors)
    return {
        "matched": len(errors),
        "mae": float(np.mean(np.abs(errors))) if errors.size else None,
        "rmse": float(np.sqrt(np.mean(errors**2))) if errors.size else None,
        "mean_bias": float(np.mean(errors)) if errors.size else None,
    }


def evaluate_angles(rows, frames, biomechanical_metrics):
    errors = defaultdict(list)
    totals = defaultdict(int)
    for row in rows:
        metric = row["metric"]
        if row["unit"] != biomechanical_metrics[metric]["unit"]:
            raise ValueError(f"Reference unit does not match {metric}.")
        frame = frames.get(row["frame"])
        predicted = frame.get(metric) if frame else None
        reference = float(row["value"])
        if not np.isfinite(reference):
            raise ValueError("Reference values must be finite.")
        totals[metric] += 1
        if predicted:
            errors[metric].append(float(predicted) - reference)
    return {
        key: {**error_statistics(errors[key]), "reference_samples": count,
              "matched_coverage": len(errors[key]) / count}
        for key, count in totals.items()
    }


def evaluate_events(reference, predicted, tolerance):
    groups = defaultdict(lambda: ([], []))
    for source, stream in enumerate((reference, predicted)):
        for row in stream:
            t = float(row["timestamp"])
            if not np.isfinite(t):
                raise ValueError("Event timestamps must be finite.")
            groups[(row["side"], row["type"])][source].append(t)
    output = {}
    for (side, event), (actual, estimates) in groups.items():
        offsets = np.asarray(estimates)[None, :] - np.asarray(actual)[:, None]
        distance = np.abs(offsets)
        cost = np.where(distance <= tolerance, distance, 1 + tolerance * (len(actual) + len(estimates)))
        rows, cols = linear_sum_assignment(cost)
        matched = offsets[rows, cols][distance[rows, cols] <= tolerance]
        output[f"{side}_{event}"] = {
            **error_statistics(matched), "reference_events": len(actual), "estimated_events": len(estimates),
            "unmatched_reference": len(actual) - len(matched), "unmatched_estimates": len(estimates) - len(matched),
        }
    return output


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurements", type=Path)
    parser.add_argument("--reference-metrics", type=Path, help="CSV with frame,metric,value,unit.")
    parser.add_argument("--reference-events", type=Path, help="CSV with timestamp,side,type (time in seconds).")
    parser.add_argument("--event-tolerance", type=float, default=.15, help="Maximum matching offset in seconds.")
    parser.add_argument("--reference-cadence", type=float, help="Reference cadence for the same interval in steps per minute.")
    args = parser.parse_args()
    if not np.isfinite(args.event_tolerance) or args.event_tolerance <= 0:
        parser.error("Event tolerance must be positive and finite.")
    if args.reference_cadence is not None and (not np.isfinite(args.reference_cadence) or args.reference_cadence <= 0):
        parser.error("Reference cadence must be positive and finite.")
    with ZipFile(args.measurements) as archive:
        report = json.loads(archive.read("analysis.json"))
        gait = json.loads(archive.read("gait.json"))
        with archive.open("frames.csv") as frames:
            frame_data = {row["frame"]: row for row in csv.DictReader(io.TextIOWrapper(frames, encoding="utf-8"))}
    results = {
        "analysis_id": report.get("analysis_id"), "processing_time": report["processing_time"],
        "effective_fps_before_export": report["processing_summary"]["effective_processing_fps"],
        "valid_frame_coverage": report["quality_assessment"]["valid_pose_coverage"],
        "metric_coverage": {key: value["coverage"] for key, value in report["biomechanical_metrics"].items()},
    }
    if args.reference_metrics:
        results["metrics"] = evaluate_angles(csv_rows(args.reference_metrics), frame_data, report["biomechanical_metrics"])
    if args.reference_events:
        results["event_match_tolerance_sec"] = args.event_tolerance
        results["events_sec"] = evaluate_events(csv_rows(args.reference_events), gait["events"], args.event_tolerance)
    if args.reference_cadence is not None:
        estimated = report["temporal_metrics"]["cadence_spm"]
        results["cadence_spm"] = {
            "reference": args.reference_cadence, "estimated": estimated,
            "absolute_error": abs(estimated - args.reference_cadence) if estimated is not None else None,
        }
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
