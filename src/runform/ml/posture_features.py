"""Bind every feature row to the verified source and preassign group partitions."""

from __future__ import annotations

import json
from random import Random

import numpy as np
import pandas as pd

from runform.pose.biomechanics import statistics
from runform.pose.landmarks import POSE_LANDMARK_NAMES

from .batch import read_rows
from .motion import METRICS, NAMES, restriction
from .posture_data import FEATURES, LICENSE, PROCESSED, inventory
from .posture_extract import cache_folder, group_token

SEED = 20261216
FOLDS = 4


def partitions(rows):
    groups = sorted({row["filename_group"] for row in rows if row["filename_group"]})
    if len(groups) < 5 + FOLDS:
        raise ValueError("Insufficient distinct filename groups.")
    Random(SEED).shuffle(groups)
    return {key: ("test" if i < 5 else f"fold{(i-5) % FOLDS}") for i, key in enumerate(groups)}


def validate_manifest(rows, items):
    by_id = {item["id"]: item for item in items}
    if len(rows) != len(items) or {r["recording_id"] for r in rows} != set(by_id):
        raise ValueError("Recording IDs must match the complete inventory exactly once.")
    if len({r["sha256"] for r in rows}) != len(rows):
        raise ValueError("Duplicate recording content.")
    for row in rows:
        item = by_id[row["recording_id"]]
        if (row["sha256"] != item["content_details"]["sha256_hash"]
                or row["source_file"] != item["filename"] or row["license"] != LICENSE
                or (row["filename_group"] or None) != group_token(item["filename"])
                or row["participant_id"] or row["label_source"] or row["verified_labels"]):
            raise ValueError("Unverified annotation, identity or recording linkage.")


def summarize_block(values):
    """Recompute RunForm's mean and population SD on supported frame subsets."""
    result = {}
    for i, metric in enumerate(METRICS):
        signal = values[:, i]
        count = np.isfinite(signal).sum()
        if count < 5 or count < 0.8 * len(signal):
            return dict.fromkeys(NAMES)
        stats = statistics(signal)
        for stat in ("mean", "std"):
            result[f"{metric}.{stat}"] = stats[stat]
    if result["right_knee_angle.std"] < 1:
        return dict.fromkeys(NAMES)
    return result


def feature_row(row, split):
    folder = cache_folder(row["recording_id"])
    stamp = json.loads((folder / "manifest.json").read_bytes())
    if (stamp["video_sha256"] != row["sha256"]
            or stamp["identity"]["video_id"] != row["recording_id"]
            or stamp["identity"]["runner_id"] != row["filename_group"]):
        raise ValueError("Source manifest differs from pose cache.")
    report = json.loads((folder / "report.json").read_bytes())
    frames = pd.read_parquet(folder / "frames.parquet")
    if (not np.array_equal(frames.frame, np.arange(870))
            or not frames.video_id.eq(row["recording_id"]).all()
            or not frames.processing_fingerprint.eq(report["ml_features"]["processing_fingerprint"]).all()):
        raise ValueError("Incomplete or misaligned recording.")
    points = pd.read_parquet(folder / "landmarks.parquet",
                             columns=["frame", "landmark_id", "observed_valid", "video_id"])
    count = len(POSE_LANDMARK_NAMES)
    if (not np.array_equal(points.frame, np.repeat(frames.frame.to_numpy(), count))
            or not np.array_equal(points.landmark_id, np.tile(np.arange(count), len(frames)))
            or not points.video_id.eq(row["recording_id"]).all()):
        raise ValueError("Misaligned landmark export.")
    np.testing.assert_allclose(points.observed_valid.to_numpy().reshape(-1, count).mean(axis=1),
                               frames.valid_landmark_fraction.to_numpy())
    features = report["ml_features"]
    quality = features["quality"]
    out = {
        "recording_id": row["recording_id"], "filename_group": row["filename_group"],
        "split": split, "camera_view": features["camera_view"],
        "processing_fingerprint": features["processing_fingerprint"],
        "pose_coverage": quality["valid_pose_coverage"], "cycles": quality["valid_cycles"],
        "landmark_coverage": frames.valid_landmark_fraction.mean(),
        "exclusion": restriction(report),
        **{f"coverage_{key}": value for key, value in quality["metric_coverage"].items()},
        **features["values"],
    }
    # These probes never add rows to the training set.
    signal = frames[list(METRICS)].to_numpy(dtype=float)
    masked = signal.copy()
    removed = np.random.default_rng(SEED).choice(len(signal), size=len(signal) // 10, replace=False)
    masked[removed] = np.nan
    first, last = np.array_split(signal, 2)
    if not out["exclusion"]:
        np.testing.assert_allclose([out[key] for key in NAMES], list(summarize_block(signal).values()))
    for label, block in (("first", first), ("last", last), ("masked", masked)):
        probe = dict.fromkeys(NAMES) if out["exclusion"] else summarize_block(block)
        out.update({f"{label}_{key}": value for key, value in probe.items()})
    return out


def prepare():
    rows = read_rows(PROCESSED / "manifest.csv")
    validate_manifest(rows, inventory())
    split = partitions(rows)
    data = pd.DataFrame([
        feature_row(row, split[row["filename_group"]]) for row in rows if row["filename_group"]
    ])
    if data.processing_fingerprint.nunique() != 1:
        raise ValueError("Mixed preprocessing settings.")
    FEATURES.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(FEATURES, index=False, lineterminator="\n")
    print(data.groupby("split").size())
    print(data.exclusion.value_counts(dropna=False))


if __name__ == "__main__":
    prepare()
