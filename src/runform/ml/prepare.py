"""Keep predictions, provenance, labels, and cycle-boundary sources distinct."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from .batch import IDENTITY, read_rows, write_json
from .features import STRIDE_UNITS, TARGETS, eligibility

LABELS = {"positive": 1, "negative": 0, "unknown": None, "uncertain": None, "unsupported": None}
INDEPENDENT_SOURCES = {"independent_annotation", "licensed_independent_labels"}


def _safe_range(values):
    finite = values[np.isfinite(values)]
    return float(np.ptp(finite)) if len(finite) >= 2 else None


def _mean(values):
    finite = values[np.isfinite(values)]
    return float(finite.mean()) if finite.size else None


def _value(value):
    return float(value) if math.isfinite(value) else None


def stride_features(frames, landmarks, cycle, clip):
    """Transform one explicitly sourced IC → TO → next IC interval."""
    start, release, end = (cycle[f"{name}_frame"] for name in ("contact", "toe_off", "end"))
    if not 0 <= start < release < end < len(frames):
        raise ValueError("Cycle frames must be ordered and inside the decoded video.")
    side = cycle["side"]
    stance = frames.iloc[start:release]
    swing = frames.iloc[release:end]
    full = frames.iloc[start:end]
    knee = f"{side}_knee_flexion"
    swing_knee = swing[knee].dropna()
    contact = frames.iloc[start]
    lean = full["forward_lean"].dropna()
    stance_sec = float(frames.iloc[release]["timestamp_sec"] - contact["timestamp_sec"])
    stride_sec = float(frames.iloc[end]["timestamp_sec"] - contact["timestamp_sec"])
    values = dict.fromkeys(STRIDE_UNITS)
    values.update({
        "knee_at_contact": _value(contact[knee]), "knee_stance_mean": _mean(stance[knee].to_numpy()),
        "knee_swing_max": None if swing_knee.empty else float(swing_knee.max()),
        "knee_rom": _safe_range(full[knee].to_numpy()),
        "forward_lean_at_contact": _value(contact["forward_lean"]),
        "forward_lean_stance_mean": _mean(stance["forward_lean"].to_numpy()),
        "forward_lean_mean": None if lean.empty else float(lean.mean()),
        "forward_lean_std": None if lean.empty else float(lean.std(ddof=0)),
        "elbow_excursion": _safe_range(full[f"{side}_elbow_angle"].to_numpy()),
        "vertical_hip_excursion": _safe_range(full["pelvis_vertical"].to_numpy()),
        "stride_sec": stride_sec, "stance_sec": stance_sec, "swing_sec": stride_sec - stance_sec,
        "stance_fraction": stance_sec / stride_sec, "swing_fraction": 1 - stance_sec / stride_sec,
    })
    direction = clip["facing_direction"]
    if clip["camera_view"] == "side" and direction in {"left", "right"}:
        # Only directly observed, validated samples at this independently/automatically located contact.
        observed = landmarks.loc[(landmarks["frame"] == start) & (landmarks["observed_valid"] == 1)]
        coordinates = observed.set_index("landmark")[["processed_x_px", "processed_y_px"]].to_dict("index")
        sign = 1 if direction == "right" else -1

        def xy(joint):
            point = coordinates.get(joint)
            return np.array(list(point.values())) if point is not None else np.full(2, np.nan)

        hip, knee_xy, ankle, heel = (xy(f"{side}_{joint}") for joint in ("hip", "knee", "ankle", "heel"))
        trunk = (xy("left_shoulder") + xy("right_shoulder") - xy("left_hip") - xy("right_hip")) / 2
        scale = cycle.get("torso_scale_px") or float(np.linalg.norm(trunk))
        if math.isfinite(scale) and scale > 2:
            values["ankle_ahead_of_hip"] = _value(sign * (ankle[0] - hip[0]) / scale)
            values["heel_ahead_of_hip"] = _value(sign * (heel[0] - hip[0]) / scale)
        for key, segment in (("tibia_at_contact", ankle - knee_xy), ("leg_at_contact", ankle - hip)):
            if np.isfinite(segment).all() and segment[1] > 2:
                values[key] = float(np.degrees(np.arctan2(sign * segment[0], segment[1])))
    quality = {**clip["quality"], "metric_coverage": {
        key: float(full[key].notna().mean()) for key in (knee, "forward_lean", "pelvis_vertical",
                                                       f"{side}_elbow_angle")
    }}
    return {**clip, "level": "stride", "values": values, "quality": quality}


def _resolve_cycle(label, frames, automatic, mode):
    if label["side"] not in {"left", "right"}:
        raise ValueError("Stride annotations require a side.")
    times = frames["timestamp_sec"].to_numpy()
    if len(times) < 2:
        raise ValueError("Too few decoded frames to align the cycle.")
    reference = [float(label[field]) for field in ("initial_contact_sec", "toe_off_sec", "end_time_sec")]
    if (not np.isfinite(reference).all() or not times[0] <= reference[0] < reference[1] < reference[2] <= times[-1]):
        raise ValueError("Reference cycle is outside the video or timestamps are out of order.")
    if mode == "annotated":
        frames_at = [int(np.argmin(np.abs(times - time))) for time in reference]
        return dict(zip(("contact_frame", "toe_off_frame", "end_frame"), frames_at), side=label["side"])
    same_side = [cycle for cycle in automatic if cycle["side"] == label["side"]]
    # One-to-one identity is checked by the caller; this aligns at decoded-frame resolution.
    tolerance = float(np.median(np.diff(times)))
    matches = [cycle for cycle in same_side if abs(cycle["contact_sec"] - reference[0]) <= tolerance
               and abs(cycle["end_sec"] - reference[2]) <= tolerance]
    if len(matches) != 1:
        raise ValueError("No unique automatic cycle aligns to the independently annotated interval.")
    return matches[0]


def prepare_target(index_path, annotations_path, configuration, output):
    from zipfile import ZipFile

    import pandas as pd

    target = configuration["target"]
    level, _, _ = TARGETS[target]
    mode = configuration.get("cycle_source", "automatic")
    if mode not in {"automatic", "annotated"}:
        raise ValueError("Choose automatic or independently annotated cycle boundaries.")
    index = {(entry["dataset_id"], entry["video_id"]): entry
             for entry in json.loads(Path(index_path).read_text(encoding="utf8"))}
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    prepared, excluded = [], []
    seen = set()
    for label in read_rows(annotations_path):
        if label["target"] != target:
            continue
        key = (label["dataset_id"], label["video_id"])
        entry = index.get(key)
        identity = {field: label[field] for field in IDENTITY}
        value = LABELS.get(label["label"])
        reason = None
        if value is None:
            reason = "Label is unknown, uncertain, or unsupported."
        elif label["annotation_source"] not in INDEPENDENT_SOURCES or label["review_status"] != "accepted":
            reason = "Requires an independently sourced, accepted annotation."
        elif (not label["annotator_id"] or not label["source_reference"]
              or label["protocol_version"] != configuration["protocol_version"]):
            reason = "Missing annotator, source provenance, or matching protocol."
        elif not entry or entry["status"] != "complete":
            reason = "Video is missing from the successful feature cache."
        elif not all(identity.values()) or any(entry[field] != item for field, item in identity.items()):
            reason = "Runner or session identity differs from the source manifest."
        elif entry.get("activity") != "running":
            reason = "The form target requires a known running trial."
        elif label["annotation_level"] != ("video" if level == "clip" else "cycle"):
            reason = "Annotation level does not match the prediction unit."
        if reason:
            excluded.append({**identity, "reason": reason})
            continue
        folder = Path(entry["folder"])
        report = json.loads((folder / "report.json").read_text(encoding="utf8"))
        inputs = report["ml_features"]
        if label["camera_view"] != inputs["camera_view"]:
            excluded.append({**identity, "reason": "Annotated and measured camera views differ."})
            continue
        interval = ()
        if level == "stride":
            with ZipFile(folder / "measurements.zip") as archive:
                cycles = json.loads(archive.read("gait.json"))["cycles"]
            frames = pd.read_parquet(folder / "frames.parquet")
            landmarks = pd.read_parquet(folder / "landmarks.parquet")
            try:
                cycle = _resolve_cycle(label, frames, cycles, mode)
                if mode == "automatic":
                    cycle["torso_scale_px"] = report["temporal_metrics"]["evidence"].get("torso_scale_px")
                inputs = stride_features(frames, landmarks, cycle, inputs)
            except ValueError as error:
                excluded.append({**identity, "reason": str(error)})
                continue
            interval = (label["side"], cycle["contact_frame"], cycle["end_frame"])
        row_key = (*key, *interval)
        if row_key in seen:
            raise ValueError(f"Multiple accepted labels for {row_key}; adjudicate before preparing data.")
        seen.add(row_key)
        gates = {**configuration, "level": level if mode == "automatic" else "annotated_stride"}
        issue = eligibility(inputs, gates)
        if issue:
            excluded.append({**identity, "reason": issue})
            continue
        prepared.append({**identity, "target": target, "label": value,
                         "cycle_id": label.get("cycle_id"), "cycle_source": mode if interval else None,
                         "camera_view": inputs["camera_view"], "feature_version": inputs["version"],
                         "dataset_version": entry["dataset_version"],
                         "label_reference": label["source_reference"], "protocol_version": label["protocol_version"],
                         "interval": ":".join(map(str, interval)),
                         "processing_fingerprint": inputs["processing_fingerprint"],
                         "video_sha256": json.loads((folder / "manifest.json").read_text(encoding="utf8"))["video_sha256"],
                         **inputs["values"]})
    pd.DataFrame(prepared).to_parquet(output / "prepared.parquet", index=False)
    write_json(output / "excluded.json", excluded)
    write_json(output / "preparation_metadata.json", {
        "configuration": configuration, "annotation_manifest": str(Path(annotations_path).resolve()),
        "cache_index": str(Path(index_path).resolve()), "included": len(prepared), "excluded": len(excluded),
    })
    return prepared, excluded
