"""Explicit definitions and view-compatible 2D measurements."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .angles import projected_angles
from .signals import INDEX, TORSO

PROFILE = {"side"}
FRONTAL = {"front", "rear"}
ANY = {"side", "front", "rear", "oblique", "unknown"}


@dataclass(frozen=True)
class MetricDefinition:
    name: str
    definition: str
    views: set[str]
    unit: str = "deg"


DEFINITIONS = {
    **{
        f"{side}_{key}": MetricDefinition(f"{side.title()} {label}", method, views)
        for side in ("left", "right")
        for key, label, method, views in (
            ("knee_angle", "knee internal angle", "Projected hip–knee–ankle internal angle.", PROFILE),
            ("knee_flexion", "knee flexion", "180° minus the projected knee internal angle.", PROFILE),
            ("hip_angle", "trunk–thigh angle", "Projected shoulder–hip–knee internal angle.", PROFILE),
            ("elbow_angle", "projected elbow angle", "Projected shoulder–elbow–wrist internal angle.", ANY),
            ("knee_alignment", "projected knee alignment", "180° minus the frontal hip–knee–ankle angle (unsigned).", FRONTAL),
        )
    },
    "forward_lean": MetricDefinition("Forward trunk lean", "Angle from image vertical, positive in the runner’s facing direction.", PROFILE),
    "lateral_lean": MetricDefinition("Lateral trunk lean", "Angle from image vertical, positive toward image right.", FRONTAL),
    "pelvic_tilt": MetricDefinition("Projected pelvic tilt", "Hip line angle to image horizontal, positive down toward image right.", FRONTAL),
    "shoulder_tilt": MetricDefinition("Projected shoulder tilt", "Shoulder line angle to image horizontal, positive down toward image right.", FRONTAL),
    "pelvis_vertical": MetricDefinition("Projected vertical hip displacement", "Upward displacement of the hip midpoint from its clip median, divided by median projected torso length.", PROFILE, "torso lengths"),
}


def statistics(values):
    values = np.asarray(values, dtype=float)
    sample = values[np.isfinite(values)]
    if not sample.size:
        return None
    low, high = float(np.min(sample)), float(np.max(sample))
    return {
        "mean": float(np.mean(sample)), "median": float(np.median(sample)),
        "min": low, "max": high, "std": float(np.std(sample)), "range_of_motion": high - low,
        "peak_absolute": float(np.max(np.abs(sample))),
    }


def extract_features(points, view, direction, cfg):
    """Compute features from pixel trajectories. Invalid points are NaN."""
    features = {}
    reasons = {}
    for side in ("left", "right"):
        shoulder, elbow, wrist, hip, knee, ankle = (
            points[:, INDEX[f"{side}_{joint}"]]
            for joint in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle")
        )
        bend = projected_angles(hip, knee, ankle, cfg.min_segment_px)
        features[f"{side}_knee_angle"] = bend
        features[f"{side}_knee_flexion"] = 180 - bend
        features[f"{side}_knee_alignment"] = 180 - bend
        features[f"{side}_hip_angle"] = projected_angles(shoulder, hip, knee, cfg.min_segment_px)
        features[f"{side}_elbow_angle"] = projected_angles(shoulder, elbow, wrist, cfg.min_segment_px)

    ls, rs, lh, rh = (points[:, i] for i in TORSO)
    shoulders, hips = (ls + rs) / 2, (lh + rh) / 2
    torso = shoulders - hips
    length = np.linalg.norm(torso, axis=1)
    if view == "side":
        for single_side in (ls - lh, rs - rh):
            missing = ~np.isfinite(length)
            torso[missing] = single_side[missing]
            length[missing] = np.linalg.norm(single_side[missing], axis=1)
    lean = np.degrees(np.arctan2(torso[:, 0], -torso[:, 1]))
    lean[(length <= cfg.min_segment_px) | (torso[:, 1] >= 0)] = np.nan
    features["forward_lean"] = lean if direction == "right" else -lean
    features["lateral_lean"] = lean
    for key, left, right in (("pelvic_tilt", lh, rh), ("shoulder_tilt", ls, rs)):
        diff = left - right
        tilt = np.degrees(np.arctan2(diff[:, 1] * np.sign(diff[:, 0]), np.abs(diff[:, 0])))
        tilt[np.abs(diff[:, 0]) <= cfg.min_segment_px] = np.nan
        features[key] = tilt
    midline_length = np.linalg.norm(shoulders - hips, axis=1)
    displacement_valid = np.isfinite(midline_length) & (midline_length > cfg.min_segment_px)
    displacement = np.full(len(points), np.nan)
    if displacement_valid.any():
        y = hips[displacement_valid, 1]
        displacement[displacement_valid] = (np.median(y) - y) / np.median(midline_length[displacement_valid])
    features["pelvis_vertical"] = displacement
    for key, metric in DEFINITIONS.items():
        if view not in metric.views:
            reasons[key] = f"Requires {' or '.join(sorted(metric.views))} camera view."
        elif key == "forward_lean" and direction == "unknown":
            reasons[key] = "Could not determine the runner’s facing direction."
        if key in reasons:
            features[key] = np.full(len(points), np.nan)
    return features, reasons


def summarize_features(features, reasons, cfg):
    output = {}
    for key, metric in DEFINITIONS.items():
        values = features[key]
        count = int(np.isfinite(values).sum())
        coverage = count / len(values)
        stats = statistics(values) if count >= cfg.min_samples else None
        reason = reasons.get(key) or (None if stats else "Too few frames with all required valid landmarks.")
        output[key] = {
            "name": metric.name, "definition": metric.definition, "unit": metric.unit,
            "status": "available" if stats else "unavailable",
            "value": stats["mean"] if stats else None, "statistics": stats,
            "valid_sample_count": count, "coverage": coverage,
            "reliability": (
                "unsupported_view" if key in reasons and reasons[key].startswith("Requires") else
                ("high_coverage" if coverage >= cfg.high_coverage else "limited_coverage")
                if stats else "insufficient_data"
            ),
            "unavailable_reason": reason,
        }
    return output
