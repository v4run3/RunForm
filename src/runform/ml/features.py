"""Versioned ML features built from the canonical signed 2D measurements."""

from __future__ import annotations

import hashlib
import json

import numpy as np

from runform.pose.biomechanics import DEFINITIONS

SCHEMA_VERSION = "runform-ml-1"
STATISTICS = ("mean", "median", "min", "max", "std", "range_of_motion")
QUANTILES = {"p10": 10, "p90": 90}
TIMING_UNITS = {
    "step_sec": "s", "stride_sec": "s", "stance_sec": "s", "swing_sec": "s",
    "stance_fraction": "fraction", "swing_fraction": "fraction",
}
PHASE_UNITS = {
    "waveform_rmse": "deg", "peak_flexion_difference": "deg", "range_of_motion_difference": "deg",
}
STRIDE_UNITS = {
    "ankle_ahead_of_hip": "torso lengths", "heel_ahead_of_hip": "torso lengths",
    "tibia_at_contact": "deg", "leg_at_contact": "deg",
    "knee_at_contact": "deg", "knee_stance_mean": "deg", "knee_swing_max": "deg",
    "knee_rom": "deg", "forward_lean_at_contact": "deg", "forward_lean_stance_mean": "deg",
    "forward_lean_mean": "deg", "forward_lean_std": "deg",
    "elbow_excursion": "deg", "vertical_hip_excursion": "torso lengths",
    **{key: value for key, value in TIMING_UNITS.items() if key != "step_sec"},
}
TARGETS = {
    "overstriding": ("stride", ("side",), ("ankle_ahead_of_hip", "knee_at_contact")),
    "excessive_forward_trunk_lean": ("clip", ("side",), ("forward_lean.median",)),
    "excessive_backward_trunk_lean": ("clip", ("side",), ("forward_lean.median",)),
    "excessive_lateral_trunk_lean": ("clip", ("front", "rear"), ("lateral_lean.median",)),
    "pelvic_drop": ("clip", ("front", "rear"), ("pelvic_tilt.range_of_motion",)),
    "atypical_knee_movement": ("stride", ("side",), ("knee_at_contact", "knee_swing_max")),
    "phase_matched_asymmetry": ("clip", ("side",), ("knee_phase.waveform_rmse",)),
    "excessive_vertical_oscillation": ("clip", ("side",), ("pelvis_vertical.range_of_motion",)),
    "atypical_arm_movement": ("clip", ("side",), ("left_elbow_angle.range_of_motion", "right_elbow_angle.range_of_motion")),
}


def feature_units(level):
    if level == "stride":
        return STRIDE_UNITS.copy()
    if level != "clip":
        raise ValueError(f"Unsupported feature level: {level}")
    return {
        **{f"{key}.{stat}": entry.unit for key, entry in DEFINITIONS.items()
           for stat in (*STATISTICS, *QUANTILES)},
        **{f"gait.{key}.{stat}": unit for key, unit in TIMING_UNITS.items()
           for stat in ("mean", "std")},
        **{f"knee_phase.{key}": unit for key, unit in PHASE_UNITS.items()},
        "gait.cadence_spm": "steps/min", "gait.step_left_minus_right_sec": "s",
        "gait.stance_left_minus_right_sec": "s",
    }


def feature_schema(level, names=None):
    units = feature_units(level)
    return {"version": SCHEMA_VERSION, "level": level, "features": [
        {"name": name, "unit": units[name],
         "definition": DEFINITIONS[name.split(".")[0]].definition
         if name.split(".")[0] in DEFINITIONS else name.replace("_", " ")}
        for name in (names if names is not None else units)
    ]}


def processing_fingerprint(report):
    config = report["configuration"]
    comparable = {key: config[key] for key in ("image", "signals", "pose", "enhancement")}
    comparable["gait"] = report["temporal_metrics"]["configuration"]
    payload = {"schema": SCHEMA_VERSION, "configuration": comparable, "model": report["model_information"]}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def clip_features(report, signals):
    """Use full-resolution observed samples, keeping unsupported numbers null."""
    values = dict.fromkeys(feature_units("clip"))
    coverage = {}
    for key, metric in report["biomechanical_metrics"].items():
        coverage[key] = metric["coverage"]
        if metric["status"] != "available":
            continue
        stats = metric["statistics"]
        for name in STATISTICS:
            values[f"{key}.{name}"] = stats[name]
        signal = np.asarray(signals[key])
        for name, percentile in QUANTILES.items():
            values[f"{key}.{name}"] = float(np.percentile(signal[np.isfinite(signal)], percentile))
    gait = report["temporal_metrics"]
    if gait["status"] == "estimated":
        for key in TIMING_UNITS:
            for stat in ("mean", "std"):
                values[f"gait.{key}.{stat}"] = (gait[key] or {}).get(stat)
        values["gait.cadence_spm"] = gait["cadence_spm"]
        values["gait.step_left_minus_right_sec"] = gait["step_left_minus_right_sec"]
        by_side = gait["timing_by_side"]
        left, right = (by_side[side]["stance_sec"] for side in ("left", "right"))
        if left and right:
            values["gait.stance_left_minus_right_sec"] = left["mean"] - right["mean"]
    phase = report["asymmetry_analysis"]
    if phase["status"] == "available":
        for key in PHASE_UNITS:
            values[f"knee_phase.{key}"] = phase[key]
    quality = report["quality_assessment"]
    return {
        "version": SCHEMA_VERSION, "processing_fingerprint": processing_fingerprint(report),
        "level": "clip", "camera_view": report["camera_view"]["value"],
        "facing_direction": report["running_direction"]["value"],
        "analysis_status": report["analysis_status"], "values": values,
        "quality": {"metric_coverage": coverage, "valid_pose_coverage": quality["valid_pose_coverage"],
                    "gait_status": gait["status"], "valid_cycles": gait["valid_cycle_count"],
                    "camera_view_agreement": report["camera_view"]["confidence"],
                    "interpolated_frame_fraction": quality["interpolated_frame_count"] /
                    report["processing_summary"]["frames_analyzed"]},
    }


def eligibility(features, metadata):
    """Apply the same label-independent gates in preparation and inference."""
    if features["analysis_status"] == "insufficient_data":
        return "The analysis did not establish a stable single-runner track."
    if features["camera_view"] not in metadata["views"]:
        return "This model does not support the camera view."
    if metadata["level"] == "stride" and features["quality"]["gait_status"] != "estimated":
        return "Automatic gait events are unavailable."
    for name in metadata["required_features"]:
        if features["values"].get(name) is None:
            return f"Required measurement is missing: {name}."
    for name, minimum in metadata["minimum_metric_coverage"].items():
        if features["quality"]["metric_coverage"].get(name, 0) < minimum:
            return f"Measurement coverage is too low: {name}."
    return None
