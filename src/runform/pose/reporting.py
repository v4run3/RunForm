"""Measurement provenance, descriptive observations and full-resolution export."""

from __future__ import annotations

import csv
import io
import json
import math
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from .landmarks import POSE_LANDMARK_NAMES


def finite_number(value):
    return float(value) if math.isfinite(value) else None


def observations_for(metrics, timing, comparison):
    observations = []
    for key in ("left_knee_flexion", "right_knee_flexion", "forward_lean", "lateral_lean"):
        metric = metrics[key]
        if metric["status"] == "available" and metric["reliability"] == "high_coverage":
            stats = metric["statistics"]
            observations.append({
                "kind": "measurement", "metric": key,
                "text": f'{metric["name"]} averaged {stats["mean"]:.1f}° across '
                        f'{metric["valid_sample_count"]} supported frames, with a range from '
                        f'{stats["min"]:.1f}° to {stats["max"]:.1f}°.',
            })
    pelvis = metrics["pelvis_vertical"]
    if pelvis["reliability"] == "high_coverage":
        excursion = pelvis["statistics"]["range_of_motion"]
        observations.append({
            "kind": "measurement", "metric": "pelvis_vertical",
            "text": f'Projected hip height varied by {excursion:.2f} torso lengths across '
                    f'{pelvis["valid_sample_count"]} supported frames.',
        })
    if timing["status"] == "estimated":
        observations.append({
            "kind": "estimate", "metric": "cadence_spm",
            "text": f'Alternating contact estimates gave {timing["cadence_spm"]:.1f} steps/min '
                    f'across {timing["valid_cycle_count"]} same-foot cycles, counting both sides.',
        })
    if comparison["status"] == "available":
        observations.append({
            "kind": "within_runner_comparison", "metric": "waveform_rmse",
            "text": f'Left and right average knee flexion differed by {comparison["waveform_rmse"]:.1f}° '
                    'RMS after aligning cycles by initial contact.',
        })
    return observations


def posture_review_for(report, features, timestamps):
    """Give one review action per supported posture finding."""
    view = report["camera_view"]
    metrics = report["biomechanical_metrics"]
    recommendations = []
    if report["analysis_status"] != "insufficient_data":
        for key, suggestion in (
            ("forward_lean", "Review your shoulder-to-hip line at the same point in several strides. "
             "If you see a repeated bend at the waist, try a short repeat at the same easy pace "
             "with a tall torso and compare the two clips."),
            ("lateral_lean", "Check whether your shoulders drift to the same side of your hips at "
             "matching points in several strides. If the shift repeats, try a short repeat at the "
             "same easy pace with your torso comfortably centered over your hips."),
        ):
            metric = metrics[key]
            if metric["reliability"] != "high_coverage":
                continue
            values = features[key]
            supported = np.flatnonzero(np.isfinite(values))
            if timestamps[supported[-1]] - timestamps[supported[0]] < 1.0:
                continue
            typical = metric["statistics"]["median"]
            example = supported[np.argmin(np.abs(values[supported] - typical))]
            sign = "positive toward the running direction" if key == "forward_lean" else "positive toward image right"
            recommendations.append({
                "metric": key, "title": metric["name"],
                "evidence": f"Median projected angle {typical:.1f}° across {metric['coverage']:.0%} of frames "
                            f"({sign}).",
                "example_time_sec": float(timestamps[example]),
                "suggestion": suggestion,
            })
        if view["value"] == "side":
            for joint, suggestion in (
                ("knee", "Check the bend and extension through several strides. Compare between sides only at matching phases."),
                ("elbow", "Watch the arm swing at the same pace. A wrist hidden behind the torso can change this projected angle."),
            ):
                evidence = []
                for side in ("left", "right"):
                    metric = metrics[f"{side}_{joint}_angle"]
                    if metric["reliability"] != "high_coverage" or metric["valid_sample_count"] < 5:
                        continue
                    stats = metric["statistics"]
                    evidence.append(f"{side.title()} mean {stats['mean']:.1f}°, excursion "
                                    f"{stats['range_of_motion']:.1f}° ({metric['coverage']:.0%} coverage).")
                if evidence and timestamps[-1] - timestamps[0] >= 1:
                    recommendations.append({"metric": f"{joint}_movement", "title": f"Projected {joint} movement",
                                            "evidence": " ".join(evidence), "suggestion": suggestion})
            timing = report["temporal_metrics"]
            if timing["status"] == "estimated":
                recommendations.append({
                    "metric": "estimated_timing", "title": "Cadence and gait timing",
                    "evidence": f"Estimated {timing['cadence_spm']:.1f} steps/min. Mean stance "
                                f"{timing['stance_sec']['mean']:.3f} s and swing {timing['swing_sec']['mean']:.3f} s "
                                f"over {timing['valid_cycle_count']} same-foot cycles.",
                    "suggestion": "Check the contact markers against the video. Only accepted intervals contribute. "
                                  "Short sequences may differ from the full recording.",
                })
        phase = report["asymmetry_analysis"]
        if phase["status"] == "available":
            cycles = phase["valid_cycles"]
            recommendations.append({
                "metric": "knee_flexion_phase", "title": "Knee flexion through the stride",
                "evidence": f"Compared {cycles['left']} left and {cycles['right']} right cycles at matching "
                            f"phases. The average curves differed by {phase['waveform_rmse']:.1f}° RMS.",
                "suggestion": "Use the cycle-aligned chart to see where the knee angles differ. "
                              "Check if the pattern repeats in another clip filmed from the same view and at the same pace.",
            })
    capture_guidance = None
    if not recommendations and not report["quality_assessment"]["multiple_people_blocked_measurements"]:
        if view["changed"]:
            capture_guidance = "Use one steady camera angle throughout the clip."
        elif report["analysis_status"] == "insufficient_data":
            capture_guidance = "Keep one runner in view from head to toe. Use a steady camera and make sure the shoulders and hips are visible."
        elif view["value"] in {"unknown", "oblique"}:
            capture_guidance = "Film squarely from the side for forward lean, or directly behind the runner for side-to-side lean."
        elif view["value"] == "side" and report["running_direction"]["value"] == "unknown":
            capture_guidance = "For a side-view clip, select the runner’s facing direction if you can see it clearly."
        else:
            capture_guidance = "Use a longer, steady clip with the runner’s shoulders and hips clearly visible."
    return {"recommendations": recommendations, "capture_guidance": capture_guidance}


def plot_samples(timestamps, features, coverage, cap=600):
    """Keep extrema and mark missing segments in bounded chart payloads."""
    return {
        key: _plot_signal(timestamps, values, cap)
        for key, values in {**features, "landmark_coverage": coverage}.items()
    }


def _plot_signal(timestamps, values, cap):
    if len(values) <= cap:
        return [[float(t), finite_number(value)] for t, value in zip(timestamps, values)]
    points = []
    for group in np.array_split(np.arange(len(values)), cap // 3):
        data = values[group]
        finite = np.flatnonzero(np.isfinite(data))
        absent = np.flatnonzero(~np.isfinite(data))
        indices = set()
        if finite.size:
            indices.update([finite[np.argmin(data[finite])], finite[np.argmax(data[finite])]])
        if absent.size:
            indices.add(absent[0])
        for index in sorted(indices):
            i = group[index]
            points.append([float(timestamps[i]), finite_number(values[i])])
    return points


def write_export(
    path, report, timestamps, dimensions, image_quality, filters, people, raw, pixels, processed, observed,
    interpolated, rejected, raw_features, features, events, cycles,
):
    path.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(path, "w", compression=ZIP_DEFLATED, compresslevel=3) as archive:
        archive.writestr("analysis.json", json.dumps(report, allow_nan=False, ensure_ascii=False, indent=2))
        archive.writestr("gait.json", json.dumps({"events": events, "cycles": cycles}, allow_nan=False))
        with archive.open("frames.csv", "w") as file, io.TextIOWrapper(file, encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow([
                "frame", "timestamp_sec", "width_px", "height_px", "poses_detected", "mean_gray",
                "gray_std", "laplacian_variance", "enhancements", "valid_landmark_fraction",
                *features, *[f"{key}_unfiltered" for key in features],
            ])
            for index, timestamp in enumerate(timestamps):
                writer.writerow([
                    index, timestamp, *dimensions[index], people[index], *image_quality[index], filters[index],
                    float(np.mean(observed[index])), *[finite_number(v[index]) for v in features.values()],
                    *[finite_number(v[index]) for v in raw_features.values()],
                ])
        with archive.open("landmarks.csv", "w") as file, io.TextIOWrapper(file, encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow([
                "frame", "timestamp_sec", "landmark_id", "landmark", "x_norm", "y_norm", "z_model",
                "visibility", "presence", "world_x_model", "world_y_model", "world_z_model", "x_px", "y_px",
                "processed_x_px", "processed_y_px", "observed_valid", "interpolated", "jump_rejected",
            ])
            for index, timestamp in enumerate(timestamps):
                for joint, name in enumerate(POSE_LANDMARK_NAMES):
                    writer.writerow([
                        index, timestamp, joint, name,
                        *[finite_number(v) for v in raw[index, joint]],
                        *[finite_number(v) for v in pixels[index, joint]],
                        *[finite_number(v) for v in processed[index, joint]],
                        int(observed[index, joint]), int(interpolated[index, joint]), int(rejected[index, joint]),
                    ])
