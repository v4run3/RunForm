"""Reference trajectories and comparisons in the decoded video clock and camera plane."""

from __future__ import annotations

import csv
import io
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.optimize import linear_sum_assignment

from runform.pose.biomechanics import DEFINITIONS, extract_features
from runform.pose.signals import INDEX, SignalConfig


@dataclass
class MarkerTrajectories:
    times: np.ndarray
    markers: dict[str, np.ndarray]
    units: str
    rate_hz: float


def read_trc(path):
    """Read the OpenSim TRC format, retaining missing marker coordinates."""
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.reader(stream, delimiter="\t")
        if next(rows)[0] != "PathFileType":
            raise ValueError("This file does not declare an OpenSim TRC header.")
        setup = dict(zip(next(rows), next(rows)))
        labels = next(rows)
        next(rows)
        indices = [index for index in range(2, len(labels), 3) if labels[index].strip()]
        names = [labels[index].strip() for index in indices]
        if len(set(names)) != len(names) or len(names) != int(setup["NumMarkers"]):
            raise ValueError("TRC marker names do not match the header.")
        samples = [row for row in rows if row and row[0].strip()]
    times = np.asarray([float(row[1]) for row in samples])
    if not len(times) or not np.isfinite(times).all() or (np.diff(times) <= 0).any():
        raise ValueError("TRC timestamps must be finite and strictly increasing.")
    markers = {}
    for name, i in zip(names, indices):
        markers[name] = np.asarray([
            [float(row[j]) if j < len(row) and row[j].strip() else np.nan for j in range(i, i + 3)]
            for row in samples
        ])
    return MarkerTrajectories(times, markers, setup["Units"], float(setup["DataRate"]))


def read_c3d(path):
    """Read documented C3D point labels, rate, residuals and physical units."""
    import ezc3d

    source = ezc3d.c3d(str(path))
    points = source["parameters"]["POINT"]
    xyz = source["data"]["points"][:3]
    residuals = source["data"]["meta_points"]["residuals"][0]
    names = [name.strip() for name in points["LABELS"]["value"]]
    if len(set(names)) != len(names) or len(names) != xyz.shape[1]:
        raise ValueError("Provide a C3D with unambiguous point labels.")
    rate = float(points["RATE"]["value"][0])
    start = source["header"]["points"]["first_frame"]
    tracks = {name: np.where(residuals[i, :, None] >= 0, xyz[:, i].T, np.nan) for i, name in enumerate(names)}
    return MarkerTrajectories((start + np.arange(xyz.shape[2])) / rate, tracks, points["UNITS"]["value"][0], rate)


def read_biocv_camera(path):
    """Bath calibration format: dimensions, K, world→camera transform, distortion."""
    data = np.asarray([float(value) for value in Path(path).read_text(encoding="utf8").split()])
    if data.shape != (32,) or not np.isfinite(data).all():
        raise ValueError("Expected 32 numbers in the published BioCV calibration format.")
    return {"width": int(data[0]), "height": int(data[1]), "intrinsic": data[2:11].reshape(3, 3),
            "world_to_camera": data[11:27].reshape(4, 4), "distortion": data[27:32]}


def manual_rear_lean(rows):
    """Calculate the canonical 2D rear-view angle from separately marked points."""
    references = []
    for row in rows:
        data = np.full((1, len(INDEX), 2), np.nan)
        for name in ("left_shoulder", "right_shoulder", "left_hip", "right_hip"):
            data[0, INDEX[name]] = [float(row[f"{name}_{axis}"]) for axis in ("x", "y")]
        lean = extract_features(data, "rear", "unknown", SignalConfig())[0]["lateral_lean"][0]
        if np.isfinite(lean):
            references.append({"frame": int(row["frame"]), "metric": "lateral_lean",
                               "value": float(lean), "unit": "deg"})
    return references


def projected_reference(trajectory, calibration, options, frame_times, view, direction):
    """Apply explicit camera synchronization and joint-center mapping before measuring."""
    import cv2

    if not options.get("alignment_reference") or not options.get("marker_mapping_reference"):
        raise ValueError("Document the camera clock alignment and anatomical marker mapping.")
    time_scale = float(options["reference_seconds_per_video_second"])
    offset = float(options["reference_time_at_video_zero_sec"])
    units_factor = float(options["reference_units_to_calibration_units"])
    tolerance = float(options["maximum_reference_alignment_sec"])
    if (not np.isfinite([time_scale, offset, units_factor, tolerance]).all()
            or min(time_scale, units_factor, tolerance) <= 0):
        raise ValueError("Invalid units or synchronization parameters.")
    t = np.asarray(frame_times, dtype=float) * time_scale + offset
    times = trajectory.times
    xyz_to_cam = calibration["world_to_camera"]
    nearest = np.searchsorted(times, t).clip(0, len(times) - 1)
    prev = np.maximum(0, nearest - 1)
    nearest = np.where(np.abs(times[prev] - t) <= np.abs(times[nearest] - t), prev, nearest)
    matched = (np.abs(times[nearest] - t) <= tolerance) & (t >= times[0]) & (t <= times[-1])
    projected = np.full((len(t), len(INDEX), 2), np.nan)
    for landmark, names in options["joint_centers"].items():
        if not isinstance(names, list) or not names:
            raise ValueError("Each joint center needs one or more verified markers.")
        xyz = np.mean([trajectory.markers[name][nearest] for name in names], axis=0) * units_factor
        camera = xyz @ xyz_to_cam[:3, :3].T + xyz_to_cam[:3, 3]
        valid = matched & np.isfinite(camera).all(axis=1) & (camera[:, 2] > 0)
        if valid.any():
            xy, _ = cv2.projectPoints(camera[valid], np.zeros(3), np.zeros(3),
                                      calibration["intrinsic"], calibration["distortion"])
            projected[valid, INDEX[landmark]] = xy.reshape(-1, 2)
    return extract_features(projected, view, direction, SignalConfig())[0]


def error_stats(residuals):
    values = np.asarray(residuals)
    if not len(values):
        return {"matched": 0, "mae": None, "rmse": None, "mean_bias": None, "loa95": None}
    bias = float(values.mean())
    sd = float(values.std(ddof=1)) if len(values) > 1 else None
    return {"matched": int(len(values)), "mae": float(np.abs(values).mean()),
            "rmse": float(np.sqrt(np.mean(values**2))), "mean_bias": bias,
            "loa95": [bias - 1.96 * sd, bias + 1.96 * sd] if sd is not None else None}


def evaluate_events(actual, estimates, tolerance):
    grouped = defaultdict(lambda: ([], []))
    for source, rows in enumerate((actual, estimates)):
        for row in rows:
            timestamp = float(row["timestamp"])
            if not np.isfinite(timestamp) or row["side"] not in {"left", "right"} or row["type"] not in {"initial_contact", "toe_off"}:
                raise ValueError("Invalid reference event.")
            grouped[(row["side"], row["type"])][source].append(timestamp)
    output = {}
    for (side, event), (reference, predicted) in grouped.items():
        residuals = np.asarray(predicted)[None, :] - np.asarray(reference)[:, None]
        distance = np.abs(residuals)
        invalid = 1 + tolerance * (len(reference) + len(predicted))
        rows, cols = linear_sum_assignment(np.where(distance <= tolerance, distance, invalid))
        errors = residuals[rows, cols][distance[rows, cols] <= tolerance]
        num = len(errors)
        output[f"{side}_{event}"] = {
            **error_stats(errors), "reference_events": len(reference), "estimated_events": len(predicted),
            "precision": num / len(predicted) if predicted else None,
            "recall": num / len(reference) if reference else None,
            "f1": 2 * num / (len(reference) + len(predicted)),
        }
    return output


def alternate_event_candidates(frames, landmarks, direction, *, window_sec, minimum_distance_px):
    """Research baseline: pelvis-relative ankle extrema within continuous observed runs."""
    from scipy.signal import find_peaks

    from runform.pose.signals import runs

    if window_sec <= 0 or minimum_distance_px < 0 or direction not in {"left", "right"}:
        raise ValueError("Specify a direction and a development-defined candidate protocol.")
    t = np.array([float(row["timestamp_sec"]) for row in frames])
    if len(t) < 3 or np.any(np.diff(t) <= 0):
        return []
    dt = np.median(np.diff(t))
    candidates = []
    sign = 1 if direction == "right" else -1
    for side in ("left", "right"):
        coordinates = {name: np.full(len(t), np.nan) for name in ("hip", "ankle")}
        for row in landmarks:
            for name, series in coordinates.items():
                if row["landmark"] == f"{side}_{name}" and row["observed_valid"] == "1":
                    series[int(row["frame"])] = float(row["processed_x_px"])
        trace = sign * (coordinates["ankle"] - coordinates["hip"])
        present = np.isfinite(trace) & np.r_[True, np.diff(t) <= 1.8 * dt]
        for start, end in runs(present):
            for label, multiplier in (("initial_contact", 1), ("toe_off", -1)):
                peaks, _ = find_peaks(trace[start:end] * multiplier,
                                      distance=max(1, round(window_sec / dt)), prominence=minimum_distance_px)
                candidates.extend({"side": side, "type": label, "timestamp": float(t[start + i])} for i in peaks)
    return candidates


def evaluate_export(archive_path, *, metrics=(), events=(), reference_cycles=(), event_window=None, tolerance=.15,
                    cadence=None, alternate=None):
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("Specify a positive event-matching tolerance in seconds.")
    with ZipFile(archive_path) as archive:
        report = json.loads(archive.read("analysis.json"))
        gait = json.loads(archive.read("gait.json"))
        with archive.open("frames.csv") as stream:
            frame_rows = list(csv.DictReader(io.TextIOWrapper(stream, encoding="utf8")))
        alternative = None
        if alternate:
            with archive.open("landmarks.csv") as stream:
                alternative = alternate_event_candidates(
                    frame_rows, list(csv.DictReader(io.TextIOWrapper(stream, encoding="utf8"))),
                    report["running_direction"]["value"], **alternate)
    errors = defaultdict(list)
    pairs = []
    counts = defaultdict(int)
    for row in metrics:
        name = row["metric"]
        frame = int(row["frame"])
        if row["unit"] != DEFINITIONS[name].unit or not 0 <= frame < len(frame_rows):
            raise ValueError("Reference frame or metric unit does not match the decoded export.")
        value = float(row["value"])
        if not np.isfinite(value):
            raise ValueError("Reference values must be finite.")
        counts[name] += 1
        for variant in (name, f"{name}_unfiltered"):
            measured = frame_rows[frame][variant]
            if measured != "":
                error = float(measured) - value
                errors[variant].append(error)
                pairs.append({"frame": frame, "metric": variant, "reference": value,
                              "measured": float(measured), "error": error})
    result = {"metrics": {
        variant: {**error_stats(errors[variant]), "reference_samples": count, "coverage": len(errors[variant]) / count}
        for name, count in counts.items() for variant in (name, f"{name}_unfiltered")
    }, "reference_pairs": pairs, "gait_status": report["temporal_metrics"]["status"]}
    if event_window is not None:
        start, stop = event_window
        if not np.isfinite([start, stop]).all() or not 0 <= start < stop:
            raise ValueError("Specify the independently reviewed video interval.")
        restrict = lambda items: [row for row in items if start <= float(row["timestamp"]) < stop]  # noqa: E731
        result["events"] = evaluate_events(restrict(events), restrict(gait["events"]), tolerance)
        result["event_window_sec"] = [start, stop]
        result["tolerance_sec"] = tolerance
        if alternative is not None:
            result["ankle_extrema_research_events"] = evaluate_events(restrict(events), restrict(alternative), tolerance)
    elif events:
        raise ValueError("Event evaluation requires the interval that was exhaustively annotated.")
    if reference_cycles:
        eligible, detected = 0, 0
        for reference in reference_cycles:
            eligible += 1
            detected += any(
                cycle["side"] == reference["side"] and all(
                    abs(cycle[key] - float(reference[key])) <= tolerance for key in ("contact_sec", "toe_off_sec", "end_sec")
                ) for cycle in gait["cycles"]
            )
        result["complete_cycles"] = {"reference": eligible, "matched": detected, "coverage": detected / eligible}
    if cadence is not None:
        estimate = report["temporal_metrics"]["cadence_spm"]
        result["cadence_steps_per_min"] = {"reference": cadence, "estimated": estimate,
                                           "absolute_error": None if estimate is None else abs(estimate - cadence)}
    return result
