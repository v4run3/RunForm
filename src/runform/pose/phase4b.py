"""Experimental side-view review of a RunForm video or its full measurement export."""

import argparse
import csv
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from .biomechanics import statistics

METRICS = ("foot_offset_torso", "trunk_lean_deg", "knee_flexion_deg", "elbow_angle_deg")
MAX_DURATION_RATIO = 1.15
MIN_PAIRS = 2
MIN_PATTERN = 3
AHEAD_FRACTION = .75


def paired(strides):
    """Pair contiguous opposite strides once, independently per contact metric."""
    result = {}
    for metric in METRICS:
        pairs = []
        i = 0
        while i + 1 < len(strides):
            a, b = strides[i:i + 2]
            i += 1
            if (a["sequence"] != b["sequence"] or a["side"] == b["side"]
                    or not a["contact_frame"] < b["contact_frame"] < a["end_frame"]
                    or a["flags"] or b["flags"]
                    or max(a["stride_sec"], b["stride_sec"]) >
                    MAX_DURATION_RATIO * min(a["stride_sec"], b["stride_sec"])
                    or a[metric] is None or b[metric] is None):
                continue
            left, right = (a, b) if a["side"] == "left" else (b, a)
            pairs.append((left["contact_frame"], right["contact_frame"], left[metric] - right[metric]))
            i += 1
        result[metric] = {
            "pair_count": len(pairs),
            "contact_frames_left_right": [p[:2] for p in pairs],
            "left_minus_right": statistics([p[2] for p in pairs]) if len(pairs) >= MIN_PAIRS else None,
        }
    return result


def feedback(valid, timing):
    if not valid:
        if timing["evidence"].get("candidate_stance_episodes") == 0:
            return ["No candidate stance passed the foot trajectory checks. Review foot visibility and motion."]
        return [timing["unavailable_reason"] or "No stride passed the event checks. Review foot visibility and timing."]
    notes = []
    for key, label, unit in zip(METRICS, ("Foot midpoint relative to pelvis", "Forward trunk lean",
                                         "Knee flexion", "Elbow angle"), ("torso lengths", "deg", "deg", "deg")):
        values = [s[key] for s in valid if s[key] is not None]
        if not values:
            notes.append(f"{label} unavailable at accepted contacts.")
            continue
        notes.append(f"{label} at contact averaged {np.mean(values):.2f} {unit} across "
                     f"{len(values)} of {len(valid)} accepted strides.")
        if key == "foot_offset_torso" and len(values) >= MIN_PATTERN:
            ahead = sum(v > 0 for v in values)
            if ahead >= AHEAD_FRACTION * len(values):
                notes.append(f"Foot midpoint appeared ahead of the pelvis in {ahead}/{len(values)} contacts. "
                             "Check the side view and adjacent frames for perspective and timing effects.")
    return notes


def review(report, gait, frames, points):
    timing = report["temporal_metrics"]
    meta = report["video_metadata"]
    times = np.array([float(f["timestamp_sec"]) for f in frames])
    dt = np.diff(times)
    if not np.isfinite(times).all() or np.any(dt <= 0):
        raise ValueError("Expected increasing frame times")
    direction = report["running_direction"]["value"]
    supported = (report["camera_view"]["value"] == "side" and not report["camera_view"]["changed"]
                 and direction in ("left", "right") and timing["status"] == "estimated")
    events, strides = [], []
    flags_by_frame = {}
    median_dt = np.median(dt) if dt.size else None
    for event in gait["events"] if supported else []:
        i, side = event["frame"], event["side"]
        flags = []
        if meta["timestamp_fallback_frames"]:
            flags.append("nominal_clock_in_clip")
        window = dt[max(0, i - 1):i + 1]
        if len(window) != 2 or np.max(window) > 1.5 * median_dt:
            flags.append("irregular_event_sampling")
        if any((j, side + "_" + name) not in points for j in range(i - 1, i + 2)
               for name in ("heel", "foot_index", "ankle")):
            flags.append("incomplete_foot_neighborhood")
        flags_by_frame[i] = flags
        events.append({**event, "flags": flags, "method": "experimental_ground_band",
                       "local_frame_spacing_ms": round(float(max(window)) * 1000, 2)})
    for cycle in gait["cycles"] if supported else []:
        s = {k: cycle[k] for k in ("side", "sequence", "contact_frame", "toe_off_frame",
                                   "end_frame", "stride_sec", "stance_sec", "swing_sec")}
        i, side = s["contact_frame"], s["side"]
        s["flags"] = sorted({flag for frame in range(i, s["end_frame"] + 1)
                             for flag in flags_by_frame.get(frame, ())})
        if np.max(dt[i:s["end_frame"]]) > 1.5 * median_dt:
            s["flags"].append("stride_sampling_gap")
        s["cadence_spm"] = 120 / s["stride_sec"]
        s["foot_offset_torso"] = None
        names = [side + "_heel", side + "_foot_index", "left_hip", "right_hip"]
        if all((i, name) in points for name in names):
            heel, toe, lh, rh = (points[i, name] for name in names)
            sign = 1 if direction == "right" else -1
            s["foot_offset_torso"] = sign * (heel + toe - lh - rh) / (2 * timing["evidence"]["torso_scale_px"])
        for key, column in zip(METRICS[1:], ("forward_lean", side + "_knee_flexion", side + "_elbow_angle")):
            value = float(frames[i][column] or "nan")
            s[key] = value if np.isfinite(value) else None
        s["missing_metrics"] = [k for k in METRICS if s[k] is None]
        strides.append(s)
    valid = [s for s in strides if not s["flags"]]
    summary = {}
    for key in (*METRICS, "stride_sec", "stance_sec", "swing_sec"):
        values = [s[key] for s in valid if s[key] is not None]
        summary[key] = {"count": len(values), "statistics": statistics(values)}
    cadence = 120 / np.mean([s["stride_sec"] for s in valid]) if valid else None
    return {
        "status": "experimental_unvalidated", "source": report["source"],
        "view": report["camera_view"], "direction": direction, "video": meta,
        "warnings": report["warnings"], "limitations": report["limitations"],
        "experimental_settings": {"gait": timing["configuration"], "max_duration_ratio": MAX_DURATION_RATIO,
                                  "min_pairs": MIN_PAIRS, "min_pattern_contacts": MIN_PATTERN,
                                  "ahead_fraction": AHEAD_FRACTION, "max_spacing_ratio": 1.5},
        "event_evidence": timing["evidence"], "events": events, "strides": strides,
        "session": {"accepted_strides": len(valid), "candidate_strides": len(strides),
                    "cadence_spm": cadence, "measurements": summary},
        "paired_contacts": paired(strides),
        "feedback": feedback(valid, timing),
    }


def live_review(report, events, cycles, times, features, measured):
    """Use the same observed pixels and contact measurements as the ZIP reviewer."""
    from .signals import INDEX

    frames = [{"timestamp_sec": t} for t in times]
    points = {}
    for event in events:
        i = event["frame"]
        for j in range(max(0, i-1), min(len(times), i+2)):
            for side in ("left", "right"):
                for joint in ("heel", "foot_index", "ankle", "hip"):
                    name = f"{side}_{joint}"
                    x = measured[j, INDEX[name], 0]
                    if np.isfinite(x):
                        points[j, name] = float(x)
        for name in ("forward_lean", event["side"] + "_knee_flexion", event["side"] + "_elbow_angle"):
            frames[i][name] = str(features[name][i])
    result = review(dict(report, source="video"), dict(events=events, cycles=cycles), frames, points)
    for stride in result["strides"]:
        stride["contact_sec"] = float(times[stride["contact_frame"]])
    return {k: result[k] for k in ("status", "session", "feedback", "strides", "paired_contacts")}


def export_review(archive, destination, source):
    with ZipFile(archive) as z:
        report = json.loads(z.read("analysis.json"))
        report["source"] = source
        gait = json.loads(z.read("gait.json"))
        frames = list(csv.DictReader(io.StringIO(z.read("frames.csv").decode())))
        with z.open("landmarks.csv") as stream:
            points = {(int(r["frame"]), r["landmark"]): float(r["processed_x_px"])
                      for r in csv.DictReader(io.TextIOWrapper(stream, encoding="utf8"))
                      if r["observed_valid"] == "1" and r["processed_x_px"]
                      and r["landmark"].endswith(("_hip", "_ankle", "_heel", "_foot_index"))}
    result = review(report, gait, frames, points)
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "review.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
    with (destination / "blind.csv").open("w", newline="", encoding="utf8") as out:
        writer = csv.writer(out)
        writer.writerow(["source", "frame", "timestamp_sec", "width_px", "height_px", "side",
                         "reviewer", "event", "uncertain", "foot_offset_torso", *METRICS[1:], "notes"])
        for f in frames:
            for side in ("left", "right"):
                writer.writerow(["clip/" + source, f["frame"], f["timestamp_sec"], f["width_px"], f["height_px"],
                                 side, *([""] * 8)])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--max-frames", type=int, default=0)
    args = parser.parse_args()
    if args.output.exists() or args.max_frames < 0:
        parser.error("Choose a new output directory and a nonnegative frame limit.")
    from .service import analyze_pose_video_file

    with TemporaryDirectory() as tmp:
        archive = Path(tmp) / "measurements.zip"
        analyze_pose_video_file(args.video, export_path=archive, max_frames=args.max_frames)
        result = export_review(archive, args.output, args.video.name)
    print("Experimental, unvalidated side-view estimates")
    print(*result["feedback"], sep="\n")
    print("Cadence (steps/min)", result["session"]["cadence_spm"])


if __name__ == "__main__":
    main()
