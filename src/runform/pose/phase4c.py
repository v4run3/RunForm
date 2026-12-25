"""Independent Phase 4C review scoring. Run from the repository root."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from .phase4b import METRICS

EVENTS = ("initial_contact", "toe_off")
TOLERANCE = .1


def errors(values):
    a = np.asarray(values, float)
    return dict(n=len(a), mae=float(np.abs(a).mean()) if a.size else None,
                rmse=float(np.sqrt(np.mean(a*a))) if a.size else None,
                bias=float(a.mean()) if a.size else None)


def ratio(a, b):
    return a / b if b else None


def match(pred, ref):
    """Maximum cardinality within tolerance, then minimum total absolute error."""
    delta = np.subtract.outer(pred, ref)
    cost = np.where(abs(delta) <= TOLERANCE + 1e-9, abs(delta), len(pred)+1)
    i, j = linear_sum_assignment(cost)
    return [(int(a), int(b)) for a, b in zip(i, j) if cost[a, b] <= TOLERANCE + 1e-9]


def reference(points, sign):
    p = {k: np.asarray(v, float) for k, v in points.items()}
    out = {}
    for name, keys in [("knee_flexion_deg", ("hip", "knee", "ankle")),
                       ("elbow_angle_deg", ("shoulder", "elbow", "wrist"))]:
        if all(k in p for k in keys):
            a, b, c = (p[k] for k in keys)
            u, v = a-b, c-b
            length = np.linalg.norm(u)*np.linalg.norm(v)
            if length:
                angle = float(np.degrees(np.arccos(np.clip(u @ v / length, -1, 1))))
                out[name] = 180-angle if name.startswith("knee") else angle
    if all(k in p for k in ("shoulder", "opposite_shoulder", "hip", "opposite_hip")):
        hip = (p["hip"]+p["opposite_hip"])/2
        torso = (p["shoulder"]+p["opposite_shoulder"])/2-hip
        if torso[1] < 0:
            out["trunk_lean_deg"] = float(np.degrees(np.arctan2(sign*torso[0], -torso[1])))
            out["scale"] = float(np.linalg.norm(torso))
            if "heel" in p and "toe" in p:
                out["offset"] = sign*((p["heel"][0]+p["toe"][0])/2-hip[0])
    return out


def score(report, rows):
    """rows maps (side, frame) to a human annotation for this single clip."""
    video = report["video"]
    fps = video["fps"]
    n = video["decoded_frames"]
    reviewed = {}
    for (side, frame), row in rows.items():
        if side not in ("left", "right") or not 0 <= frame < n:
            raise ValueError("Invalid frame or anatomical side")
        if row["event"] not in (*EVENTS, "none", "", "unclear", "unobservable"):
            raise ValueError("Unknown event")
        if row.get("pattern", "") not in ("", "ahead", "level", "behind", "unclear", "unobservable"):
            raise ValueError("Unknown placement")
        for point in row.get("points", {}).values():
            if len(point) != 2 or not (0 <= point[0] < video["width"] and 0 <= point[1] < video["height"]):
                raise ValueError("Invalid pixel coordinates")
        if row["event"] in (*EVENTS, "none"):
            reviewed[side, frame] = row
    contacts = {k: reference(v.get("points", {}), 1 if report["direction"] == "right" else -1)
                for k, v in reviewed.items() if v["event"] == EVENTS[0]}
    scales = [x["scale"] for x in contacts.values() if "scale" in x]
    for v in contacts.values():
        if "offset" in v:
            v["foot_offset_torso"] = v["offset"]/float(np.median(scales))
    matches = {}
    event_scores = {}
    for kind in EVENTS:
        residuals = []
        predicted = actual = 0
        for side in ("left", "right"):
            # Never match across an unreviewed or unclear frame.
            indices = sorted(i for s, i in reviewed if s == side)
            for group in np.split(indices, np.where(np.diff(indices) > 1)[0]+1):
                if not len(group):
                    continue
                ref = [int(i) for i in group if reviewed[side, i]["event"] == kind]
                pred = [e for e in report["events"] if e["type"] == kind and e["side"] == side
                        and not e["flags"] and group[0] <= e["frame"] <= group[-1]]
                predicted += len(pred)
                actual += len(ref)
                for i, j in match([e["timestamp"] for e in pred], [f/fps for f in ref]):
                    residuals.append(1000*(pred[i]["timestamp"]-ref[j]/fps))
                    if kind == EVENTS[0]:
                        matches[side, pred[i]["frame"]] = (side, ref[j])
        m = len(residuals)
        event_scores[kind] = dict(timing_ms=errors(residuals), predicted=predicted, reference=actual,
                                  missed=actual-m, extra=predicted-m, detection=ratio(m, actual),
                                  precision=ratio(m, predicted), missed_fraction=ratio(actual-m, actual))
    values = {k: [] for k in METRICS}
    tp = fp = fn = tn = 0
    for stride in report["strides"]:
        key = matches.get((stride["side"], stride["contact_frame"]))
        if stride["flags"] or key is None:
            continue
        for k in values:
            if k in contacts[key] and stride[k] is not None:
                values[k].append(stride[k]-contacts[key][k])
        label = reviewed[key].get("pattern")
        if label in ("ahead", "level", "behind") and stride["foot_offset_torso"] is not None:
            positive = stride["foot_offset_torso"] > 0
            tp += int(positive and label == "ahead")
            fp += int(positive and label != "ahead")
            fn += int(not positive and label == "ahead")
            tn += int(not positive and label != "ahead")
    total = len(report["strides"])
    accepted = sum(not s["flags"] for s in report["strides"])
    return dict(reviewed_side_frames=len(reviewed), missing_side_frames=2*n-sum(bool(v["event"]) for v in rows.values()),
                unclear_or_unobservable=sum(v["event"] in ("unclear", "unobservable") for v in rows.values()),
                events=event_scores, accepted_strides=accepted, candidate_strides=total,
                rejected_stride_fraction=ratio(total-accepted, total),
                contact_errors={k: dict(**errors(v), reference_count=sum(k in x for x in contacts.values()),
                                        coverage=ratio(len(v), sum(k in x for x in contacts.values()))) for k,v in values.items()},
                ahead_at_matched_contact=dict(tp=tp, fp=fp, fn=fn, tn=tn, precision=ratio(tp,tp+fp), recall=ratio(tp,tp+fn)))


def evaluate(data):
    if data["protocol"] != "4c-v1" or not data["reviewer"].strip():
        raise ValueError("Expected a named 4C review")
    rows = {"A": {}, "B": {}}
    for key, row in data["rows"].items():
        clip, frame, side = key.split("/")
        rows[clip][side, int(frame)] = row
    return {clip: score(json.loads(Path(f"reports/phase4b_{key}.json").read_bytes()), rows[clip])
            for clip, key in [("A", "011ce0"), ("B", "a0071a")]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("review", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = json.loads(args.review.read_bytes())
    result = dict(reviewer=data["reviewer"], tolerance_sec=TOLERANCE, clips=evaluate(data))
    with args.output.open("x", encoding="utf8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
