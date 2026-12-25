"""Replay observed full-video MediaPipe exports through the Phase 4B stride reviewer."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from ..pose.phase4b import METRICS
from ..pose.phase4b import review as review_clip
from .posture_data import PROCESSED, RAW, inventory, verified

ROOT = Path("data/processed/phase4e")
QUALITY = ["mean_gray", "gray_std", "laplacian_variance", "valid_landmark_fraction"]
FEATURES = [*METRICS, "stride_sec", "stance_sec", "swing_sec", "cadence_spm", "stance_fraction",
            "prior_stride_change_sec", "peak_knee_flexion_deg", "elbow_range_deg", *QUALITY]


def split_verified(rows, mapping):
    """Require a documented external mapping per SHA and a prespecified participant split."""
    if not mapping or not rows:
        raise ValueError("No verified mapping or samples")
    assignments = {}
    out = []
    for row in rows:
        identity = mapping.get(row["sha256"], {})
        person = identity.get("participant_id", "").strip()
        part = identity.get("partition")
        if (not person or identity.get("verified") is not True or not identity.get("evidence", "").strip()
                or part not in {"train", "validation", "test"}
                or assignments.setdefault(person, part) != part):
            raise ValueError("Incomplete participant evidence or overlapping assignments")
        out.append(dict(row, participant_id=person, partition=part))
    if len(set(assignments.values())) != 3:
        raise ValueError("All three participant partitions must be populated")
    return out


def export_split(features, mapping_file, output):
    """Join a curator-supplied CSV to the stride inventory without changing the original."""
    mapping = {}
    with Path(mapping_file).open(encoding="utf-8-sig", newline="") as stream:
        for item in csv.DictReader(stream):
            digest = item["sha256"].strip().lower()
            if not digest or digest in mapping:
                raise ValueError("Each recording hash must appear exactly once")
            mapping[digest] = dict(item, verified=item["verified"].strip().lower() == "true")
    with Path(features).open(encoding="utf-8-sig", newline="") as stream:
        rows = split_verified(list(csv.DictReader(stream)), mapping)
    with Path(output).open("x", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def excluded_sources():
    """Keep unmatched content out of feature extraction, including probable derivatives."""
    paths = json.loads(Path("data/processed/phase4c/paths.json").read_bytes())
    known = {i["content_details"]["sha256_hash"] for i in inventory()}
    with Path("data/online_clip_tests/sources.csv").open(encoding="utf-8-sig") as handle:
        known.update(r["sha256"] for r in csv.DictReader(handle))
    reasons = {"videos": "local_origin_unverified", "output": "software_test_or_overlay",
               "pose_media": "pose_output", "online_clip_tests": "crop_or_overlay"}
    groups = {}
    with Path("reports/phase4c_inventory.csv").open() as handle:
        for row, raw in zip(csv.DictReader(handle), paths, strict=True):
            path = Path(raw)
            digest = row["sha256"]
            if digest in known:
                continue
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                    raise ValueError("Rebuild changed local inventory")
            reason = reasons.get(row["folder"], "user_upload" if path.name.startswith("source_") else "user_overlay")
            item = groups.setdefault(digest, dict(sha256=digest, inventory_ids=[], reasons=set(),
                                                  license="unverified", eligible=False))
            item["inventory_ids"].append(row["file_number"])
            item["reasons"].add(reason)
    for row in groups.values():
        row["inventory_ids"] = "|".join(row["inventory_ids"])
        row["reasons"] = "|".join(sorted(row["reasons"]))
    pd.DataFrame(groups.values()).to_csv("reports/phase4e_excluded.csv", index=False)


def replay(path, source, video, digest, licence):
    with ZipFile(path) as z:
        report = json.loads(z.read("analysis.json"))
        gait = json.loads(z.read("gait.json"))
        f = pd.read_csv(z.open("frames.csv"))
        if len(f) != report["video_metadata"]["decoded_frames"] or not np.array_equal(f.frame, np.arange(len(f))):
            raise ValueError("Incomplete export")
        points = {}
        if gait["events"]:
            data = pd.read_csv(z.open("landmarks.csv"), usecols=[
                "frame", "landmark", "observed_valid", "processed_x_px"])
            obs = data[(data.observed_valid == 1) & data.processed_x_px.notna()]
            points = dict(zip(zip(obs.frame, obs.landmark), obs.processed_x_px))
    review = review_clip(dict(report, source=video), gait, f.astype(str).to_dict("records"), points)
    identity = dict(dataset=source, video_id=video, sha256=digest, license=licence,
                    participant_id="", partition="unassigned")
    strides = []
    previous = {}
    for s in review["strides"]:
        key = (s["sequence"], s["side"])
        prior = previous.pop(key, None)
        if s["flags"]:
            continue
        previous[key] = s
        s["contact_sec"] = f.timestamp_sec.iloc[s["contact_frame"]]
        segment = f.iloc[s["contact_frame"]:s["end_frame"]]
        row = {k:s[k] for k in ("sequence","side","contact_frame","contact_sec","toe_off_frame","end_frame",
                                 *METRICS,"stride_sec","stance_sec","swing_sec","cadence_spm")}
        row.update(stance_fraction=s["stance_sec"]/s["stride_sec"],
                   prior_stride_change_sec=s["stride_sec"]-prior["stride_sec"] if prior else None)
        for col, dest in [("knee_flexion", "peak_knee_flexion_deg"), ("elbow_angle", "elbow_range_deg")]:
            a = segment[s["side"]+"_"+col]
            row[dest] = (a.max() if col=="knee_flexion" else a.max()-a.min()) if a.notna().all() else None
        strides.append({**identity, **row, **segment[QUALITY].mean().to_dict()})
    timing = report["temporal_metrics"]
    evidence = timing.get("evidence", {})
    reason = ""
    if not strides:
        reason = ("all_strides_flagged" if review["strides"] else
                  "no_stance_candidates" if evidence.get("candidate_stance_episodes")==0 else
                  timing["unavailable_reason"] or "no_eligible_sequence")
    events = [e for e in review["events"] if not e["flags"]]
    return dict(**identity, frames=len(f), pose_frames=int((f.poses_detected>0).sum()),
                pose_coverage=(f.poses_detected>0).mean(), view=report["camera_view"]["value"],
                direction=report["running_direction"]["value"], event_count=len(events),
                initial_contacts=sum(e["type"]=="initial_contact" for e in events),
                toe_offs=sum(e["type"]=="toe_off" for e in events),
                candidate_strides=len(review["strides"]), accepted_strides=len(strides),
                status="accepted" if strides else "rejected", reason=reason,
                transition_failures=json.dumps(evidence.get("failed_transition_checks", {})),
                flags=json.dumps([s["flags"] for s in review["strides"] if s["flags"]]),
                cadence_spm=review["session"]["cadence_spm"], independent_labels=""), strides


def sources():
    files = inventory()
    with ZipFile(RAW/"dataset.zip") as z:
        if sorted(z.namelist()) != sorted("Running Posture Analysis Dataset/"+i["filename"] for i in files):
            raise ValueError("Unexpected inventory")
        for item in files:
            rid = item["id"]
            digest = item["content_details"]["sha256_hash"]
            cache = PROCESSED/"cache"/rid/"9cr3fjhrzy"/rid
            meta = json.loads((cache/"manifest.json").read_bytes())
            if (not verified(item) or meta["video_sha256"] != digest or meta["identity"]["video_id"] != rid
                    or hashlib.sha256(z.read("Running Posture Analysis Dataset/"+item["filename"])).hexdigest()!=digest):
                raise ValueError(rid)
            yield cache/"measurements.zip", "9cr3fjhrzy.1", rid, digest, "CC BY 4.0"
    base = Path("data/online_clip_tests")
    for item in csv.DictReader((base/"sources.csv").open(encoding="utf-8-sig")):
        p = base/item["file"]
        if hashlib.sha256(p.read_bytes()).hexdigest()!=item["sha256"] or item["license"] not in {"CC BY 4.0","CC BY-SA 3.0"}:
            raise ValueError(p)
        out = ROOT/(p.stem+".zip")
        if not out.exists():
            from ..pose.service import analyze_pose_video_file
            analyze_pose_video_file(p, export_path=out)
        yield out, "online_controls", p.stem, item["sha256"], item["license"]


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    excluded_sources()
    videos, strides = [], []
    for args in sources():
        video, rows = replay(*args)
        videos.append(video)
        strides.extend(rows)
        if len(videos)%20==0:
            print(len(videos), flush=True)
    v = pd.DataFrame(videos)
    f = pd.DataFrame(strides)
    if v.sha256.duplicated().any():
        raise ValueError("Duplicate source")
    v.to_csv("reports/phase4e_video_results.csv", index=False)
    f.to_csv("reports/phase4e_feature_inventory.csv", index=False)
    print(len(v),len(f))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", nargs=2, metavar=("MAPPING_CSV", "NEW_OUTPUT_CSV"))
    args = parser.parse_args()
    if args.split:
        export_split("reports/phase4e_feature_inventory.csv", *args.split)
    else:
        main()
