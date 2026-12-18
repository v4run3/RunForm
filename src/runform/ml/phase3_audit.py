"""Build anonymized full-cohort coverage and development-only feature and gait audits."""

from __future__ import annotations

import json
from collections import Counter
from zipfile import ZipFile

import numpy as np
import pandas as pd

from runform.pose.gait import GaitConfig, _chains, _episodes
from runform.pose.landmarks import POSE_LANDMARK_NAMES

from .batch import read_rows, write_json
from .features import feature_units
from .motion import NAMES, load_motion, scores
from .phase3_baseline import ARTIFACT, PIN, ROOT
from .posture_data import FEATURES, PROCESSED, inventory
from .posture_extract import cache_folder
from .posture_features import feature_row, validate_manifest
from .posture_trial import REPORTS, rho


def transition_audit(folder, report):
    # Historical Parquet conversion rounded some timestamps across local-ground window edges.
    with ZipFile(folder / "measurements.zip") as archive:
        landmarks = pd.read_csv(archive.open("landmarks.csv"), float_precision="round_trip",
                                usecols=["landmark_id", "timestamp_sec", "observed_valid",
                                         "processed_x_px", "processed_y_px"])
    xy = landmarks[["processed_x_px", "processed_y_px"]].to_numpy(float, copy=True)
    xy[landmarks.observed_valid.to_numpy() == 0] = np.nan
    t = landmarks[landmarks.landmark_id == 0].timestamp_sec.to_numpy()
    cfg = GaitConfig(**report["temporal_metrics"]["configuration"])
    events, ground = _episodes(xy.reshape(len(t), len(POSE_LANDMARK_NAMES), 2), t, cfg, 1)
    failed = {}
    sequences = _chains(events, t, ground, cfg, failed)
    if sum(len(seq)-2 for seq in sequences) != report["temporal_metrics"]["valid_cycle_count"]:
        raise ValueError("Replayed gait decisions differ from the original.")
    return {"candidate_pairs": max(0, len(events)-1), **failed}


def feature_audit(dev):
    channels = ["right_knee_angle", "right_hip_angle", "forward_lean", "right_elbow_angle",
                "left_elbow_angle", "left_knee_angle", "pelvis_vertical"]
    units = feature_units("clip")
    candidates = [f"{channel}.{stat}" for channel in channels
                  for stat in ("mean", "std", "range_of_motion", "p10", "p90")
                  if not (channel == "pelvis_vertical" and stat == "mean")]
    candidates += [name for name in units if name.startswith(("gait.", "knee_phase."))]
    candidates += ["elbow_cycle_sd", "vertical_cycle_excursion"]
    units.update(elbow_cycle_sd="deg", vertical_cycle_excursion="torso lengths")
    matrix = dev[candidates].copy()
    availability = []
    for name in candidates:
        channel = name.split(".")[0]
        available = int(matrix[name].count())
        if channel in channels:
            matrix.loc[dev[f"coverage_{channel}"] < .8, name] = np.nan
        valid = matrix[name].notna()
        availability.append(dict(feature=name, unit=units[name], measured=available,
                                 missing=len(dev)-available, supported=int(valid.sum()),
                                 supported_groups=dev.loc[valid, "filename_group"].nunique(),
                                 median=matrix[name].median() if valid.any() else None,
                                 sd=matrix[name].std(), unique=matrix[name].nunique()))
    pd.DataFrame(availability).to_csv(REPORTS / "feature_availability.csv", index=False)
    matrix.corr(method="spearman", min_periods=5).to_csv(REPORTS / "feature_correlation.csv")
    counts = matrix.notna().astype(int)
    (counts.T @ counts).to_csv(REPORTS / "feature_pair_counts.csv")


def audit():
    rows = read_rows(PROCESSED / "manifest.csv")
    validate_manifest(rows, inventory())
    history = {r["recording_id"]: r for r in read_rows(ROOT / FEATURES.name)}
    bundle = load_motion(ARTIFACT, PIN)
    coverage, development, supplemental, diagnostics = [], [], [], []
    for entry in rows:
        rid = entry["recording_id"]
        prior = history.get(rid)
        if bool(prior) != bool(entry["filename_group"]):
            raise ValueError("Original cohort membership changed.")
        split = prior["split"] if prior else "supplemental"
        folder = cache_folder(rid)
        report = json.loads((folder / "report.json").read_bytes())
        row = feature_row({**entry, "filename_group": entry["filename_group"] or None}, split)
        if row["processing_fingerprint"] != bundle["processing_fingerprint"]:
            raise ValueError("Cannot apply frozen pipeline to changed preprocessing.")
        if prior:
            if (row["exclusion"] or "") != prior["exclusion"] or row["filename_group"] != prior["filename_group"]:
                raise ValueError("Historical eligibility changed.")
            if not row["exclusion"]:
                np.testing.assert_allclose([row[n] for n in NAMES], [float(prior[n]) for n in NAMES])
        with ZipFile(folder / "measurements.zip") as archive:
            cycles = json.loads(archive.read("gait.json"))["cycles"]
        counts = Counter(c["side"] for c in cycles)
        if len(cycles) != row["cycles"]:
            raise ValueError("Cycle count mismatch.")
        timing = report["temporal_metrics"]
        quality = report["quality_assessment"]
        info = {key: row[key] for key in ("recording_id", "filename_group", "split", "camera_view",
                                           "pose_coverage", "landmark_coverage", "cycles", "exclusion")}
        info.update(status=report["analysis_status"], facing=report["running_direction"]["value"],
                    frames=report["video_metadata"]["decoded_frames"],
                    clock=report["video_metadata"]["timestamp_source"],
                    multiple_frames=quality["multiple_person_frames"],
                    discontinuities=quality["tracking_discontinuities"],
                    gait=timing["status"], gait_reason=timing["unavailable_reason"],
                    left_cycles=counts["left"], right_cycles=counts["right"],
                    phase=report["asymmetry_analysis"]["status"],
                    candidates=timing["evidence"].get("candidate_stance_episodes"),
                    sequences=timing["evidence"].get("accepted_sequences"),
                    measurements="|".join(k for k, m in report["biomechanical_metrics"].items()
                                          if m["status"] == "available"),
                    core_inputs=sum(row[n] is not None for n in NAMES),
                    eligible=not row["exclusion"])
        coverage.append(info)
        if not prior:
            probe = dict(recording_id=rid, reason=row["exclusion"], score=None, first=None, last=None, masked=None)
            for label, prefix in [("score", ""), ("first", "first_"), ("last", "last_"), ("masked", "masked_")]:
                x = [row[prefix + name] for name in NAMES]
                if not row["exclusion"] and None not in x:
                    probe[label] = float(scores(bundle["pipeline"], [x])[0])
            supplemental.append(probe)
        elif split != "test" and not row["exclusion"]:
            elbow = [c["elbow_excursion_deg"] for c in cycles
                     if c["side"] == "right" and c["elbow_excursion_deg"] is not None]
            row.update(elbow_cycle_sd=float(np.std(elbow)) if len(elbow) >= 2 else None,
                       vertical_cycle_excursion=(timing["vertical_hip_excursion_torso_lengths"] or {}).get("mean"))
            development.append(row)
            diagnostics.append(dict(recording_id=rid, cycles=len(cycles), **transition_audit(folder, report)))
    if len(coverage) != 93 or len(development) != 35 or len(supplemental) != 44:
        raise ValueError("Unexpected cohort sizes.")
    table = pd.DataFrame(coverage)
    table.to_csv(REPORTS / "full_dataset_coverage.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(REPORTS / "gait_transition_checks.csv", index=False)
    feature_audit(pd.DataFrame(development))
    supplemental_df = pd.DataFrame(supplemental)
    results = dict(artifact_sha256=PIN, records=supplemental, eligible=int(supplemental_df.score.count()),
                   limitation="Unknown participant identity. Overlap with development and historical test is possible.")
    for x, y in [("first", "last"), ("score", "masked")]:
        pairs = supplemental_df[[x, y]].dropna()
        results[f"{x}_{y}"] = dict(pairs=len(pairs), rho=rho(pairs[x].to_numpy(), pairs[y].to_numpy()))
    write_json(REPORTS / "supplemental_cohort_results.json", results)
    print(table.groupby(["split", "status"]).size())
    print(results["eligible"], results["first_last"], results["score_masked"])


if __name__ == "__main__":
    audit()
