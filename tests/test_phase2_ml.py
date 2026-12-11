"""Phase II software tests. These artificial examples are never research data."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from runform.ml.batch import write_json
from runform.ml.features import SCHEMA_VERSION, clip_features, feature_schema
from runform.ml.inference import assess_ml, sha256
from runform.ml.reference import evaluate_events
from runform.ml.train import fit_target, runner_partitions, validate_protocol

TARGET = "excessive_forward_trunk_lean"
FEATURE = "forward_lean.median"


def _features():
    report = {
        "analysis_status": "measurements_only", "camera_view": {"value": "side", "confidence": .9},
        "running_direction": {"value": "left"},
        "configuration": {key: {} for key in ("image", "signals", "pose", "enhancement")},
        "model_information": {"model_sha256": "fixture-only"},
        "quality_assessment": {"valid_pose_coverage": .9, "interpolated_frame_count": 0},
        "processing_summary": {"frames_analyzed": 5},
        "biomechanical_metrics": {
            "forward_lean": {"coverage": .8, "status": "available", "statistics": {
                "mean": 4., "median": 4., "min": 1., "max": 7., "std": 2., "range_of_motion": 6.,
            }},
            "lateral_lean": {"coverage": 0., "status": "unavailable"},
        },
        "asymmetry_analysis": {"status": "unavailable"},
        "temporal_metrics": {"status": "unavailable", "valid_cycle_count": 0, "configuration": {}},
    }
    return clip_features(report, {"forward_lean": np.array([1., 3., np.nan, 5., 7.])})


def _artifact(root, features):
    import joblib
    from sklearn.dummy import DummyClassifier

    folder = root / TARGET
    folder.mkdir()
    model = folder / "pipeline.joblib"
    joblib.dump(DummyClassifier(strategy="prior").fit(np.array([[1.], [4.], [8.]]), [0, 1, 1]), model)
    path = folder / "model_metadata.json"
    meta = {
        "target": TARGET, "schema_version": SCHEMA_VERSION, "level": "clip", "feature_order": [FEATURE],
        "feature_schema": feature_schema("clip", [FEATURE]), "required_features": [FEATURE],
        "views": ["side"], "minimum_metric_coverage": {"forward_lean": .7},
        "minimum_score": .6, "artifact_sha256": sha256(model), "dependencies": {},
        "processing_fingerprint": features["processing_fingerprint"], "feature_ranges": {FEATURE: [1., 8.]},
        "model_version": "test-artifact",
    }
    write_json(path, meta)
    return folder, model, path


def _prediction(features, root):
    result = assess_ml(features, 5., root)
    return next(row for row in result["predictions"] if row["target"] == TARGET)


def test_features_use_supported_frames_and_leave_unknowns_missing():
    features = _features()
    assert features["values"][FEATURE] == 4
    assert features["values"]["forward_lean.p10"] == pytest.approx(1.6)
    assert features["values"]["lateral_lean.mean"] is None
    assert features["values"]["gait.cadence_spm"] is None
    assert feature_schema("clip", [FEATURE])["features"][0]["unit"] == "deg"


def test_optional_artifact_requires_approval_and_abstains_on_bad_inputs(tmp_path):
    features = _features()
    assert _prediction(features, tmp_path)["status"] == "unavailable"
    folder, model, meta = _artifact(tmp_path, features)
    assert _prediction(features, tmp_path)["status"] == "unavailable"
    write_json(folder / "deployment_approval.json", {
        "approved": True, "reviewer": "software fixture", "reference": "test",
        "metadata_sha256": sha256(meta),
    })
    prediction = _prediction(features, tmp_path)
    assert prediction["status"] == "available"
    assert prediction["supporting_features"][0]["value"] == features["values"][FEATURE]
    assert prediction["score_type"] == "uncalibrated_model_score"
    assert "camera view" in _prediction({**features, "camera_view": "rear"}, tmp_path)["unavailable_reason"]
    outside = {**features, "values": {FEATURE: 500.}}
    assert "outside" in _prediction(outside, tmp_path)["unavailable_reason"]
    missing = {**features, "values": {FEATURE: None}}
    assert "missing" in _prediction(missing, tmp_path)["unavailable_reason"]
    model.write_bytes(b"modified")
    assert _prediction(features, tmp_path)["status"] == "unavailable"


def _groups():
    return pd.DataFrame([
        {"runner_id": f"r{runner}", "video_sha256": f"{runner}-{label}", "label": label}
        for runner in range(8) for label in range(2)
    ])


def test_folds_and_final_holdout_have_disjoint_runners():
    data = _groups()
    train, test, splits = runner_partitions(data, ["r6", "r7"], 3, 42)
    assert set(data.iloc[train].runner_id).isdisjoint(data.iloc[test].runner_id)
    assert all(set(data.iloc[train[a]].runner_id).isdisjoint(data.iloc[train[b]].runner_id) for a, b in splits)
    data.loc[12, "video_sha256"] = data.loc[0, "video_sha256"]
    with pytest.raises(ValueError, match="same video"):
        runner_partitions(data, ["r6", "r7"], 3, 42)


def test_blank_protocol_cannot_enable_classifier():
    path = Path(__file__).resolve().parents[1] / "configs/phase2/target_template.json"
    with pytest.raises(ValueError, match="independent label protocol"):
        validate_protocol(json.loads(path.read_text(encoding="utf8")))


def test_event_matching_penalizes_missing_and_duplicate_estimates():
    def event(timestamp):
        return {"timestamp": timestamp, "type": "initial_contact", "side": "left"}

    result = evaluate_events([event(1.), event(2.)], [event(.97), event(1.01), event(4.)], .05)["left_initial_contact"]
    assert result["matched"] == 1
    assert result["mae"] == pytest.approx(.01)
    assert result["precision"] == pytest.approx(1 / 3)
    assert result["recall"] == .5


def test_research_fitting_and_export_with_artificial_software_fixture(tmp_path):
    pytest.importorskip("xgboost")
    pytest.importorskip("pyarrow")
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    config = {
        "target": TARGET, "operational_definition": "artificial software test only",
        "protocol_version": "test", "label_provenance": "synthetic test fixture",
        "reuse_permission": "fixture", "participant_linkage_reference": "fixture", "quality_gate_reference": "fixture",
        "features": [FEATURE], "required_features": [FEATURE], "views": ["side"],
        "minimum_metric_coverage": {"forward_lean": .7}, "min_dev_prediction_coverage": .8,
        "holdout_runner_ids": ["r6", "r7"], "folds": 2, "search_iterations": 1,
    }
    write_json(prepared / "preparation_metadata.json", {"configuration": config})
    data = _groups().assign(
        dataset_id="software-fixture", dataset_version="test", video_id=lambda d: d.video_sha256, cycle_id=None,
        feature_version=SCHEMA_VERSION, processing_fingerprint=_features()["processing_fingerprint"],
        target=TARGET, interval="",
    )
    data[FEATURE] = data.label * 3 + 2
    data.to_parquet(prepared / "prepared.parquet", index=False)
    report = fit_target(prepared, tmp_path / "research")
    assert report["test_before_abstention"]["runners"] == 2
    assert len(report["development_comparison"]) == 6
    assert (tmp_path / "research" / f"{TARGET}.zip").is_file()
    assert _prediction(_features(), tmp_path / "research")["status"] == "unavailable"
