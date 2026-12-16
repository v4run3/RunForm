"""Software fixtures only. They are unrelated to any experimental recordings."""

import joblib
import numpy as np
import pandas as pd
import pytest

from runform.ml.batch import read_rows
from runform.ml.features import feature_schema
from runform.ml.inference import sha256
from runform.ml.motion import (
    GATES,
    NAMES,
    VERSION,
    load_motion,
    motion_assessment,
    restriction,
    scores,
)
from runform.ml.posture_data import DOI, LICENSE
from runform.ml.posture_explain import exact_shap
from runform.ml.posture_extract import group_token, write_table
from runform.ml.posture_features import partitions, summarize_block, validate_manifest
from runform.ml.posture_trial import MODELS, fit, split_data


def test_source_and_label_alignment(tmp_path):
    name = "Runner10(1) - 9km_h - Trim_norm.MOV"
    token = group_token(name)
    assert token == group_token("Runner10 - 12km_h_norm.MOV")
    assert token != group_token("Runner1 - 12km_h_norm.MOV")
    assert group_token("IMG_5384 - 13km_h - Trim_norm.MOV") is None
    with pytest.raises(ValueError):
        group_token("unknown.mov")
    source = [{"id": "rid", "filename": name, "content_details": {"sha256_hash": "digest"}}]
    path = tmp_path / "manifest.csv"
    write_table(path, [{
        "recording_id": "rid", "source_file": name, "filename_group": token,
        "participant_id": None, "sha256": "digest", "license": LICENSE,
        "verified_labels": None, "label_source": None,
    }])
    rows = read_rows(path)
    validate_manifest(rows, source)
    for key in ("filename_group", "participant_id", "recording_id", "verified_labels",
                "sha256", "label_source", "license"):
        with pytest.raises(ValueError):
            validate_manifest([{**rows[0], key: "unmatched"}], source)
    with pytest.raises(ValueError):
        validate_manifest(rows * 2, source)


def test_block_summary_and_missing_values():
    values = np.arange(60, dtype=float).reshape(20, 3)
    values[0, 0] = np.nan
    result = summarize_block(values)
    assert list(result) == NAMES
    assert result[NAMES[0]] == pytest.approx(np.nanmean(values[:, 0]))
    assert result[NAMES[1]] == pytest.approx(np.nanstd(values[:, 0]))
    values[:5, 0] = np.nan
    assert all(v is None for v in summarize_block(values).values())
    assert all(v is None for v in summarize_block(values[:2]).values())


def test_filename_groups_disjoint_and_fixed():
    rows = [{"filename_group": str(i // 2), "recording_id": i, "processing_fingerprint": "fixture",
             "exclusion": None} for i in range(30)]
    assignment = partitions(rows)
    assert assignment == partitions(rows[::-1])
    table = pd.DataFrame(rows)
    table["split"] = table.filename_group.map(assignment)
    dev, test = split_data(table)
    assert not set(dev.filename_group) & set(test.filename_group)
    assert test.filename_group.nunique() == 5
    assert dev.groupby("filename_group").split.nunique().max() == 1
    table.loc[test.index[0], "split"] = "fold1"
    with pytest.raises(ValueError, match="split"):
        split_data(table)


def report():
    return {
        "camera_view": {"automatic_value": "side", "changed": False},
        "running_direction": {"source": "automatic"},
        "video_metadata": {"duration_sec": 29, "effective_sampling_hz": 30,
                           "irregular_frame_intervals": False},
        "ml_features": {
            "processing_fingerprint": "fixture", "analysis_status": "measurements_only",
            "camera_view": "side", "facing_direction": "right", "values": dict.fromkeys(NAMES, 2.0),
            "quality": {"valid_pose_coverage": 1.0,
                        "metric_coverage": dict.fromkeys(GATES["minimum_metric_coverage"], 1.0)},
        },
    }


def test_abstain_on_quality_view_or_no_artifact(monkeypatch, tmp_path):
    monkeypatch.delenv("RUNFORM_MOTION_SHA256", raising=False)
    assert "disabled" in motion_assessment(report())["unavailable_reason"]
    monkeypatch.setenv("RUNFORM_MOTION_MODEL", str(tmp_path / "missing.joblib"))
    monkeypatch.setenv("RUNFORM_MOTION_SHA256", "missing")
    assert "missing" in motion_assessment(report())["unavailable_reason"]
    for section, name, value in [
        ("camera_view", "automatic_value", "front"), ("camera_view", "changed", True),
        ("ml_features", "camera_view", "rear"), ("ml_features", "facing_direction", "left"),
        ("video_metadata", "duration_sec", 2), ("video_metadata", "effective_sampling_hz", None),
        ("running_direction", "source", "override"),
    ]:
        data = report()
        data[section][name] = value
        assert restriction(data)
        assert motion_assessment(data)["deviation_score"] is None
    data = report()
    data["ml_features"]["values"][NAMES[0]] = None
    assert "missing" in restriction(data)
    data = report()
    data["ml_features"]["quality"]["metric_coverage"]["right_hip_angle"] = 0.5
    assert "coverage" in restriction(data)


@pytest.mark.parametrize("name", MODELS)
def test_pinned_round_trip_and_output(monkeypatch, tmp_path, name):
    monkeypatch.setattr("runform.ml.motion.PACKAGES", ())
    x = np.random.default_rng(7).normal(size=(16, len(NAMES)))
    pipeline = fit(name, x)
    if name == "PCA":
        z = pipeline[0].transform(x)
        residual = z - pipeline[1].inverse_transform(pipeline[1].transform(z))
        np.testing.assert_allclose(scores(pipeline, x), np.mean(residual**2, axis=1))
    if name == "Isolation Forest":
        baseline, contributions = exact_shap(pipeline, x[:10], x[10:])
        assert baseline == pytest.approx(scores(pipeline, x[:10]).mean())
        np.testing.assert_allclose(baseline + contributions.sum(axis=1), scores(pipeline, x[10:]))
    path = tmp_path / "fixture.joblib"
    model = {
        "model_name": name, "model_version": VERSION, "dataset_version": DOI, "gates": GATES,
        "schema": feature_schema("clip", NAMES), "pipeline": pipeline, "dependencies": {},
        "reference_count": len(x), "reference_median": float(np.median(scores(pipeline, x))),
        "score_type": "fixture", "processing_fingerprint": "fixture",
    }
    joblib.dump(model, path)
    digest = sha256(path)
    loaded = load_motion(path, digest)
    np.testing.assert_array_equal(scores(pipeline, x), scores(loaded["pipeline"], x))
    monkeypatch.setenv("RUNFORM_MOTION_MODEL", str(path))
    monkeypatch.setenv("RUNFORM_MOTION_SHA256", digest)
    result = motion_assessment(report())
    assert result["prediction_status"] == "available"
    assert result["predicted_labels"] == [] and result["prediction_probabilities"] == {}
    assert result["deviation_score"] == pytest.approx(scores(pipeline, np.full((1, 6), 2.0))[0])
    assert {item["name"] for item in result["supporting_features"]} == set(NAMES)
    other = report()
    other["ml_features"]["processing_fingerprint"] = "changed"
    assert "settings" in motion_assessment(other)["unavailable_reason"]
    path.write_bytes(b"invalid")
    with pytest.raises(ValueError, match="checksum"):
        load_motion(path, digest)
    assert motion_assessment(report())["prediction_status"] == "unavailable"
