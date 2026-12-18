"""Phase III software checks. Coordinates here are geometric test fixtures only."""

import json

import numpy as np
import pandas as pd
import pytest

from runform.ml import phase3_cache
from runform.ml.motion import NAMES, _deserialize, load_motion, motion_assessment
from runform.ml.phase3_baseline import ARTIFACT, PIN, ROOT, save_once
from runform.ml.phase3_models import DISTANCE, fold_pairs, trained
from runform.ml.phase3_reference import POINTS, measured_points
from runform.ml.posture_data import FEATURES
from runform.ml.posture_extract import cache_folder
from runform.pose.gait import GaitConfig, _chains


def test_readonly_baseline(tmp_path):
    path = tmp_path / "historical"
    save_once(path, b"original")
    save_once(path, b"original")
    with pytest.raises(ValueError, match="overwrite"):
        save_once(path, b"replacement")
    assert path.read_bytes() == b"original"


def test_cache_requires_matching_source_fingerprint_and_outputs(tmp_path, monkeypatch):
    monkeypatch.setattr(phase3_cache, "cache_folder", lambda _: tmp_path)
    item = dict(id="a", filename="IMG_0.mov", content_details={"sha256_hash": "ok"})
    meta = dict(video_sha256="ok", identity=dict(video_id="a", runner_id=None))
    report = dict(model_information=dict(model_sha256="model"),
                  ml_features=dict(processing_fingerprint="version"), video_metadata=dict(decoded_frames=870))
    (tmp_path/"manifest.json").write_text(json.dumps(meta))
    (tmp_path/"report.json").write_text(json.dumps(report))
    assert not phase3_cache.cached(item, "version", "model")
    for name in ("measurements.zip", "frames.parquet", "landmarks.parquet"):
        (tmp_path/name).write_bytes(b"fixture")
    assert phase3_cache.cached(item, "version", "model")
    assert not phase3_cache.cached(item, "changed", "model")
    assert not phase3_cache.cached(item, "version", "other")
    item["content_details"]["sha256_hash"] = "wrong"
    assert not phase3_cache.cached(item, "version", "model")


def test_distance_uses_training_scale_and_rejects_overlapping_groups():
    train = np.array([[0., 1.], [2., 5.]])
    score = trained(DISTANCE, train, 5)
    np.testing.assert_allclose(score([[1, 3], [3, 7]]), [0, 2])
    score([[10000, 50000]])
    np.testing.assert_allclose(score([[3, 7]]), [2])
    data = pd.DataFrame(dict(split=["a", "b"], filename_group=["same", "same"]))
    with pytest.raises(ValueError, match="group"):
        list(fold_pairs(data))


def test_blind_pixel_geometry_and_unknowns():
    points = dict.fromkeys(POINTS)
    points.update(right_hip=(20, 50), right_knee=(20, 80), right_ankle=(50, 80),
                  right_shoulder=(20, 10))
    task = dict(width=100, height=100)
    result = measured_points(points, task)
    assert result["right_knee_angle"] == pytest.approx(90)
    assert result["right_hip_angle"] == pytest.approx(180)
    assert result["forward_lean"] == pytest.approx(0)
    assert "right_elbow_angle" not in result
    points["right_ankle"] = (120, 0)
    with pytest.raises(ValueError, match="outside"):
        measured_points(points, task)
    points.pop("right_ankle")
    with pytest.raises(ValueError, match="Mark"):
        measured_points(points, task)


def test_gait_diagnostics_do_not_relax_flight_requirement():
    t = np.arange(35)/30
    episodes = [dict(side=side, contact_frame=i, contact_sec=t[i], toe_off_frame=i+5,
                     toe_off_sec=t[i+5], stance_sec=5/30)
                for i, side in [(1, "left"), (11, "right"), (21, "left")]]
    ground = {"torso_scale_px": 100, "clearance_traces": dict.fromkeys(("left", "right"), np.zeros(35))}
    failed = {}
    assert not _chains(episodes, t, ground, GaitConfig(), failed)
    assert failed["visible_flight"] == 2
    for signal in ground["clearance_traces"].values():
        signal[[7, 17]] = 20
    assert len(_chains(episodes, t, ground, GaitConfig())) == 1


@pytest.mark.skipif(not ARTIFACT.is_file(), reason="Requires locally verified study")
def test_preserved_artifact_reference_and_direction(monkeypatch):
    historical = json.loads((ROOT / "evaluation_results.json").read_bytes())["test_recordings"][0]
    report = json.loads((cache_folder(historical["recording_id"])/"report.json").read_bytes())
    monkeypatch.setenv("RUNFORM_MOTION_SHA256", PIN)
    monkeypatch.setenv("RUNFORM_MOTION_MODEL", str(ARTIFACT))
    _deserialize.cache_clear()
    assert load_motion(ARTIFACT, PIN) is load_motion(ARTIFACT, PIN)
    assert _deserialize.cache_info().misses == 1
    result = motion_assessment(report)
    assert result["deviation_score"] == pytest.approx(historical["score"])
    assert result["feature_schema_version"] == report["ml_features"]["version"]
    assert 0 <= result["reference_percentile"] <= 100
    items = result["supporting_features"]
    assert len(items) == len(NAMES)
    assert sum(i["shap_contribution"] for i in items) + result["shap_baseline"] == pytest.approx(historical["score"])
    assert all(i["reference_difference"] == i["value"] - i["reference_mean"] for i in items)
    assert FEATURES.exists()
    report["ml_features"]["facing_direction"] = "left"
    assert "right-facing" in motion_assessment(report)["unavailable_reason"]
