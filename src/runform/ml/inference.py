"""Opt-in serving of reviewed, locally trusted RunForm artifacts."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
from scipy.special import expit

from .features import SCHEMA_VERSION, TARGETS, eligibility, feature_schema

LOG = logging.getLogger(__name__)


def sha256(path):
    with Path(path).open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
        return digest.hexdigest()


def dependency_version(name):
    try:
        return version(name)
    except PackageNotFoundError:
        if name == "xgboost":
            return version("xgboost-cpu")
        raise


def prediction_row(target, reason=None, **kwargs):
    return {
        "target": target, "predicted_class": None, "score": None, "score_type": None,
        "status": "unavailable" if reason else "available", "supporting_features": [],
        "analysis_interval": None, "model_version": None, "unavailable_reason": reason,
        **kwargs,
    }


def load_metadata(root, target):
    folder = root / target
    path = folder / "model_metadata.json"
    if not path.is_file():
        return None
    info = json.loads(path.read_text(encoding="utf8"))
    if info["target"] != target or info["schema_version"] != SCHEMA_VERSION:
        raise ValueError("Artifact schema or target is incompatible.")
    if info["level"] != "clip":
        return None
    if info["feature_schema"] != feature_schema(info["level"], info["feature_order"]):
        raise ValueError("Artifact feature definitions do not match this RunForm version.")
    proposal = TARGETS[target]
    if (not set(proposal[2]).issubset(info["required_features"])
            or not set(info["required_features"]).issubset(info["feature_order"])
            or not info["views"] or not set(info["views"]).issubset(proposal[1])):
        raise ValueError("Artifact is missing target-specific feature or view gates.")
    if not 0 <= info["minimum_score"] <= 1 or not info["minimum_metric_coverage"]:
        raise ValueError("Artifact lacks validated quality or score gates.")
    approval_path = folder / "deployment_approval.json"
    if not approval_path.is_file():
        return None
    approval = json.loads(approval_path.read_text(encoding="utf8"))
    if not (approval.get("approved") is True and approval.get("reviewer") and approval.get("reference")
            and approval.get("metadata_sha256") == sha256(path)):
        raise ValueError("Artifact approval is missing or does not match its metadata.")
    model = folder / "pipeline.joblib"
    if sha256(model) != info["artifact_sha256"]:
        raise ValueError("Artifact checksum failed.")
    return info, model


def explain(values, info):
    return [
        {**item, "value": values[item["name"]], "relationship": "Measured model input"}
        for item in info["feature_schema"]["features"] if values.get(item["name"]) is not None
    ]


def class_one_scores(pipeline, rows):
    """Rank binary predictions with raw model scores, without claiming calibration."""
    if hasattr(pipeline, "predict_proba"):
        return pipeline.predict_proba(rows)[:, list(pipeline.classes_).index(1)]
    return expit(pipeline.decision_function(rows))


def predict_target(target, features, info, model_path, duration):
    if features["processing_fingerprint"] != info["processing_fingerprint"]:
        return prediction_row(target, "Pose model or processing settings differ from the evaluated configuration.")
    issue = eligibility(features, info)
    if issue:
        return prediction_row(target, issue)
    for key, bounds in info["feature_ranges"].items():
        value = features["values"].get(key)
        if value is not None and not bounds[0] <= value <= bounds[1]:
            return prediction_row(target, f"Measurement is outside the evaluated range: {key}.")

    for package, expected in info["dependencies"].items():
        if dependency_version(package) != expected:
            return prediction_row(target, f"Artifact dependency version differs: {package}.")
    from joblib import load

    pipeline = load(model_path)
    row = np.array([[features["values"].get(key) for key in info["feature_order"]]], dtype=float)
    category = pipeline.predict(row)[0]
    positive = float(class_one_scores(pipeline, row)[0])
    score = positive if int(category) == 1 else 1 - positive
    if not math.isfinite(score) or score < info["minimum_score"]:
        return prediction_row(target, "Model score is below its evaluated acceptance threshold.")
    return prediction_row(
        target, predicted_class="present" if int(category) == 1 else "absent", score=score,
        score_type="uncalibrated_model_score", model_version=info["model_version"],
        supporting_features=explain(features["values"], info),
        analysis_interval=[0, duration] if duration is not None else None,
        explanation="These measured inputs support the model result. Their values do not establish causation.",
    )


def assess_ml(features, duration, artifact_root=None):
    setting = os.environ.get("RUNFORM_ML_ARTIFACTS")
    root = Path(artifact_root or setting) if artifact_root or setting else None
    predictions = []
    supported = []
    for target, (level, _, _) in TARGETS.items():
        reason = "No validated model is installed for this target."
        if level == "stride":
            reason = "Stride classification is reserved for research pending gait-event validation."
        elif root:
            try:
                artifact = load_metadata(root, target)
                if artifact:
                    supported.append(target)
                    predictions.append(predict_target(target, features, *artifact, duration))
                    continue
            except Exception:
                LOG.warning("RunForm ML artifact unavailable for %s", target, exc_info=True)
                reason = "The configured model could not be verified or loaded."
        predictions.append(prediction_row(target, reason))

    available = [row for row in predictions if row["status"] == "available"]
    versions = sorted({row["model_version"] for row in available})
    return {
        "status": "available" if available else "unavailable", "model_version": ", ".join(versions) or None,
        "supported_targets": supported, "predictions": predictions, "measurement_quality": features["quality"],
        "warnings": [] if root else ["Machine learning assessment is disabled until a validated model is configured."],
        "limitations": ["Classifications apply to the defined movement target and recording conditions.",
                        "Model scores are uncalibrated and are not medical assessments."],
    }
