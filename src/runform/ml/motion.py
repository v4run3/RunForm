"""Research-only movement comparisons. No class labels, probabilities or thresholds."""

from __future__ import annotations

import hashlib
import io
import logging
import os
from pathlib import Path

import numpy as np

from .features import eligibility, feature_schema
from .inference import dependency_version
from .posture_data import DOI

MODEL_PATH = Path("data/models/trained/running_posture.joblib")
VERSION = "runform-motion-1"
METRICS = ("right_knee_angle", "right_hip_angle", "forward_lean")
NAMES = [f"{key}.{stat}" for key in METRICS for stat in ("mean", "std")]
GATES = {
    "level": "clip", "views": ["side"], "required_features": NAMES,
    "minimum_metric_coverage": dict.fromkeys(METRICS, 0.8),
}
PACKAGES = ("scikit-learn", "joblib", "numpy", "scipy", "mediapipe", "opencv-contrib-python")


def restriction(report):
    features = report["ml_features"]
    issue = eligibility(features, GATES)
    if issue:
        return issue
    if (report["camera_view"]["automatic_value"] != "side" or report["camera_view"]["changed"]
            or report["running_direction"]["source"] != "automatic"
            or features["facing_direction"] != "right"):
        return "The reference requires an automatic right-facing profile."
    video = report["video_metadata"]
    if not (14 <= (video["duration_sec"] or 0) <= 30 and
            29 <= (video["effective_sampling_hz"] or 0) <= 31 and not video["irregular_frame_intervals"]):
        return "Use a steady 14 to 30 second recording at 30 fps for this comparison."
    if features["quality"]["valid_pose_coverage"] < 0.8:
        return "Too few frames have a reliable torso track."
    if not all(np.isfinite(features["values"][name]) for name in NAMES):
        return "Model measurements must be finite."
    if features["values"]["right_knee_angle.std"] < 1:
        return "Too little observed knee movement for a running comparison."
    return None


def scores(pipeline, x):
    """Score in standardized coordinates. Larger values mean more deviation."""
    normalized = pipeline[0].transform(x)
    model = pipeline[1]
    if hasattr(model, "inverse_transform"):
        reconstruction = model.inverse_transform(model.transform(normalized))
    elif hasattr(model, "score_samples"):
        return -model.score_samples(normalized)
    else:
        reconstruction = model.predict(normalized)
    return np.mean(np.square(normalized - reconstruction), axis=1)


def load_motion(path, digest):
    """The trusted operator must pin the bytes before any pickle deserialization."""
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("Motion model checksum mismatch.")
    import joblib

    bundle = joblib.load(io.BytesIO(data))
    if (bundle["model_version"] != VERSION or bundle["dataset_version"] != DOI
            or bundle["schema"] != feature_schema("clip", NAMES) or bundle["gates"] != GATES
            or bundle["dependencies"] != {name: dependency_version(name) for name in PACKAGES}):
        raise ValueError("Incompatible model or preprocessing environment.")
    return bundle


def explain(bundle, x):
    pipeline = bundle["pipeline"]
    z = pipeline[0].transform(x)[0]
    score = float(scores(pipeline, x)[0])
    # Counterfactual input sensitivity with the other measurements held fixed.
    replaced = np.repeat(x, len(NAMES), axis=0)
    np.fill_diagonal(replaced, pipeline[0].mean_)
    sensitivity = score - scores(pipeline, replaced)
    if not np.isfinite(np.r_[z, score, sensitivity]).all():
        raise ValueError("Invalid score.")
    details = [
        {**entry, "value": float(x[0, i]), "reference_mean": float(pipeline[0].mean_[i]),
         "standard_deviations": float(z[i]), "score_difference": float(sensitivity[i])}
        for i, entry in enumerate(bundle["schema"]["features"])
    ]
    return score, sorted(details, key=lambda item: -abs(item["score_difference"]))


def motion_assessment(report):
    features = report["ml_features"]
    result = {
        "model_name": None, "model_version": None, "dataset_version": DOI,
        "prediction_status": "unavailable", "predicted_labels": [], "prediction_probabilities": {},
        "reliability_information": {
            "camera_view": features["camera_view"], **features["quality"],
            "limitations": "Small treadmill sample with unverified participant linkage. "
                           "The score cannot establish running quality or injury risk.",
        },
        "supporting_features": [], "unavailable_reason": None, "deviation_score": None,
        "reference_median": None, "reference_count": None, "score_type": None,
    }
    digest = os.getenv("RUNFORM_MOTION_SHA256")
    issue = restriction(report)
    if issue:
        result["unavailable_reason"] = issue
    elif not digest:
        result["unavailable_reason"] = "Experimental movement comparison is disabled."
    else:
        try:
            bundle = load_motion(os.getenv("RUNFORM_MOTION_MODEL", MODEL_PATH), digest)
            if bundle["processing_fingerprint"] != features["processing_fingerprint"]:
                result["unavailable_reason"] = "Pose model or processing settings differ from the reference."
                return result
            x = np.array([[features["values"][key] for key in NAMES]], dtype=float)
            score, details = explain(bundle, x)
            result.update(
                prediction_status="available", supporting_features=details, deviation_score=score,
                **{key: bundle[key] for key in ("model_name", "model_version", "reference_median",
                                               "reference_count", "score_type")},
            )
        except Exception:
            logging.getLogger(__name__).warning("Motion comparison unavailable", exc_info=True)
            result["unavailable_reason"] = "The reference model is missing, incompatible or unverifiable."
    return result
