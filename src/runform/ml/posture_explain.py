"""Exact interventional SHAP on the held-out scores, using development rows only as background."""

import json
import math
import os

import numpy as np

from .batch import write_json
from .inference import sha256
from .motion import MODEL_PATH, NAMES, load_motion, scores
from .posture_data import FEATURES


def exact_shap(pipeline, background, samples):
    """Integrate all coalitions over the empirical joint distribution of absent inputs."""
    n = samples.shape[1]
    ids = np.arange(2**n)
    bits = 1 << np.arange(n)
    masks = (ids[:, None] & bits) != 0
    hybrids = np.where(masks[None, :, None, :], samples[:, None, None, :], background)
    values = scores(pipeline, hybrids.reshape(-1, n)).reshape(hybrids.shape[:-1]).mean(axis=2)
    contributions = []
    for j, bit in enumerate(bits):
        subset = ids[~masks[:, j]]
        weights = [1 / (n * math.comb(n-1, int(k))) for k in masks[subset].sum(axis=1)]
        contributions.append((values[:, subset + bit] - values[:, subset]) @ weights)
    phi = np.column_stack(contributions)
    np.testing.assert_allclose(values[:, 0] + phi.sum(axis=1), scores(pipeline, samples), atol=1e-10)
    return float(values[0, 0]), phi


def main():
    import pandas as pd

    from .posture_trial import REPORTS, split_data

    report = json.loads((REPORTS / "evaluation_results.json").read_bytes())
    digest = os.getenv("RUNFORM_MOTION_SHA256")
    if digest != report["artifact_sha256"] or sha256(FEATURES) != report["feature_sha256"]:
        raise ValueError("Use the evaluated CSV and pin the trusted model digest.")
    dev, test = split_data(pd.read_csv(FEATURES, dtype={"filename_group": str},
                                       float_precision="round_trip"))
    pipeline = load_motion(MODEL_PATH, digest)["pipeline"]
    baseline, phi = exact_shap(pipeline, dev[NAMES].to_numpy(float), test[NAMES].to_numpy(float))
    expected = {item["recording_id"]: item["score"] for item in report["test_recordings"]}
    np.testing.assert_allclose(baseline + phi.sum(axis=1), test.recording_id.map(expected), atol=1e-10)
    importance = dict(zip(NAMES, np.abs(phi).mean(axis=0).tolist()))
    write_json(REPORTS / "motion_shap.json", {
        "artifact_sha256": digest, "baseline_mean_score": baseline, "mean_absolute_shap": importance,
        "contributions": {key: dict(zip(NAMES, row.tolist())) for key, row in zip(test.recording_id, phi)},
    })
    print("SHAP additivity verified for", len(test), "recordings.", importance)


if __name__ == "__main__":
    main()
