"""Unsupervised stability study. Freeze all configurations before scoring test groups."""

from __future__ import annotations

import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .batch import write_json
from .features import feature_schema
from .inference import dependency_version, sha256
from .motion import GATES, MODEL_PATH, NAMES, PACKAGES, VERSION, explain, load_motion, scores
from .posture_data import DOI, FEATURES
from .posture_features import FOLDS, SEED, partitions

REPORTS = Path("reports")
MODELS = ("PCA", "Isolation Forest", "Autoencoder")


def fit(name, x, seed=SEED):
    if not np.isfinite(x).all() or len(x) < 6:
        raise ValueError("Insufficient complete development measurements.")
    scaler = StandardScaler().fit(x)
    z = scaler.transform(x)
    if name == "Isolation Forest":
        model = IsolationForest(n_estimators=128, random_state=seed, n_jobs=1).fit(z)
    elif name == "PCA":
        model = PCA(n_components=2, svd_solver="full").fit(z)
    elif name == "Autoencoder":
        model = MLPRegressor(hidden_layer_sizes=(2,), activation="tanh", solver="adam",
                             learning_rate_init=0.01, alpha=0.1, max_iter=4000, tol=1e-5,
                             n_iter_no_change=60, random_state=seed).fit(z, z)
    else:
        raise ValueError("Unknown model.")
    return make_pipeline(scaler, model)


def rho(a, b):
    if len(a) < 3 or min(np.ptp(a), np.ptp(b)) == 0:
        return None
    return float(spearmanr(a, b).statistic)


def halves(pipeline, rows, names):
    halves = [rows[[f"{prefix}_{key}" for key in names]].to_numpy(float)
              for prefix in ("first", "last")]
    complete = np.isfinite(np.hstack(halves)).all(axis=1)
    if not complete.any():
        return None, 0
    a, b = [scores(pipeline, x[complete]) for x in halves]
    return rho(a, b), int(complete.sum())


def validate(dev, model, names):
    folds = []
    for i in range(FOLDS):
        held = dev.split == f"fold{i}"
        pipeline = fit(model, dev.loc[~held, names].to_numpy(float))
        stability, n = halves(pipeline, dev[held], names)
        folds.append({"fold": i, "pairs": n, "rho": stability})
    values = [f["rho"] for f in folds if f["rho"] is not None]
    return {"folds": folds, "mean_rho": float(np.mean(values)) if len(values) >= 2 else None}


def evaluate(pipeline, repeat, alternate, test, names):
    x = test[names].to_numpy(float)
    base = scores(pipeline, x)
    same = scores(repeat, x)
    other = scores(alternate, x)
    stability, pairs = halves(pipeline, test, names)
    masked = test[[f"masked_{key}" for key in names]].to_numpy(float)
    ok = np.isfinite(masked).all(axis=1)
    shifted = x.copy()
    j = names.index("forward_lean.mean")
    shifted[:, j] += 2 * pipeline[0].scale_[j]
    change = scores(pipeline, shifted) - base
    latency = []
    for i in range(50):
        j = i % len(x)
        start = time.perf_counter_ns()
        scores(pipeline, x[j:j+1])
        latency.append((time.perf_counter_ns() - start) / 1e6)
    return {
        "test_half_rho": stability, "test_pairs": pairs, "test_median_score": float(np.median(base)),
        "test_score_iqr": float(np.subtract(*np.percentile(base, [75, 25]))),
        "masked_n": int(ok.sum()), "masked_rho": rho(base[ok], scores(pipeline, masked[ok])) if ok.any() else None,
        "shift_median_delta": float(np.median(change)), "shift_fraction_increased": float(np.mean(change > 0)),
        "repeat_max_absolute_difference": float(np.max(np.abs(same - base))),
        "alternate_seed_rho": rho(base, other), "median_ms": float(np.median(latency)),
    }


def split_data(table):
    if (table.recording_id.duplicated().any() or table.filename_group.isna().any()
            or table.processing_fingerprint.nunique(dropna=False) != 1
            or table.processing_fingerprint.isna().any()):
        raise ValueError("Invalid source identity or preprocessing provenance.")
    expected = partitions(table.to_dict("records"))
    if not table.filename_group.map(expected).eq(table.split).all():
        raise ValueError("Group split differs from the frozen protocol.")
    eligible = table[table.exclusion.isna()].copy()
    dev = eligible[eligible.split != "test"]
    test = eligible[eligible.split == "test"]
    if dev.filename_group.nunique() < FOLDS or test.filename_group.nunique() < 2:
        raise ValueError("Not enough independent filename groups.")
    return dev, test


def main(*, model_path=MODEL_PATH, reports=REPORTS):
    warnings.simplefilter("error", ConvergenceWarning)
    data = pd.read_csv(FEATURES, dtype={"filename_group": str}, float_precision="round_trip")
    dev, test = split_data(data)
    validation = {name: validate(dev, name, NAMES) for name in MODELS}
    candidates = [name for name in MODELS if validation[name]["mean_rho"] is not None]
    if not candidates:
        raise ValueError("Insufficient paired validation data.")
    selected = max(candidates, key=lambda name: validation[name]["mean_rho"])
    print("Selected by development stability", selected, validation, flush=True)
    frozen = {}
    for name in MODELS:
        x = dev[NAMES].to_numpy(float)
        frozen[name] = (fit(name, x), fit(name, x), fit(name, x, SEED + 1))
    means = NAMES[::2]
    ablation = validate(dev, selected, means)
    ablated = fit(selected, dev[means].to_numpy(float))
    pipeline = frozen[selected][0]
    bundle = {
        "pipeline": pipeline, "model_name": selected, "schema": feature_schema("clip", NAMES),
        "model_version": VERSION, "dataset_version": DOI, "gates": GATES,
        "processing_fingerprint": dev.processing_fingerprint.iloc[0],
        "dependencies": {key: dependency_version(key) for key in PACKAGES},
        "reference_count": len(dev),
        "reference_median": float(np.median(scores(pipeline, dev[NAMES].to_numpy(float)))),
        "score_type": "negative_sample_score" if selected == "Isolation Forest" else "standardized_reconstruction_mse",
    }
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_path, compress=3)
    digest = sha256(model_path)
    loaded = load_motion(model_path, digest)
    # Model, scaler and reference summary are frozen. Test rows enter only below.
    test_x = test[NAMES].to_numpy(float)
    np.testing.assert_allclose(scores(pipeline, test_x), scores(loaded["pipeline"], test_x),
                               rtol=0, atol=0)
    comparison = [
        {"model": name, "cv_half_rho": validation[name]["mean_rho"],
         **evaluate(*frozen[name], test, NAMES)} for name in MODELS
    ]
    ablation["test_half_rho"], ablation["test_pairs"] = halves(ablated, test, means)
    test_rows = []
    for (_, row), sample in zip(test.iterrows(), test_x):
        score, details = explain(loaded, sample.reshape(1, -1))
        test_rows.append({"recording_id": row.recording_id, "filename_group": row.filename_group,
                          "score": score, "pose_coverage": row.pose_coverage,
                          "landmark_coverage": row.landmark_coverage, "cycles": int(row.cycles),
                          "supporting_features": details})
    # Recompute the descriptive statistic only. No model is refitted on the holdout.
    sensitivity = {}
    for group in sorted(test.filename_group.unique()):
        subset = test[test.filename_group != group]
        value, n = halves(pipeline, subset, NAMES)
        sensitivity[group] = {"pairs": n, "rho": value}
    summary = {
        "dataset": DOI, "seed": SEED, "selected": selected, "artifact_sha256": digest,
        "feature_sha256": sha256(FEATURES), "dependencies": bundle["dependencies"],
        "score_type": bundle["score_type"], "training_median": bundle["reference_median"],
        "model_parameters": {name: models[0][1].get_params() for name, models in frozen.items()},
        "features": NAMES, "partitions": partitions(data.to_dict("records")),
        "development": len(dev), "development_groups": dev.filename_group.nunique(),
        "test": len(test), "test_groups": test.filename_group.nunique(),
        "test_attempted": int((data.split == "test").sum()),
        "test_coverage": len(test) / int((data.split == "test").sum()),
        "validation": validation, "models": comparison, "means_only": ablation,
        "test_recordings": test_rows, "test_half_rho_omitting_group": sensitivity,
        "quality": {
            "test_score_vs_landmark_coverage_rho": rho(scores(pipeline, test_x), test.landmark_coverage.to_numpy()),
            "test_score_vs_pose_coverage_rho": rho(scores(pipeline, test_x), test.pose_coverage.to_numpy()),
            "test_with_cycles": int((test.cycles > 0).sum()),
        },
    }
    reports.mkdir(exist_ok=True)
    write_json(reports / "evaluation_results.json", summary)
    table = pd.DataFrame(comparison)
    table.to_csv(reports / "model_comparison.csv", index=False, lineterminator="\n")
    print(table.to_string(index=False))
    print("Reference artifact SHA-256", digest)


if __name__ == "__main__":
    main()
