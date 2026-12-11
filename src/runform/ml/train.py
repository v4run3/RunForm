"""Runner-grouped binary research experiments with untouched final runners."""

from __future__ import annotations

import json
import math
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from .batch import write_json
from .features import SCHEMA_VERSION, TARGETS, feature_schema, feature_units
from .inference import class_one_scores, dependency_version, sha256


def validate_protocol(config):
    target = config["target"]
    level, views, required = TARGETS[target]
    if not all(config.get(key) for key in ("operational_definition", "protocol_version", "label_provenance",
                                           "reuse_permission", "participant_linkage_reference")):
        raise ValueError("Document the independent label protocol, permissions and runner linkage first.")
    names = config["features"]
    if (len(set(names)) != len(names) or not set(names).issubset(feature_units(level))
            or not set(required).issubset(config["required_features"])
            or not set(config["required_features"]).issubset(names)):
        raise ValueError("Features and required measurements must match the target schema.")
    if not config["views"] or not set(config["views"]).issubset(views):
        raise ValueError("Target camera views are missing or incompatible.")
    limits = config["minimum_metric_coverage"]
    if not limits or any(not math.isfinite(v) or not 0 < v <= 1 for v in limits.values()):
        raise ValueError("Document valid development-derived measurement coverage gates.")
    coverage_goal = config.get("min_dev_prediction_coverage")
    if not config.get("quality_gate_reference") or not isinstance(coverage_goal, (float, int)) or not 0 < coverage_goal <= 1:
        raise ValueError("Record the gate rationale and a development prediction coverage objective.")
    return level


def runner_partitions(data, holdout, folds, seed):
    from sklearn.model_selection import StratifiedGroupKFold

    if not holdout or not set(holdout).issubset(set(data.runner_id)):
        raise ValueError("Supply a preregistered list of eligible final holdout runner IDs.")
    duplicate_sources = data.groupby("video_sha256").runner_id.nunique()
    if (duplicate_sources > 1).any():
        raise ValueError("The same video is assigned to multiple runners. Resolve participant linkage.")
    test = data.runner_id.isin(holdout).to_numpy()
    train, test = np.flatnonzero(~test), np.flatnonzero(test)
    if data.iloc[test].runner_id.nunique() < 2 or set(data.iloc[test].label) != {0, 1}:
        raise ValueError("The holdout must have at least two independent runners and both classes.")
    if not 2 <= folds <= data.iloc[train].runner_id.nunique():
        raise ValueError("Too few development runners for the requested folds.")
    groups = data.iloc[train].runner_id.to_numpy()
    y = data.iloc[train].label.to_numpy()
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    split = list(splitter.split(np.zeros(len(train)), y, groups))
    if any(set(y[a]) != {0, 1} or set(y[b]) != {0, 1} for a, b in split):
        raise ValueError("Each grouped development fold needs both classes. Collect more labels or revise the split protocol.")
    return train, test, split


def _candidates(seed):
    from sklearn.dummy import DummyClassifier
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.tree import DecisionTreeClassifier
    from xgboost import XGBClassifier

    return {
        "dummy": (DummyClassifier(strategy="prior"), {}),
        "logistic": (LogisticRegression(max_iter=2000, random_state=seed),
                     {"C": [.01, .1, 1, 10], "class_weight": [None, "balanced"]}),
        "tree": (DecisionTreeClassifier(random_state=seed),
                 {"max_depth": [2, 3, 5], "min_samples_leaf": [2, 5, 10], "class_weight": [None, "balanced"]}),
        "forest": (RandomForestClassifier(random_state=seed, n_jobs=1),
                   {"n_estimators": [80, 160], "max_depth": [3, 6, None], "min_samples_split": [2, 8],
                    "min_samples_leaf": [2, 5], "max_features": ["sqrt", .75], "class_weight": [None, "balanced"]}),
        "svm": (SVC(),
                {"kernel": ["linear", "rbf"], "C": [.1, 1, 10], "gamma": ["scale", .1], "class_weight": [None, "balanced"]}),
        "xgboost": (XGBClassifier(random_state=seed, n_jobs=1, tree_method="hist", eval_metric="logloss"),
                    {"n_estimators": [60, 120], "max_depth": [2, 4], "learning_rate": [.03, .1],
                     "subsample": [.75, 1.], "colsample_bytree": [.75, 1.], "reg_lambda": [1., 3.],
                     "scale_pos_weight": [.5, 1., 2.]}),
    }


def metrics(y, prediction, score, groups):
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        balanced_accuracy_score,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    matrix = confusion_matrix(y, prediction, labels=[0, 1])
    tn, fp = matrix[0]
    binary_support = np.unique(y).size == 2
    return {
        "samples": len(y), "runners": int(np.unique(groups).size),
        "class_support": {str(c): int(np.sum(y == c)) for c in (0, 1)},
        "class_runner_support": {str(c): int(np.unique(groups[y == c]).size) for c in (0, 1)},
        "confusion_matrix": matrix.tolist(),
        "accuracy": float(accuracy_score(y, prediction)) if len(y) else None,
        "balanced_accuracy": float(balanced_accuracy_score(y, prediction)) if binary_support else None,
        "precision": float(precision_score(y, prediction, zero_division=0)) if len(y) else None,
        "recall": float(recall_score(y, prediction, zero_division=0)) if np.any(y == 1) else None,
        "specificity": float(tn / (tn + fp)) if tn + fp else None,
        "macro_f1": float(f1_score(y, prediction, labels=[0, 1], average="macro", zero_division=0)) if len(y) else None,
        "weighted_f1": float(f1_score(y, prediction, average="weighted", zero_division=0)) if len(y) else None,
        "roc_auc": float(roc_auc_score(y, score)) if binary_support else None,
        "average_precision": float(average_precision_score(y, score)) if binary_support else None,
    }


def _tune_threshold(y, predicted, confidence, minimum_coverage):
    from sklearn.metrics import f1_score

    feasible = []
    for threshold in np.r_[0., np.unique(confidence)]:
        mask = confidence >= threshold
        if mask.mean() >= minimum_coverage and set(y[mask]) == {0, 1}:
            score = f1_score(y[mask], predicted[mask], average="macro", zero_division=0)
            feasible.append((score, float(mask.mean()), -float(threshold)))
    return -max(feasible)[2]


def _runner_intervals(y, prediction, accepted, groups, seed):
    """Resample independent runner clusters rather than treating strides as IID."""
    from sklearn.metrics import f1_score

    runners = np.unique(groups)
    if len(runners) < 5:
        return None
    rng = np.random.default_rng(seed)
    blocks = {runner: np.flatnonzero(groups == runner) for runner in runners}
    measures, coverage = [], []
    for _ in range(500):
        sample = np.concatenate([blocks[runner] for runner in rng.choice(runners, len(runners), replace=True)])
        coverage.append(float(accepted[sample].mean()))
        retained = sample[accepted[sample]]
        if set(y[retained]) == {0, 1}:
            measures.append(f1_score(y[retained], prediction[retained], average="macro", zero_division=0))
    return {
        "prediction_coverage_ci95": np.percentile(coverage, [2.5, 97.5]).tolist(),
        "accepted_macro_f1_ci95": np.percentile(measures, [2.5, 97.5]).tolist() if len(measures) >= 100 else None,
        "draws_with_both_classes_after_abstention": len(measures),
    }


def fit_target(prepared, output):
    import joblib
    import pandas as pd
    from sklearn.base import clone
    from sklearn.impute import SimpleImputer
    from sklearn.inspection import permutation_importance
    from sklearn.model_selection import RandomizedSearchCV
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    prepared = Path(prepared)
    source = json.loads((prepared / "preparation_metadata.json").read_text(encoding="utf8"))
    config = source["configuration"]
    data = pd.read_parquet(prepared / "prepared.parquet")
    if data.empty:
        raise ValueError("No eligible independently labelled samples. Training is blocked.")
    level = validate_protocol(config)
    if set(data.target) != {config["target"]} or set(data.label) != {0, 1}:
        raise ValueError("Training requires both independently labelled classes for exactly one target.")
    if set(data.feature_version) != {SCHEMA_VERSION} or data.processing_fingerprint.nunique() != 1:
        raise ValueError("Comparable feature schema and one pose-processing configuration are required.")
    if data.runner_id.isna().any() or (data.runner_id == "").any():
        raise ValueError("Training requires runner identities.")
    if data.duplicated(["video_sha256", "interval"]).any():
        raise ValueError("The same source interval appears more than once in the prepared data.")
    names = config["features"]
    matrix = data[names].to_numpy(dtype=float)
    if np.isinf(matrix).any():
        raise ValueError("Feature values must be finite or missing.")
    seed, folds = int(config.get("seed", 42)), int(config.get("folds", 3))
    development, test, splits = runner_partitions(data, config["holdout_runner_ids"], folds, seed)
    x_dev, x_test = matrix[development], matrix[test]
    y_dev, y_test = data.label.to_numpy()[development], data.label.to_numpy()[test]
    if any(np.isnan(x_dev[a]).all(axis=0).any() for a, _ in splits):
        raise ValueError("Each selected feature needs observed values in each development training fold.")

    fitted, comparison = {}, []
    for name, (estimator, space) in _candidates(seed).items():
        pipe = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler()),
                         ("classifier", estimator)])
        budget = max(1, min(16, int(config.get("search_iterations", 8))))
        search = RandomizedSearchCV(
            pipe, {f"classifier__{key}": values for key, values in space.items()},
            n_iter=min(budget, math.prod(map(len, space.values()))), scoring="f1_macro", cv=splits,
            random_state=seed, n_jobs=1, error_score="raise",
        )
        search.fit(x_dev, y_dev)
        fitted[name] = search.best_estimator_
        comparison.append({"model": name, "development_macro_f1": float(search.best_score_),
                           "development_fold_scores": [float(search.cv_results_[f"split{i}_test_score"][search.best_index_])
                                                       for i in range(folds)],
                           "parameters": search.best_params_})
    winner = max(comparison, key=lambda row: row["development_macro_f1"])["model"]
    pipeline = fitted[winner]
    oof_prediction, oof_score = np.zeros(len(development), dtype=int), np.zeros(len(development))
    for a, b in splits:
        trial = clone(pipeline).fit(x_dev[a], y_dev[a])
        oof_prediction[b] = trial.predict(x_dev[b])
        oof_score[b] = class_one_scores(trial, x_dev[b])
    threshold = _tune_threshold(y_dev, oof_prediction, np.where(oof_prediction == 1, oof_score, 1 - oof_score),
                                config["min_dev_prediction_coverage"])
    test_predictions = pipeline.predict(x_test)
    test_score = class_one_scores(pipeline, x_test)
    ranges = {name: [float(np.nanmin(x_dev[:, i])), float(np.nanmax(x_dev[:, i]))]
              for i, name in enumerate(names)}
    inside = np.ones(len(test), dtype=bool)
    for i, (lo, hi) in enumerate(ranges.values()):
        inside &= np.isnan(x_test[:, i]) | ((x_test[:, i] >= lo) & (x_test[:, i] <= hi))
    kept = inside & (np.where(test_predictions == 1, test_score, 1 - test_score) >= threshold)
    groups = data.iloc[test].runner_id.to_numpy()
    evaluation = {
        "selected_model": winner, "selection_metric": "grouped development macro F1",
        "development_comparison": comparison,
        "test_before_abstention": metrics(y_test, test_predictions, test_score, groups),
        "test_accepted": metrics(y_test[kept], test_predictions[kept], test_score[kept], groups[kept]),
        "eligible_test_prediction_coverage": float(kept.mean()), "eligible_test_abstention_rate": float((~kept).mean()),
        "minimum_development_score": threshold, "score_type": "uncalibrated",
        "runner_bootstrap": _runner_intervals(y_test, test_predictions, kept, groups, seed),
    }
    output = Path(output) / config["target"]
    if output.exists() and any(output.iterdir()):
        raise ValueError("Choose a fresh experiment folder to preserve the original holdout results.")
    output.mkdir(parents=True, exist_ok=True)
    importance = permutation_importance(pipeline, x_test, y_test, scoring="f1_macro", n_repeats=8, random_state=seed)
    pd.DataFrame({"feature": names, "mean": importance.importances_mean, "std": importance.importances_std}).to_csv(
        output / "permutation_importance.csv", index=False)
    if winner == "logistic":
        pd.DataFrame({"feature": names, "scaled_coefficient": pipeline[-1].coef_[0]}).to_csv(output / "coefficients.csv", index=False)
    if winner == "forest":
        pd.DataFrame({"feature": names, "impurity_importance": pipeline[-1].feature_importances_}).to_csv(
            output / "forest_impurity_importance.csv", index=False)
    if winner == "tree":
        import matplotlib.pyplot as plt
        from sklearn.tree import plot_tree

        figure, axis = plt.subplots(figsize=(12, 6), layout="constrained")
        plot_tree(pipeline[-1], feature_names=names, class_names=["absent", "present"], filled=True, ax=axis)
        axis.set_title("Tree splits in standardized feature units")
        for extension in ("png", "pdf"):
            figure.savefig(output / f"decision_tree.{extension}", dpi=300)
        plt.close(figure)
    rows = data.iloc[test][["dataset_id", "runner_id", "video_id", "cycle_id"]].copy()
    rows = rows.assign(reference=y_test, predicted=test_predictions, score=test_score, accepted=kept)
    rows.to_csv(output / "heldout_predictions.csv", index=False)
    pd.DataFrame(comparison).to_csv(output / "model_comparison.csv", index=False)
    write_json(output / "evaluation_metrics.json", evaluation)
    write_json(output / "training_config.json", config)
    write_json(output / "feature_schema.json", feature_schema(level, names))
    write_json(output / "label_schema.json", {"target": config["target"], "classes": {"0": "absent", "1": "present"},
                                             "protocol": config["operational_definition"]})
    write_json(output / "dataset_manifest.json", {
        "preparation": source, "datasets": data[["dataset_id", "dataset_version"]].drop_duplicates().to_dict("records"),
        "train_runners": sorted(data.iloc[development].runner_id.unique().tolist()),
        "test_runners": sorted(set(groups)),
        "prepared_sha256": sha256(prepared / "prepared.parquet"),
    })
    joblib.dump(pipeline, output / "pipeline.joblib")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False).stdout.strip()
    packages = ("numpy", "scipy", "scikit-learn", "joblib") + (("xgboost",) if winner == "xgboost" else ())
    metadata = {
        "target": config["target"], "schema_version": SCHEMA_VERSION, "level": level, "feature_order": names,
        "feature_schema": feature_schema(level, names), "required_features": config["required_features"],
        "minimum_metric_coverage": config["minimum_metric_coverage"], "views": config["views"],
        "processing_fingerprint": data.processing_fingerprint.iloc[0], "feature_ranges": ranges,
        "artifact_sha256": sha256(output / "pipeline.joblib"), "dependencies": {p: dependency_version(p) for p in packages},
        "minimum_score": threshold, "model_type": winner, "model_version": sha256(output / "pipeline.joblib")[:12],
        "trained_at_utc": datetime.now(timezone.utc).isoformat(), "repository_commit": commit,
        "research_only": True,
    }
    write_json(output / "model_metadata.json", metadata)
    (output / "model_card.md").write_text(
        f"# {config['target']}\n\nResearch experiment for {config['protocol_version']}. Selected {winner} "
        "using runner-grouped development macro F1. See evaluation_metrics.json for untouched holdout performance. "
        "Scores are uncalibrated. Separate review and deployment approval are required. Feature importance is associative.\n",
        encoding="utf8")
    with ZipFile(output.with_suffix(".zip"), "w", compression=ZIP_DEFLATED) as archive:
        for file in sorted(output.iterdir()):
            archive.write(file, file.name)
    return evaluation
