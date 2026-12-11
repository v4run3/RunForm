"""Reproducible thesis figures rendered from the actual run outputs."""

from __future__ import annotations

import json
from pathlib import Path

from .batch import read_rows, write_json


def _save(figure, output, name):
    import matplotlib.pyplot as plt

    for extension in ("png", "pdf"):
        figure.savefig(output / f"{name}.{extension}", dpi=300, bbox_inches="tight")
    plt.close(figure)


def _histogram(data, output, field, xlabel):
    import matplotlib.pyplot as plt

    values = data[field].dropna()
    if values.empty:
        return
    figure, ax = plt.subplots(figsize=(6.2, 3.7), layout="constrained")
    ax.hist(values, bins=min(20, max(4, len(values))), color="#236b8e", edgecolor="white")
    ax.set(xlabel=xlabel, ylabel="Observations")
    _save(figure, output, field)


def describe_cache(index_path, output, *, prepared=None, annotations=None):
    import matplotlib.pyplot as plt
    import pandas as pd

    output = Path(output)
    output.mkdir(exist_ok=True, parents=True)
    index = json.loads(Path(index_path).read_text(encoding="utf8"))
    items, coverage, curves = [], [], []
    for entry in index:
        if entry["status"] != "complete":
            continue
        report = json.loads((Path(entry["folder"]) / "report.json").read_text(encoding="utf8"))
        features = report["ml_features"]
        base = {key: entry.get(key) for key in ("dataset_id", "video_id", "runner_id", "activity")}
        items.append({**base, **features["values"], "camera_view": features["camera_view"],
                      "gait_cycles": features["quality"]["valid_cycles"],
                      "pose_coverage": features["quality"]["valid_pose_coverage"],
                      "processing_seconds": report["processing_time"]["total_seconds"]})
        coverage.extend({**base, "metric": metric, "coverage": value}
                        for metric, value in features["quality"]["metric_coverage"].items())
        waveform = report["gait_cycles"]["normalized_knee_flexion"]
        for side in ("left", "right"):
            if waveform[side] is not None:
                curves.extend({**base, "side": side, "phase_percent": phase, "knee_flexion_deg": value}
                              for phase, value in zip(waveform["phase_percent"], waveform[side]))
    table = pd.DataFrame(items)
    if table.empty:
        raise ValueError("No successful cache entries to describe.")
    table.to_csv(output / "clips.csv", index=False)
    pd.DataFrame(coverage).to_csv(output / "coverage.csv", index=False)
    counts = table.groupby("dataset_id").agg(
        videos=("video_id", "size"), known_runners=("runner_id", "nunique"),
        unknown_identity=("runner_id", lambda s: s.isna().sum()), accepted_cycles=("gait_cycles", "sum"))
    counts.to_csv(output / "dataset_distribution.csv")
    counts[["videos", "known_runners"]].plot.bar(rot=0, ylabel="Count", figsize=(7, 4), color=["#236b8e", "#dd8768"])
    _save(plt.gcf(), output, "dataset_participants")
    table.groupby(["dataset_id", "camera_view"]).size().unstack(fill_value=0).plot.bar(
        rot=0, stacked=True, ylabel="Video count", figsize=(7, 4))
    _save(plt.gcf(), output, "camera_views")
    for key, label in (("pose_coverage", "Valid pose fraction"), ("processing_seconds", "Processing time (s)"),
                       ("forward_lean.median", "Median forward trunk lean (degrees)")):
        _histogram(table, output, key, label)
    numeric = table.select_dtypes(include="number")
    numeric.describe().T.to_csv(output / "feature_distribution.csv")
    quartiles = numeric.quantile([.25, .75])
    iqr = quartiles.loc[.75] - quartiles.loc[.25]
    outliers = numeric.lt(quartiles.loc[.25] - 1.5 * iqr) | numeric.gt(quartiles.loc[.75] + 1.5 * iqr)
    outliers.sum().rename("iqr_flagged_rows").to_csv(output / "feature_outliers.csv")
    numeric.corr(min_periods=3).to_csv(output / "feature_correlation.csv")
    varied = numeric.loc[:, (numeric.notna().sum() >= 3) & (numeric.nunique() > 1)].iloc[:, :18]
    if varied.shape[1] >= 2:
        matrix = varied.corr(min_periods=3)
        fig, ax = plt.subplots(figsize=(8, 7), layout="constrained")
        chart = ax.imshow(matrix, vmin=-1, vmax=1, cmap="coolwarm")
        ax.set_xticks(range(len(matrix)), matrix.columns, rotation=90, fontsize=7)
        ax.set_yticks(range(len(matrix)), matrix.columns, fontsize=7)
        fig.colorbar(chart, ax=ax, label="Pearson correlation")
        _save(fig, output, "feature_correlation")
    if curves:
        waveform_frame = pd.DataFrame(curves)
        waveform_frame.to_csv(output / "knee_flexion_curves.csv", index=False)
        figure, ax = plt.subplots(figsize=(7, 4), layout="constrained")
        for (dataset, video, side), group in waveform_frame.groupby(["dataset_id", "video_id", "side"]):
            ax.plot(group.phase_percent, group.knee_flexion_deg, label=f"{dataset} {video} {side}")
        ax.set(xlabel="Stride phase (%)", ylabel="Knee flexion (degrees)")
        ax.legend(fontsize=7)
        _save(figure, output, "knee_flexion_curves")
    if prepared:
        labels = pd.read_parquet(Path(prepared) / "prepared.parquet")
        if not labels.empty:
            counts = labels.groupby(["target", "label"]).agg(samples=("video_id", "size"), runners=("runner_id", "nunique"))
            counts.to_csv(output / "class_distribution.csv")
            counts.plot.bar(rot=25, ylabel="Count", figsize=(7, 4), color=["#236b8e", "#dd8768"])
            _save(plt.gcf(), output, "class_distribution")
    if annotations:
        labels = pd.DataFrame(read_rows(annotations))
        if not labels.empty:
            labels.groupby(["target", "label", "review_status"]).size().rename("rows").to_csv(
                output / "annotation_distribution.csv")
            write_json(output / "annotator_agreement.json", agreement(labels))
    return {"videos": len(table), "known_runners": int(table.runner_id.nunique()),
            "unknown_identity": int(table.runner_id.isna().sum()), "accepted_cycles": int(table.gait_cycles.sum())}


def agreement(labels):
    from sklearn.metrics import cohen_kappa_score

    output = {}
    eligible = labels[labels.label.isin(["negative", "positive"])]
    for target, rows in eligible.groupby("target"):
        ids = rows.annotator_id.unique()
        if len(ids) != 2:
            continue
        fields = ["dataset_id", "runner_id", "video_id", "annotation_level", "cycle_id", "protocol_version",
                  "start_time_sec", "end_time_sec"]
        wide = rows.pivot(index=fields, columns="annotator_id", values="label").dropna()
        a, b = (wide[col] for col in ids)
        output[target] = {"paired_annotations": len(wide), "agreement": float((a == b).mean()) if len(wide) else None,
                          "cohen_kappa": float(cohen_kappa_score(a, b)) if len(set(a) | set(b)) >= 2 else None}
    return output


def model_figures(folder):
    import pandas as pd
    from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay

    folder = Path(folder)
    predictions = pd.read_csv(folder / "heldout_predictions.csv")
    compare = pd.read_csv(folder / "model_comparison.csv")
    ax = compare.plot.bar(x="model", y="development_macro_f1", rot=20, legend=False, figsize=(7, 4))
    ax.set(ylabel="Grouped development macro F1", ylim=(0, 1))
    _save(ax.figure, folder, "model_comparison")
    for condition, subset in (("all", predictions), ("accepted", predictions[predictions.accepted])):
        if subset.empty:
            continue
        display = ConfusionMatrixDisplay.from_predictions(subset.reference, subset.predicted, labels=[0, 1])
        _save(display.figure_, folder, f"confusion_{condition}")
        if subset.reference.nunique() == 2:
            for name, cls in (("roc", RocCurveDisplay), ("precision_recall", PrecisionRecallDisplay)):
                display = cls.from_predictions(subset.reference, subset.score)
                _save(display.figure_, folder, f"{name}_{condition}")
    importance = pd.read_csv(folder / "permutation_importance.csv").nlargest(12, "mean").sort_values("mean")
    ax = importance.plot.barh(x="feature", y="mean", xerr="std", legend=False, figsize=(8, 4.5))
    ax.set(xlabel="Change in held-out macro F1 after permutation")
    _save(ax.figure, folder, "permutation_importance")


def validation_figures(result, folder):
    import matplotlib.pyplot as plt
    import pandas as pd

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    pairs = pd.DataFrame(result["reference_pairs"])
    if not pairs.empty:
        pairs.to_csv(folder / "agreement_pairs.csv", index=False)
        for name, points in pairs.groupby("metric"):
            fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
            ax.scatter((points.measured + points.reference) / 2, points.error, color="#236b8e")
            stats = result["metrics"][name]
            ax.axhline(stats["mean_bias"], color="#dd8768")
            for limit in stats["loa95"] or ():
                ax.axhline(limit, color="gray", linestyle="--")
            ax.set(xlabel="Mean of reference and RunForm", ylabel="RunForm minus reference")
            _save(fig, folder, f"agreement_{name}")
    if result.get("events"):
        events = pd.DataFrame(result["events"]).T
        events.to_csv(folder / "event_validation.csv")
        ax = events[["precision", "recall", "f1"]].plot.bar(rot=25, ylim=(0, 1), figsize=(7, 4))
        _save(ax.figure, folder, "gait_event_validation")


def ablation_summary(indexes, output):
    """Match experiment cases on the same declared runner/video partition."""
    import pandas as pd

    output = Path(output)
    output.mkdir(exist_ok=True, parents=True)
    tables = []
    for name, file in indexes.items():
        data = pd.read_csv(file)
        identity = ["dataset_id", "runner_id", "video_id"]
        if data.duplicated(identity).any():
            raise ValueError("Each ablation case needs one row per video.")
        tables.append(data.set_index(identity)[["pose_coverage", "processing_seconds", "gait_cycles"]].add_prefix(f"{name}."))
    if not tables or any(not table.index.equals(tables[0].index) for table in tables[1:]):
        raise ValueError("Ablation experiments must use exactly the same sorted participant/video rows.")
    compared = pd.concat(tables, axis=1)
    compared.to_csv(output / "paired_ablation.csv")
    compared.describe().T.to_csv(output / "paired_ablation_summary.csv")
    plotted = compared.filter(like=".pose_coverage").copy()
    plotted.index = [row[2] for row in compared.index]
    plotted.columns = [column.removesuffix(".pose_coverage") for column in plotted]
    axis = (100 * plotted).plot.bar(rot=20, ylim=(0, 100), figsize=(8, 4.5))
    axis.set(ylabel="Valid pose coverage (%)", xlabel="Video")
    _save(axis.figure, output, "paired_pose_coverage")
