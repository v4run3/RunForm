"""Replot the recorded experiment without refitting or reopening any videos."""

import json

import matplotlib
import numpy as np

from .figures import _save
from .posture_trial import REPORTS

matplotlib.use("Agg")


def plot():
    import matplotlib.pyplot as plt

    report = json.loads((REPORTS / "evaluation_results.json").read_bytes())
    output = REPORTS / "figures"
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42})
    models = report["models"]
    fig, ax = plt.subplots(figsize=(7.2, 3.2), layout="constrained")
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#e4e8ea")
    ax.axvline(0, color="#72858e", lw=0.8)
    for i, model in enumerate(models):
        folds = report["validation"][model["model"]]["folds"]
        for j, fold in enumerate(folds):
            if fold["rho"] is not None:
                ax.scatter(fold["rho"], i - 0.12, color="#9cadbb", s=26,
                           label="Development fold" if i == j == 0 else None)
        ax.scatter(model["cv_half_rho"], i - 0.12, marker="D", color="#124f73", s=49,
                   label="Fold mean" if i == 0 else None)
        ax.scatter(model["test_half_rho"], i + 0.12, marker="s", color="#b75019", s=45,
                   label="Held-out recordings" if i == 0 else None)
    ax.set(xlim=(-1.05, 1.05), ylim=(len(models) - 0.55, -0.52),
           yticks=range(len(models)), yticklabels=[m["model"] for m in models],
           xlabel="Spearman correlation between first- and second-half scores")
    ax.legend(loc="lower center", ncol=3, bbox_to_anchor=(0.5, 1), frameon=False)
    _save(fig, output, "motion_stability")

    samples = sorted(report["test_recordings"], key=lambda item: item["score"])
    fig, (ax, heat) = plt.subplots(1, 2, figsize=(8, 4.3), width_ratios=(1.05, 1),
                                   layout="constrained")
    groups = sorted({s["filename_group"] for s in samples})
    y = np.arange(len(samples))
    ax.barh(y, [s["score"] for s in samples], color="#206977", height=0.64)
    ax.axvline(report["training_median"], color="#a94914", lw=1.6, ls="--",
               label="Training median")
    ax.set(yticks=y, yticklabels=[f"G{1+groups.index(s['filename_group'])}  ·  {i+1:02}"
                                  for i, s in enumerate(samples)],
           xlabel="Deviation score", ylabel="Group and recording rank", ylim=(-0.6, len(y)-0.4))
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), frameon=False)
    z = [{d["name"]: d["standard_deviations"] for d in s["supporting_features"]} for s in samples]
    cells = np.array([[row[key] for key in report["features"]] for row in z])
    limit = max(1, np.ceil(abs(cells).max()))
    image = heat.imshow(cells, origin="lower", cmap="RdBu_r", aspect="auto",
                        vmin=-limit, vmax=limit)
    heat.set(xticks=range(6), xticklabels=["Knee μ", "Knee σ", "Hip μ", "Hip σ", "Lean μ", "Lean σ"],
             yticks=[], ylim=ax.get_ylim(), title="Measured features")
    heat.tick_params(axis="x", labelrotation=45)
    fig.colorbar(image, ax=heat, label="Training standard deviations")
    fig.suptitle(f"{report['selected']} on held-out treadmill recordings", fontweight="bold")
    _save(fig, output, "motion_reference")


if __name__ == "__main__":
    plot()
