"""Render publication figures exclusively from recorded aggregate results."""

import json

import matplotlib
import numpy as np
import pandas as pd

from .figures import _save
from .motion import NAMES
from .posture_trial import REPORTS

matplotlib.use("Agg")
BLUE, TEAL, AMBER = "#254e73", "#137e79", "#bd5821"
OUT = REPORTS / "figures"
LABELS = ["Knee mean", "Knee SD", "Trunk–thigh mean", "Trunk–thigh SD", "Lean mean", "Lean SD"]


def csv(name):
    return pd.read_csv(REPORTS / f"{name}.csv")


def bars(ax, labels, values, title, unit, color=TEAL, fmt="%.0f"):
    marks = ax.barh(labels, values, color=color, height=.6)
    if fmt == "%.3f":
        ax.bar_label(marks, fmt=fmt, label_type="center", color="white", fontsize=9)
    else:
        ax.bar_label(marks, fmt=fmt, padding=3, fontsize=8)
    ax.invert_yaxis()
    ax.set(title=title, xlabel=unit)
    ax.margins(x=.22)


def main():
    import matplotlib.pyplot as plt

    OUT.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 11, "axes.titleweight": "bold",
                         "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
                         "axes.grid": True, "grid.color": "#e8edef", "pdf.fonttype": 42})
    data = csv("full_dataset_coverage")
    features = csv("feature_availability").set_index("feature")
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.2), layout="constrained")
    bars(axes[0, 0], ["Processed", "Core eligible", "Gait cycles", "Phase curves"],
         [len(data), data.eligible.sum(), (data.cycles > 0).sum(), (data.phase == "available").sum()],
         "A   Dataset utilization", "Recordings")
    cohorts = data.groupby("split")
    counts = cohorts.size()
    x = np.arange(len(counts))
    ax = axes[0, 1]
    ax.bar(x-.17, counts, width=.34, label="Clips", color=BLUE)
    ax.bar(x+.17, cohorts.filename_group.nunique().where(counts.index != "supplemental"),
           width=.34, label="Known tokens", color=AMBER)
    ax.set(xticks=x, xticklabels=[v.replace("supplemental", "Unlinked") for v in counts.index],
           ylabel="Count", title="B   Original split before quality checks")
    ax.legend(frameon=False)
    ax = axes[1, 0]
    ax.scatter(100*data.pose_coverage, 100*data.landmark_coverage, color=TEAL, s=23, alpha=.5)
    ax.set(xlabel="Torso coverage (%)", ylabel="Valid landmarks (%)",
           title="C   Tracking support per clip", xlim=(-5,105), ylim=(-5,105))
    items = ["right_knee_angle.mean", "right_elbow_angle.mean", "pelvis_vertical.std",
             "left_knee_angle.mean", "gait.cadence_spm", "elbow_cycle_sd", "knee_phase.waveform_rmse"]
    bars(axes[1, 1], ["Right knee", "Right elbow", "Hip height SD", "Left knee", "Cadence",
                      "Cycle elbow SD", "Phase RMS"], features.loc[items].supported,
         "D   Development measurements", "Supported clips out of 35", BLUE)
    _save(fig, OUT, "phase3_dataset")

    models = csv("phase3_model_comparison")
    fig, (ax, ab) = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
    for configuration, offset, color in [("core", -.13, BLUE), ("expanded", .13, TEAL)]:
        m = models[models.configuration == configuration]
        y = np.arange(len(m)) + offset
        ax.hlines(y, m.omit_min, m.omit_max, color=color, lw=2)
        ax.scatter(m.mean_rho, y, color=color, s=38, label=configuration.capitalize())
    ax.set(yticks=range(4), yticklabels=["PCA", "Isolation Forest", "Autoencoder", "RMS distance"],
           ylim=(3.6,-.6), xlim=(.3,1), xlabel="Mean fold Spearman ρ", title="A   Half-score stability")
    ax.legend(loc="lower left", frameon=False)
    a = csv("feature_ablation")
    bars(ab, a.configuration.str.replace("_", " "), a.mean_rho,
         "B   Forest input ablations", "Mean fold Spearman ρ", TEAL, "%.3f")
    ab.axvline(models.query("configuration=='core' and model=='Isolation Forest'").mean_rho.iloc[0],
               ls="--", color=AMBER)
    ab.set_xlim(0,1)
    _save(fig, OUT, "phase3_models")

    evaluation = json.loads((REPORTS / "phase3_evaluation.json").read_bytes())
    supplement = json.loads((REPORTS / "supplemental_cohort_results.json").read_bytes())
    fig, (ax, sh) = plt.subplots(1, 2, figsize=(10, 3.4), layout="constrained")
    for i, (points, color) in enumerate([(evaluation["development_scores"], BLUE),
        ([item["score"] for item in supplement["records"] if item["score"] is not None], TEAL)]):
        ax.scatter(points, i+np.random.default_rng(7).uniform(-.16,.16,len(points)), s=19, alpha=.7, color=color)
        ax.scatter(np.median(points), i, color=AMBER, marker="D", s=42)
    ax.set(yticks=[0,1], yticklabels=["Development", "Unlinked"], ylim=(-.5,1.5),
           xlabel="Raw deviation score", title="A   Forest scores and medians")
    bars(sh, LABELS, [evaluation["development_mean_absolute_shap"][k] for k in NAMES],
         "B   Development attribution", "Mean absolute SHAP (score units)", BLUE, "%.4f")
    _save(fig, OUT, "phase3_explanations")

    trials = csv("robustness_results")
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    subset = trials[trials.variant == "mirror"]
    ax = axes[0]
    for i, (_, item) in enumerate(subset.iterrows()):
        ax.plot([0,1], [item.right_same_distance,item.right_swapped_distance],
                marker="o", label=item.split, color=[BLUE, TEAL, AMBER, "#704c87"][i])
    ax.set(xticks=[0,1], xticklabels=["Same side", "Swapped"], ylabel="Median normalized distance",
           title="A   Mirrored right leg")
    ax.legend(frameon=False)
    ax = axes[1]
    for i, variant in enumerate(["second", "half_resolution", "darker"]):
        vals = trials.loc[trials.variant == variant, "delta_from_first"]
        ax.scatter(vals, [i]*len(vals), color=TEAL, s=38)
    ax.axvline(0, color=BLUE, linewidth=1)
    ax.set(yticks=[0,1,2], yticklabels=["Second half","Half size","Darker"],
           ylim=(2.5,-.5), xlabel="Change from first-half score", title="B   Paired video probes")
    external = csv("external_video_results")
    bars(axes[2], ["River", "Runners", "Side", "Crop", "Mirror crop", "Occlusion", "Rear",
                   "Sprint", "Walk"], external.seconds, "C   External pipeline time", "Seconds", BLUE, "%.1f")
    _save(fig, OUT, "phase3_robustness")


if __name__ == "__main__":
    main()
