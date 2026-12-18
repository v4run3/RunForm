"""Fixed, development-only comparison on the historical provisional group folds."""

from __future__ import annotations

import json
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.preprocessing import StandardScaler

from runform.pose.biomechanics import statistics

from .batch import write_json
from .motion import NAMES, load_motion, scores
from .phase3_baseline import ARTIFACT, PIN, ROOT
from .posture_data import FEATURES
from .posture_explain import exact_shap
from .posture_extract import cache_folder
from .posture_trial import MODELS, REPORTS, SEED, fit, rho, split_data

EXTRA = ["right_elbow_angle.mean", "pelvis_vertical.std"]
DISTANCE = "Standardized RMS distance"
FOREST = "Isolation Forest"


def dev_table():
    table = pd.read_csv(ROOT / FEATURES.name, dtype={"filename_group": str}, float_precision="round_trip")
    dev, _ = split_data(table)
    dev = dev.reset_index(drop=True)
    for i, row in dev.iterrows():
        frames = pd.read_parquet(cache_folder(row.recording_id) / "frames.parquet")
        for name in EXTRA:
            channel, stat = name.split(".")
            if row[f"coverage_{channel}"] < 0.8:
                dev.loc[i, name] = np.nan
            for label, block in zip(("first", "last"), np.array_split(frames[channel].to_numpy(), 2)):
                if np.isfinite(block).mean() >= 0.8:
                    dev.loc[i, f"{label}_{name}"] = statistics(block)[stat]
    return dev


def trained(name, x, seed):
    if name == DISTANCE:
        scale = StandardScaler().fit(x)
        return lambda samples: np.sqrt(np.mean(scale.transform(samples)**2, axis=1))
    pipe = fit(name, x, seed)
    return lambda samples: scores(pipe, samples)


def fold_pairs(dev):
    for split in sorted(dev.split.unique()):
        train, val = dev[dev.split != split], dev[dev.split == split]
        if set(train.filename_group) & set(val.filename_group):
            raise ValueError("Provisional group crosses folds.")
        yield split, train, val


def compare(dev, model, names):
    folds, times, omissions = [], [], {}
    for split, train, valid in fold_pairs(dev):
        x = train[names].dropna().to_numpy(float)
        score = trained(model, x, SEED)
        other = trained(model, x, SEED + 1)
        val = valid.dropna(subset=names)
        whole = val[names].to_numpy(float)
        base = score(whole)
        pairs = val.dropna(subset=[f"{p}_{n}" for p in ("first", "last") for n in names])
        a, b = [score(pairs[[f"{p}_{n}" for n in names]].to_numpy(float)) for p in ("first", "last")]
        corr = rho(a, b)
        if corr is None:
            raise ValueError("Insufficient pairs for four-fold comparison.")
        influence = {}
        for key in valid.filename_group.unique():
            keep = (pairs.filename_group != key).to_numpy()
            influence[key] = rho(a[keep], b[keep])
        lean = names.index("forward_lean.mean")
        shifted = whole.copy()
        shifted[:, lean] += 0.5 * x[:, lean].std()
        missing = None
        if set(names).issubset(NAMES):
            masked = val[[f"masked_{n}" for n in names]].to_numpy(float)
            ok = np.isfinite(masked).all(axis=1)
            if ok.any():
                missing = {"n": int(ok.sum()), "rho": rho(base[ok], score(masked[ok]))}
        for j in range(10):
            single = whole[[j % len(whole)]]
            start = time.perf_counter_ns()
            score(single)
            times.append((time.perf_counter_ns() - start)/1e6)
        folds.append(dict(fold=split, training=len(x), scored=len(base), pairs=len(pairs),
                          rho=corr, omit=influence, seed_rho=rho(base, other(whole)),
                          median_abs_shift=float(np.median(abs(score(shifted) - base))),
                          masked=missing))
    average = np.mean([f["rho"] for f in folds])
    for f in folds:
        for group, value in f["omit"].items():
            if value is not None:
                omissions[group] = average + (value - f["rho"])/len(folds)
    summary = dict(model=model, inputs=len(names), mean_rho=average,
                   scored=sum(f["scored"] for f in folds), pairs=sum(f["pairs"] for f in folds),
                   coverage=sum(f["scored"] for f in folds)/len(dev),
                   omit_min=min(omissions.values()), omit_max=max(omissions.values()),
                   median_ms=float(np.median(times)),
                   mean_seed_rho=float(np.mean([f["seed_rho"] for f in folds])),
                   median_fold_abs_shift=float(np.median([f["median_abs_shift"] for f in folds])))
    return {"summary": summary, "features": names, "folds": folds, "omit_group_mean": omissions}


def main():
    warnings.simplefilter("error", ConvergenceWarning)
    dev = dev_table()
    studies = {}
    for variant, names in [("core", NAMES), ("expanded", NAMES + EXTRA)]:
        studies[variant] = [compare(dev, model, names) for model in (*MODELS, DISTANCE)]
    ablations = {
        "means_only": NAMES[::2], "without_knee": NAMES[2:], "without_hip": NAMES[:2]+NAMES[4:],
        "without_lean_sd": NAMES[:-1], "add_elbow": NAMES+EXTRA[:1], "add_pelvis": NAMES+EXTRA[1:],
    }
    ablated = {label: compare(dev, FOREST, names) for label, names in ablations.items()}
    ranked = pd.DataFrame([dict(configuration=key, **entry["summary"])
                           for key, entries in studies.items() for entry in entries])
    ranked.to_csv(REPORTS / "phase3_model_comparison.csv", index=False)
    pd.DataFrame([dict(configuration=k, **v["summary"]) for k, v in ablated.items()]
                 ).to_csv(REPORTS / "feature_ablation.csv", index=False)
    bundle = load_motion(ARTIFACT, PIN)
    background = dev[NAMES].to_numpy(float)
    ref = scores(bundle["pipeline"], background)
    baseline, phi = exact_shap(bundle["pipeline"], background, background)
    previous = json.loads((ROOT / "motion_shap.json").read_bytes())
    historical = json.loads((ROOT / "evaluation_results.json").read_bytes())
    check = [abs(previous["baseline_mean_score"] + sum(previous["contributions"][s["recording_id"]].values())
                 - s["score"]) for s in historical["test_recordings"]]
    np.testing.assert_allclose(check, 0, atol=1e-10)
    details = dict(model=bundle["model_name"], version=bundle["model_version"], sha256=PIN,
                   seed=SEED, development=len(dev), provisional_groups=dev.filename_group.nunique(),
                   protocol="Development only. Historical holdout excluded. No replacement without fresh confirmation.",
                   experiments=studies, ablations=ablated,
                   development_scores=ref.tolist(), shap_baseline=baseline,
                   historical_max_additivity_error=max(check),
                   development_mean_absolute_shap=dict(zip(NAMES, abs(phi).mean(axis=0).tolist())),
                   development_max_additivity_error=float(abs(baseline + phi.sum(axis=1) - ref).max()))
    write_json(REPORTS / "phase3_evaluation.json", details)
    print(ranked.to_string(index=False))


if __name__ == "__main__":
    main()
