"""Prepared O-rating experiment. Import and preparation never fit a model."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.preprocessing import StandardScaler

from .gait_author import load_series

SEED = 20261225
FEATURES = [f"{signal}_{stat}" for signal in ("knee", "ankle_offset", "heel_offset")
            for stat in ("mean", "std", "min", "max")]


def features(series):
    """Reflection/side invariant XY summaries. No contact or cadence claim."""
    xy = series[:, :, :2]
    hip, knee, ankle = xy[:, 6:8], xy[:, 8:10], xy[:, 10:12]
    u, v = hip-knee, ankle-knee
    d = np.linalg.norm(u, axis=-1)*np.linalg.norm(v, axis=-1)
    torso = np.linalg.norm(xy[:, :2]-hip, axis=-1)
    if not np.isfinite(xy).all() or np.any(d <= 1e-8) or np.any(torso <= 1e-8):
        raise ValueError("Invalid or degenerate geometry")
    signals = [180-np.degrees(np.arccos(np.clip((u*v).sum(-1)/d, -1, 1))),
               abs(ankle[:, :, 0]-hip[:, :, 0])/torso,
               abs(xy[:, 12:14, 0]-hip[:, :, 0])/torso]
    return [float(f(a)) for a in signals for f in (np.mean, np.std, np.min, np.max)]


def partition(keys, mapping=None):
    """Union all known recording/participant links before deterministic splitting."""
    keys = sorted(set(keys))
    parent = {k: k for k in keys}
    def root(k):
        while parent[k] != k:
            k = parent[k]
        return k
    if mapping is None:
        return {k: (k, "unassigned") for k in keys}, "candidate-only"
    mapping = mapping.fillna("").astype(str)
    required = {"candidate_group", "recording_id", "participant_id", "evidence"}
    if not required.issubset(mapping.columns) or mapping.candidate_group.duplicated().any():
        raise ValueError("Mapping requires unique candidate keys, recording_id, participant_id, evidence")
    rows = mapping.set_index("candidate_group")
    if not set(keys).issubset(rows.index):
        raise ValueError("Incomplete mapping")
    seen = {}
    for k in keys:
        row = rows.loc[k]
        if not row.recording_id.strip() or not row.evidence.strip():
            raise ValueError("Verified recording linkage and evidence required")
        for field in ("recording_id", "participant_id"):
            if row[field].strip():
                token = field, row[field]
                if token in seen:
                    parent[root(k)] = root(seen[token])
                seen[token] = k
    groups = sorted(set(root(k) for k in keys))
    if len(groups) < 5:
        raise ValueError("At least five independent groups needed for this proposed split")
    groups = np.random.default_rng(SEED).permutation(groups)
    n = max(1, len(groups)//5)
    assignment = {g: ("test" if i < n else "validation" if i < 2*n else "train")
                  for i, g in enumerate(groups)}
    scope = "participant" if all(rows.loc[k, "participant_id"].strip() for k in keys) else "recording-only"
    return {k: (root(k), assignment[root(k)]) for k in keys}, scope


def prepare(root, inventory, groups, output, mapping=None):
    inv = pd.read_csv(inventory)
    audited = pd.read_csv(groups).set_index("candidate_group")
    final = inv[inv.stage == 5].copy()
    links, scope = partition(inv.candidate_group, mapping)
    records = []
    paths = {(item["stage"], item["name"]): item["path"]
             for item in json.loads((Path(root)/"drive.json").read_text())}
    for key, rows in final.groupby("candidate_group", sort=True):
        original = rows[rows.approach == audited.loc[key, "original_entry"]]
        if len(original) != 1 or rows.O.nunique() != 1:
            raise ValueError("Ambiguous original or conflicting O ratings")
        row = original.iloc[0]
        path = Path(root)/paths[(5, row["name"])]
        if hashlib.sha256(path.read_bytes()).hexdigest() != row.sha256:
            raise ValueError("Audited file checksum changed")
        array, _ = load_series(path)
        record = dict(candidate_group=key, O=int(row.O), source_sha256=row.sha256,
                      split_group=links[key][0], partition=links[key][1], exclusion="")
        try:
            record.update(zip(FEATURES, features(array)))
        except ValueError as exc:
            record["exclusion"] = str(exc)
        records.append(record)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    data = pd.DataFrame(records)
    data.to_csv(output/"features.csv", index=False)
    # Every stage and mirror inherits the exact same candidate assignment.
    inv["split_group"] = inv.candidate_group.map(lambda k: links.get(k, (k, "unassigned"))[0])
    inv["partition"] = inv.candidate_group.map(lambda k: links.get(k, (k, "unassigned"))[1])
    inv.to_csv(output/"all_variants.csv", index=False)
    data.groupby(["partition", "O"]).size().rename("count").to_csv(output/"rating_support.csv")
    (output/"plan.json").write_text(json.dumps(dict(seed=SEED, grouping_scope=scope,
        status="prepared_only", features=FEATURES, penalties=[0.01, 0.1, 1.0, 10.0],
        input_hashes={str(p): hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in (inventory, groups)},
        blockers=["Confirm O ordering, anchors and adjudication", "Confirm complete recording/segment linkage",
                  "Confirm research training permission"], trained=False), indent=2))
    if mapping is not None:
        mapping.to_csv(output/"mapping_snapshot.csv", index=False)
    return data


def probabilities(theta, x):
    beta = theta[:x.shape[1]]
    cut = np.r_[theta[x.shape[1]], theta[x.shape[1]] + np.cumsum(np.logaddexp(0, theta[x.shape[1]+1:])+1e-6)]
    cdf = expit(cut[None, :] - x@beta[:, None])
    return np.diff(np.c_[np.zeros(len(x)), cdf, np.ones(len(x))], axis=1)


class OrdinalModel:
    """L2 proportional-odds model with nine ordered cutpoints, ten ratings."""
    def __init__(self, penalty):
        self.penalty = penalty

    def fit(self, x, y):
        self.scaler = StandardScaler().fit(x)
        x = self.scaler.transform(x)
        y = np.asarray(y, dtype=int)
        initial = np.r_[np.zeros(x.shape[1]), -4., np.zeros(8)]
        def loss(theta):
            p = probabilities(theta, x)[np.arange(len(y)), y]
            return -np.log(np.maximum(p, 1e-15)).mean() + self.penalty*np.sum(theta[:x.shape[1]]**2)/2
        fit = minimize(loss, initial, method="L-BFGS-B", options={"maxiter": 2000})
        if not fit.success:
            raise ValueError(f"Ordinal optimizer failed: {fit.message}")
        self.theta = fit.x
        return self

    def predict(self, x):
        p = probabilities(self.theta, self.scaler.transform(x))
        return (np.cumsum(p, axis=1) < .5).sum(axis=1)


def metrics(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    if not len(y) or y.shape != pred.shape or not np.isin(y, range(10)).all() or not np.isin(pred, range(10)).all():
        raise ValueError("Require paired integer ratings 0 through 9")
    matrix = np.zeros((10, 10), dtype=int)
    np.add.at(matrix, (y.astype(int), pred.astype(int)), 1)
    weights = (np.arange(10)[:, None]-np.arange(10)[None, :])**2/81
    expected = np.outer(matrix.sum(1), matrix.sum(0))/len(y)
    denominator = (weights*expected).sum()
    return dict(n=len(y), ordinal_mae=float(abs(y-pred).mean()),
                quadratic_weighted_kappa=None if denominator == 0 else float(1-(weights*matrix).sum()/denominator),
                confusion_matrix=matrix.tolist(), true_distribution=matrix.sum(1).tolist(),
                predicted_distribution=matrix.sum(0).tolist())


def evaluate_future(data, *, confirmations):
    """Future explicit call only. No command-line training entry point."""
    if not all(confirmations.get(k) is True for k in ("ordinal_rubric", "complete_recording_links", "training_permission")):
        raise ValueError("Unresolved research prerequisites")
    if set(data.partition) != {"train", "validation", "test"}:
        raise ValueError("Freeze three partitions first")
    if data.groupby("split_group").partition.nunique().max() != 1:
        raise ValueError("Group leakage")
    if data.candidate_group.duplicated().any():
        raise ValueError("Only one original example per candidate")
    data = data[data.exclusion.fillna("") == ""]
    parts = [data[data.partition == p] for p in ("train", "validation", "test")]
    if any(p.empty for p in parts):
        raise ValueError("Empty eligible partition")
    train, validation, test = parts
    baseline = int(np.sort(train.O)[(len(train)-1)//2])
    candidates = []
    for penalty in (0.01, 0.1, 1., 10.):
        model = OrdinalModel(penalty).fit(train[FEATURES], train.O)
        score = metrics(validation.O.to_numpy(), model.predict(validation[FEATURES]))["ordinal_mae"]
        candidates.append((score, -penalty, model))
    _, _, model = min(candidates, key=lambda row: row[:2])
    # Keep the selected training-only fit frozen. Evaluate test once.
    return dict(selected_penalty=model.penalty, validation_mae=[c[0] for c in candidates],
                baseline_rating=baseline, baseline=metrics(test.O.to_numpy(), np.full(len(test), baseline)),
                ordinal=metrics(test.O.to_numpy(), model.predict(test[FEATURES])))
