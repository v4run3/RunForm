"""Write-once historical snapshot with exact score and provenance checks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from .batch import read_rows
from .inference import sha256
from .motion import MODEL_PATH, NAMES, VERSION, load_motion, scores
from .posture_data import FEATURES
from .posture_extract import cache_folder
from .posture_trial import REPORTS, split_data

PIN = "50f5a5dc7fb6c162c02990d41530b43c2f6ea78fb3d024caf7de8955f4bf60fb"
ROOT = MODEL_PATH.parent / "baselines" / VERSION
ARTIFACT = ROOT / MODEL_PATH.name


def save_once(path, content):
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError(f"Historical file differs. Refusing to overwrite {path}")
    else:
        with path.open("xb") as out:
            out.write(content)


def snapshot():
    ROOT.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((REPORTS / "evaluation_results.json").read_bytes())
    if (sha256(MODEL_PATH) != PIN or metadata["artifact_sha256"] != PIN
            or sha256(FEATURES) != metadata["feature_sha256"]):
        raise ValueError("Restore the historical model and data before snapshotting.")
    for path in (MODEL_PATH, FEATURES, Path("requirements-phase2.txt"),
                 Path("docs/running-posture-study.md"),
                 *(REPORTS / name for name in ("evaluation_results.json", "model_comparison.csv",
                   "ml_experiments.md", "dataset_audit.md", "motion_shap.json"))):
        save_once(ROOT / path.name, path.read_bytes())
    bundle = load_motion(ARTIFACT, PIN)
    data = pd.read_csv(ROOT / FEATURES.name, dtype={"filename_group": str}, float_precision="round_trip")
    dev, test = split_data(data)
    if (len(dev), len(test), dev.filename_group.nunique(), test.filename_group.nunique()) != (35, 12, 16, 5):
        raise ValueError("Historical split mismatch.")
    if dict(zip(data.filename_group, data.split)) != metadata["partitions"]:
        raise ValueError("Incorrect fold assignment.")
    save_once(ROOT / "split.csv", data[["recording_id", "filename_group", "split", "exclusion"]]
              .to_csv(index=False, lineterminator="\n").encode())
    report = json.loads((cache_folder(dev.recording_id.iloc[0]) / "report.json").read_bytes())
    scaler = bundle["pipeline"][0]
    np.testing.assert_allclose(scaler.mean_, dev[NAMES].mean().to_numpy(), atol=1e-10)
    np.testing.assert_allclose(scaler.scale_, dev[NAMES].std(ddof=0).to_numpy(), atol=1e-10)
    details = {k: v for k, v in bundle.items() if k != "pipeline"}
    details.update(seed=metadata["seed"], model_sha256=PIN, historical_commit="74bd44a",
                   configuration=report["configuration"], pose=report["model_information"],
                   gait=report["temporal_metrics"]["configuration"],
                   mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist())
    save_once(ROOT / "metadata.json", json.dumps(details, indent=2, sort_keys=True).encode())
    historical = {item["recording_id"]: item["score"] for item in metadata["test_recordings"]}
    actual = scores(bundle["pipeline"], test[NAMES].to_numpy())
    residual = np.abs(actual - test.recording_id.map(historical).to_numpy())
    np.testing.assert_allclose(residual, 0, atol=1e-12)
    for row, model in zip(read_rows(ROOT / "model_comparison.csv"), metadata["models"], strict=True):
        assert row["model"] == model["model"]
        for key in ("cv_half_rho", "test_half_rho"):
            np.testing.assert_allclose(float(row[key]), model[key], atol=1e-12)
    checksum = "".join(f"{sha256(p)}  {p.name}\n" for p in sorted(ROOT.iterdir()) if p.name != "SHA256SUMS")
    save_once(ROOT / "SHA256SUMS", checksum.encode())
    print("Verified", PIN, "maximum absolute historical score error", residual.max())


def reproduce():
    """Train from the tracked feature table without replacing any historical outputs."""
    from .posture_trial import main

    with TemporaryDirectory() as tmp:
        trial = Path(tmp) / MODEL_PATH.name
        main(model_path=trial, reports=Path(tmp))
        if sha256(trial) != PIN:
            raise ValueError("Re-training differed from the published digest. Check the pinned environment.")
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        save_once(MODEL_PATH, trial.read_bytes())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reproduce", action="store_true", help="Refit in isolation and require identical bytes.")
    if parser.parse_args().reproduce:
        reproduce()
    snapshot()
