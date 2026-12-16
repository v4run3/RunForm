"""Opt-in local end-to-end check with the first scored holdout recording."""

import json
import os
import tempfile
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from runform import api
from runform.ml.posture_data import RAW


def main():
    evaluation = json.loads(Path("reports/evaluation_results.json").read_bytes())
    if os.getenv("RUNFORM_MOTION_SHA256") != evaluation["artifact_sha256"]:
        raise ValueError("Pin the trusted local reference artifact before running this check.")
    sample = evaluation["test_recordings"][0]
    source = RAW / (sample["recording_id"] + ".mov")
    with tempfile.TemporaryDirectory() as folder:
        api.POSE_MEDIA_DIR = Path(folder)
        with TestClient(api.app) as client, source.open("rb") as file:
            response = client.post("/api/pose-analysis", files={"file": (source.name, file)})
            response.raise_for_status()
            report = response.json()
            movement = report["ml_assessment"]["movement_comparison"]
            assert movement["prediction_status"] == "available", movement["unavailable_reason"]
            assert not movement["predicted_labels"] and not movement["prediction_probabilities"]
            np.testing.assert_allclose(movement["deviation_score"], sample["score"], rtol=1e-6)
            saved = client.get(report["output_artifacts"]["report"])
            saved.raise_for_status()
            assert saved.json()["ml_assessment"]["movement_comparison"] == movement
            print("POST", response.status_code, "GET", saved.status_code, source.stem,
                  movement["model_name"], movement["deviation_score"],
                  len(movement["supporting_features"]), "inputs")


if __name__ == "__main__":
    main()
