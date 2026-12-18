"""Opt-in local end-to-end check with the first scored holdout recording."""

import argparse
import io
import json
import os
import tempfile
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from fastapi.testclient import TestClient

from runform import api
from runform.ml.posture_data import RAW


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", action="store_true", help="Test completed recording storage with an existing clip.")
    camera = parser.parse_args().camera
    evaluation = json.loads(Path("reports/evaluation_results.json").read_bytes())
    if os.getenv("RUNFORM_MOTION_SHA256") != evaluation["artifact_sha256"]:
        raise ValueError("Pin the trusted local reference artifact before running this check.")
    sample = next(s for s in evaluation["test_recordings"] if not camera or s["cycles"] == 0)
    source = RAW / (sample["recording_id"] + ".mov")
    with tempfile.TemporaryDirectory() as folder:
        api.POSE_MEDIA_DIR = Path(folder)
        api.DB_PATH = Path(folder) / "test.db"
        api.SECRET_PATH = Path(folder) / "secret"
        api.MEDIA_DIR = Path(folder) / "account"
        api.init_db()
        with TestClient(api.app) as client, source.open("rb") as file:
            if camera:
                auth = client.post("/api/auth/register", json={"email": "test@example.test", "password": os.urandom(16).hex()})
                auth.raise_for_status()
                client.headers["Authorization"] = "Bearer " + auth.json()["token"]
            response = client.post("/api/analyze-video" if camera else "/api/pose-analysis",
                                   data={"source_type": "camera"} if camera else {},
                                   files={"file": (source.name, file)})
            response.raise_for_status()
            report = response.json()
            movement = report["ml_assessment"]["movement_comparison"]
            assert movement["prediction_status"] == "available", movement["unavailable_reason"]
            assert not movement["predicted_labels"] and not movement["prediction_probabilities"]
            np.testing.assert_allclose(movement["deviation_score"], sample["score"], rtol=1e-6)
            saved = client.get(report["output_artifacts"]["report"])
            saved.raise_for_status()
            assert saved.json()["ml_assessment"]["movement_comparison"] == movement
            if camera:
                assert report["temporal_metrics"]["valid_cycle_count"] == 0
                assert client.get("/api/analyses").json()[0]["source_type"] == "camera"
                archive = client.get(report["output_artifacts"]["measurements"])
                with ZipFile(io.BytesIO(archive.content)) as zipped:
                    assert json.loads(zipped.read("analysis.json"))["ml_assessment"]["movement_comparison"] == movement
            print("POST", response.status_code, "GET", saved.status_code, source.stem,
                  movement["model_name"], movement["deviation_score"],
                  len(movement["supporting_features"]), "inputs")


if __name__ == "__main__":
    main()
