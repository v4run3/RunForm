"""Notebook regression checks use a geometric fixture and no study observations."""
import io
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
import pytest


def test_acquisition_notebook_and_missing_detection(tmp_path):
    notebook = json.loads(Path("notebooks/Phase4A_Dataset_Acquisition.ipynb").read_bytes())
    scope = {}
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            body = "".join(cell["source"])
            code = compile(body, "<notebook>", "exec")
            if body.startswith(("from pathlib", "def angles")):
                exec(code, scope)
    scope["WORK"] = tmp_path
    points = {"rightknee": (10, 10), "righthip": (10, 4), "rightankle": (16, 10)}
    assert scope["angles"](points)["right_knee"] == pytest.approx(90)
    coco = {"categories": [{"id": 1, "keypoints": list(points)}],
            "images": [{"id": 7, "width": 20, "height": 20, "file_name": "sample.png"}],
            "annotations": [{"image_id": 7, "category_id": 1,
                             "keypoints": [v for xy in points.values() for v in (*xy, 2)]}]}
    archive = io.BytesIO()
    with ZipFile(archive, "w") as z:
        z.writestr("sample.png", cv2.imencode(".png", np.zeros((20, 20, 3), dtype=np.uint8))[1].tobytes())
    detector = type("MissingPose", (), {"detect": lambda self, frame: None})()
    with ZipFile(archive) as z:
        row = scope["evaluate_images"](z, coco, detector, 500).loc["right_knee"]
    assert (row.references, row.matched, row.detection_coverage) == (1, 0, 0)
    assert np.isnan(row.mae_deg)
