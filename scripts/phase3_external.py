"""Exercise the actual upload, overlay, report and ZIP paths with licensed local clips."""

from __future__ import annotations

import io
import json
import os
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from zipfile import ZipFile

import cv2
import imageio_ffmpeg
import psutil
from fastapi.testclient import TestClient

from runform import api
from runform.ml.batch import read_rows
from runform.ml.inference import sha256
from runform.ml.motion import NAMES, load_motion
from runform.ml.phase3_baseline import ARTIFACT, PIN
from runform.ml.posture_extract import write_table

MEDIA = Path("data/online_clip_tests")


def cases(folder):
    for item in read_rows(MEDIA / "sources.csv"):
        path = MEDIA / item["file"]
        if sha256(path) != item["sha256"]:
            raise ValueError(f"Source mismatch for {path}")
        yield path, "original", path.stem
        if path.stem == "treadmill-3ms-side":
            for name, vf in [("left_crop", "crop=450:480:0:0"),
                             ("mirror_crop", "crop=450:480:0:0,hflip"),
                             ("occluded", "crop=450:480:0:0,drawbox=x=0:y=340:w=iw:h=140:color=black:t=fill")]:
                output = folder / f"{name}.mp4"
                subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-i", str(path),
                                "-vf", vf, "-an", "-threads", "2", "-c:v", "libx264", "-crf", "12",
                                "-pix_fmt", "yuv420p", str(output)], check=True)
                yield output, name, path.stem


def run(client, path, variant, source):
    process = psutil.Process()
    memory = [process.memory_info().rss]
    stop = threading.Event()

    def monitor():
        while not stop.wait(.2):
            memory.append(process.memory_info().rss)

    thread = threading.Thread(target=monitor)
    thread.start()
    start = time.perf_counter()
    try:
        with path.open("rb") as handle:
            response = client.post("/api/pose-analysis", files={"file": (path.name, handle)})
    finally:
        stop.set()
        thread.join()
    row = dict(source=source, variant=variant, http=response.status_code,
               seconds=round(time.perf_counter()-start, 2), peak_rss_mib=round(max(memory)/2**20, 1))
    response.raise_for_status()
    report = response.json()
    ml = report["ml_assessment"]["movement_comparison"]
    artifacts = report["output_artifacts"]
    saved = client.get(artifacts["report"]).json()
    assert saved["ml_assessment"]["movement_comparison"] == ml
    with ZipFile(io.BytesIO(client.get(artifacts["measurements"]).content)) as archive:
        assert json.loads(archive.read("analysis.json"))["ml_assessment"]["movement_comparison"] == ml
    assert client.get(artifacts["overlay_video"]).status_code == 200
    q = report["quality_assessment"]
    row.update(status=report["analysis_status"], frames=report["video_metadata"]["decoded_frames"],
               duration=report["video_metadata"]["duration_sec"], view=report["camera_view"]["value"],
               facing=report["running_direction"]["value"], pose=q["valid_pose_coverage"],
               landmarks=q["mean_landmark_coverage"], multiple=q["multiple_person_frames"],
               available_inputs=sum(report["ml_features"]["values"][k] is not None for k in NAMES),
               prediction=ml["prediction_status"], score=ml["deviation_score"], reason=ml["unavailable_reason"])
    return row


def main():
    cv2.setNumThreads(1)
    os.environ.update(RUNFORM_MOTION_MODEL=str(ARTIFACT), RUNFORM_MOTION_SHA256=PIN)
    load_motion(ARTIFACT, PIN)
    rows = []
    with tempfile.TemporaryDirectory() as tmp, TestClient(api.app) as client:
        api.POSE_MEDIA_DIR = Path(tmp)
        for case in cases(Path(tmp)):
            row = run(client, *case)
            rows.append(row)
            write_table(Path("reports/external_video_results.csv"), rows)
            print(row, flush=True)


if __name__ == "__main__":
    main()
