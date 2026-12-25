"""Serial, offline, paired robustness study. Never run in an API worker."""
import argparse
import hashlib
import json
import platform
import time
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

import cv2
import numpy as np
import pandas as pd

from runform.pose import offline
from runform.pose.acquisition import prepare_frame
from runform.pose.detector import DEFAULT_TASK_MODEL_PATH
from runform.pose.enhancement import apply_low_light_boost, apply_unblur
from runform.pose.service import analyze_pose_video_file

PILOT = ["fd2b2e29-a0bb-4e9e-80fd-1589add5787b", "3d2aab25-4d67-4299-b7e0-310bcca12ea6"]
CONDITIONS = ("clean", "dark", "dark_boost", "blur", "blur_sharpen")
ANGLES = ["forward_lean", "left_knee_flexion", "right_knee_flexion", "left_elbow_angle", "right_elbow_angle"]


def transform(frame, condition):
    if condition == "clean":
        return frame
    if condition in ("dark", "dark_boost"):
        dark = cv2.convertScaleAbs(frame, alpha=.35)
        return apply_low_light_boost(dark) if condition == "dark_boost" else dark
    if condition in ("blur", "blur_sharpen"):
        blurred = cv2.GaussianBlur(frame, (13, 13), 3)
        return apply_unblur(blurred) if condition == "blur_sharpen" else blurred
    raise ValueError(condition)


def measure(path, condition, limit):
    def prepare(*args):
        image, selected = prepare_frame(*args)
        return transform(image, condition), selected

    with TemporaryDirectory() as tmp, patch.object(offline, "prepare_frame", prepare):
        archive = Path(tmp)/"measurements.zip"
        start = time.perf_counter()
        report = analyze_pose_video_file(path, max_frames=limit, export_path=archive).report
        elapsed = time.perf_counter()-start
        with ZipFile(archive) as z:
            f = pd.read_csv(z.open("frames.csv"))
    session = report["stride_review"]["session"]
    if len(f) < limit:
        raise ValueError("Truncated input")
    return dict(seconds=round(elapsed, 3), pose_frames=int((f.poses_detected>0).sum()),
                multiple=int((f.poses_detected>1).sum()), frames=len(f),
                view=report["camera_view"]["value"], direction=report["running_direction"]["value"],
                strides=session["accepted_strides"], cadence=session["cadence_spm"],
                reason="" if session["accepted_strides"] else report["stride_review"]["feedback"][0],
                model=report["model_information"].get("model_sha256"),
                values=json.loads(f[["timestamp_sec", *ANGLES]].to_json(orient="records", double_precision=12)))


def compare(base, run):
    x, y = (pd.DataFrame(a["values"], dtype=float) for a in (base, run))
    if not np.array_equal(x.timestamp_sec, y.timestamp_sec):
        raise ValueError("Different presentation clock")
    for key in ANGLES:
        delta = (y[key]-x[key]).dropna()
        if key == "forward_lean" and base["direction"] != run["direction"]:
            delta = delta.iloc[:0]
        yield dict(metric=key, clean_valid=x[key].count(), valid=y[key].count(),
                   paired=len(delta), mean_abs_change_deg=delta.abs().mean(),
                   signed_change_deg=delta.mean(), p95_abs_change_deg=delta.abs().quantile(.95))


def run(root, output, ids, limit):
    if not ids or limit < 1:
        raise ValueError("Choose recordings and a positive frame limit")
    output.mkdir(parents=True, exist_ok=True)
    registry = pd.read_csv("reports/phase4e_video_results.csv")
    registry = registry[registry.dataset=="9cr3fjhrzy.1"].set_index("video_id")
    rows, pairs, failures = [], [], []
    info = dict(python=platform.python_version(), mediapipe=version("mediapipe"),
                numpy=np.__version__, cv2=cv2.__version__, platform=platform.platform(),
                script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), limit=limit)
    for rid in ids:
        base = None
        try:
            expected = registry.loc[rid, "sha256"]
            path = root/(rid+".mov")
            if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
                raise ValueError("Source hash mismatch")
        except Exception as exc:
            failures.append(dict(video=rid, condition="input", error=str(exc)))
            continue
        for condition in CONDITIONS:
            try:
                cache = output/f"{rid}-{condition}.json"
                meta = dict(info, sha256=expected, condition=condition)
                if cache.exists():
                    record = json.loads(cache.read_bytes())
                    if record["meta"] != meta or record["result"]["model"] != hashlib.sha256(DEFAULT_TASK_MODEL_PATH.read_bytes()).hexdigest():
                        raise ValueError("Cache configuration changed. Select a new output folder.")
                    result = record["result"]
                else:
                    result = measure(path, condition, limit)
                    temp = cache.with_suffix(".tmp")
                    temp.write_text(json.dumps(dict(meta=meta, result=result),allow_nan=False))
                    temp.replace(cache)
                if condition == "clean":
                    base = result
                key = dict(video=rid, condition=condition)
                changes = [{**key, **p} for p in compare(base, result)]
                pairs.extend(changes)
                rows.append({**key, **{k:v for k,v in result.items() if k!="values"}})
                print(rid[:6], condition, result["strides"], result["seconds"], flush=True)
            except Exception as exc:
                failures.append(dict(video=rid, condition=condition, error=str(exc)))
                print(failures[-1], flush=True)
                if condition == "clean":
                    break
    pd.DataFrame(rows).to_csv(output/"runs.csv", index=False)
    pd.DataFrame(pairs).to_csv(output/"consistency.csv", index=False)
    pd.DataFrame(failures, columns=["video","condition","error"]).to_csv(output/"failures.csv", index=False)
    if failures:
        raise RuntimeError("See failures.csv for incomplete jobs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data/raw/running_posture"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/phase4f/pilot"))
    parser.add_argument("--ids", nargs="+", default=PILOT)
    parser.add_argument("--frames", type=int, default=120)
    args = parser.parse_args()
    run(args.root,args.output,args.ids,args.frames)
