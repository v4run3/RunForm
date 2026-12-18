"""Independent video decodes with fresh tracking state for each development probe."""

from __future__ import annotations

import argparse
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import imageio_ffmpeg
import numpy as np
import pandas as pd

from .batch import write_json
from .inference import sha256
from .motion import NAMES, restriction, scores
from .phase3_baseline import ROOT
from .posture_data import FEATURES, PROCESSED, RAW
from .posture_extract import cache_folder
from .posture_trial import REPORTS, rho, split_data

PROBES = PROCESSED / "phase3_probes"
FILTERS = {
    "first": "null", "second": "null", "mirror": "hflip",
    "half_resolution": "scale=trunc(iw/4)*2:trunc(ih/4)*2",
    "darker": "eq=brightness=-0.12", "15fps": "fps=15",
    "drop_10pct": r"select=not(eq(mod(n\,10)\,5))", "short_5s": "trim=end_frame=150",
}


def jobs():
    data = pd.read_csv(ROOT / FEATURES.name, dtype={"filename_group": str})
    dev, _ = split_data(data)
    for row in dev.sort_values("recording_id").drop_duplicates("split").itertuples():
        for variant in FILTERS:
            yield row.recording_id, row.filename_group, row.split, variant


def run_probe(job):
    import cv2

    from runform.pose.service import analyze_pose_video_file

    cv2.setNumThreads(1)
    rid, group, split, variant = job
    path = PROBES / rid / variant
    path.mkdir(parents=True, exist_ok=True)
    source = RAW / f"{rid}.mov"
    identity = json.loads((cache_folder(rid) / "manifest.json").read_bytes())
    if sha256(source) != identity["video_sha256"]:
        raise ValueError("Probe input is inconsistent with baseline.")
    start = 435 if variant == "second" else 0
    vf = f"trim=start_frame={start}:end_frame={start+435},setpts=PTS-STARTPTS,{FILTERS[variant]}"
    marker = path / "result.json"
    if marker.is_file() and json.loads(marker.read_bytes())["filter"] == vf:
        return
    with TemporaryDirectory(dir=path) as tmp:
        video = Path(tmp) / "probe.mp4"
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-threads", "2",
                        "-i", str(source), "-vf", vf, "-fps_mode", "passthrough", "-an",
                        "-threads", "2", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "0",
                        str(video)], check=True)
        report = analyze_pose_video_file(video, export_path=path / "measurements.zip").report
    write_json(marker, {"recording_id": rid, "group": group, "split": split, "variant": variant,
                        "filter": vf, "report": report})
    print(rid, variant, report["video_metadata"]["decoded_frames"], restriction(report), flush=True)


def mirror_distances(path):
    def points(variant):
        with ZipFile(path / variant / "measurements.zip") as archive:
            data = pd.read_csv(archive.open("landmarks.csv"))
        data = data[data.observed_valid == 1]
        return data.set_index(["frame", "landmark"])[["x_norm", "y_norm"]]
    a, b = points("first"), points("mirror")
    b["x_norm"] = 1 - b.x_norm
    errors = {}
    for side in ("left", "right"):
        keys = [f"{side}_{joint}" for joint in ("hip", "knee", "ankle")]
        coords = a.loc[a.index.get_level_values(1).isin(keys)]
        other = "right" if side == "left" else "left"
        mapping = {key.replace(side, other): key for key in keys}
        swapped = b[b.index.get_level_values(1).isin(mapping)].rename(index=mapping, level=1)
        for label, target in (("same", b), ("swapped", swapped)):
            delta = (coords - target.reindex(coords.index)).dropna()
            errors[f"{side}_{label}_n"] = len(delta)
            errors[f"{side}_{label}_distance"] = (float(np.median(np.linalg.norm(delta, axis=1)))
                                                  if len(delta) else None)
    return errors


def summarize(bundle):
    rows = []
    for rid, group, split, variant in jobs():
        path = PROBES / rid
        report = json.loads((path / variant / "result.json").read_bytes())["report"]
        f = report["ml_features"]
        if f["processing_fingerprint"] != bundle["processing_fingerprint"]:
            raise ValueError("Inconsistent probe preprocessing.")
        reason = restriction(report)
        vid = report["video_metadata"]
        result = dict(recording_id=rid, group=group, split=split, variant=variant,
                      frames=vid["decoded_frames"], duration=vid["duration_sec"],
                      hz=vid["effective_sampling_hz"], view=f["camera_view"],
                      facing=f["facing_direction"], pose_coverage=f["quality"]["valid_pose_coverage"],
                      reason=reason, score=None)
        for key in ("forward_lean", "right_knee_angle", "left_knee_angle", "right_hip_angle", "left_hip_angle"):
            result[key] = f["values"][key + ".mean"]
            result[key + "_coverage"] = f["quality"]["metric_coverage"][key]
        if not reason:
            result["score"] = float(scores(bundle["pipeline"], [[f["values"][k] for k in NAMES]])[0])
        if variant == "mirror":
            result.update(mirror_distances(path))
        rows.append(result)
    df = pd.DataFrame(rows)
    paired = df.pivot(index="recording_id", columns="variant", values="score")
    df["delta_from_first"] = df.score - df.recording_id.map(paired["first"])
    df.to_csv(REPORTS / "robustness_results.csv", index=False)
    valid = paired[["first", "second"]].dropna()
    return {"pairs": len(valid), "rho": rho(valid["first"].to_numpy(), valid["second"].to_numpy())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=2)
    args = parser.parse_args()
    if args.workers == 1:
        for job in jobs():
            run_probe(job)
    else:
        with ProcessPoolExecutor(args.workers) as pool:
            list(pool.map(run_probe, jobs()))
    from .motion import load_motion
    from .phase3_baseline import ARTIFACT, PIN

    print(summarize(load_motion(ARTIFACT, PIN)))
