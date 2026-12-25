"""Run from repository root. Only reviewer/ may go to raters."""
import csv
import io
import json
import hashlib
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

from runform.pose.gait import GaitConfig, local_ground, runs

ROOT = Path("data/processed/phase4b")
OUT = Path("data/processed/phase4c/reviewer")


def table(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def save(name, rows):
    with Path("reports", name).open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def inventory():
    manifest = {r["sha256"]: r for r in table(Path("data/processed/running_posture/manifest.csv"))}
    paths = []
    rows = []
    for path in sorted(Path(".").rglob("*")):
        if path.suffix.lower() not in {".mov", ".mp4", ".avi", ".m4v", ".webm", ".mkv", ".mpg", ".mpeg"} or not path.is_file():
            continue
        paths.append(str(path))
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        m = manifest.get(digest, {})
        cap = cv2.VideoCapture(str(path))
        fps = cap.get(cv2.CAP_PROP_FPS)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        ok = cap.read()[0]
        cap.release()
        derivative = any(k in path.parts for k in ("results", "output", "pose_media", "prepared")) or "annotated" in path.name
        status = "manual_view_check"
        if not ok:
            status = "decode_failed"
        elif derivative:
            status = "exclude_derived"
        elif fps < 24:
            status = "check_clock_below_24"
        elif m:
            status = m["processing_status"]
        elif any(x in path.stem.lower() for x in ("front", "rear", "walking", "combined")):
            status = "likely_wrong_view_or_activity"
        elif "side" in path.stem.lower():
            status = "side_candidate_check_view"
        rows.append(dict(file_number=len(rows)+1, folder=path.parts[1], sha256=digest,
                         frames=n, fps=fps, first_frame_decoded=ok, status=status,
                         participant_id=m.get("participant_id", ""), provisional_group=m.get("filename_group", "")))
    save("phase4c_inventory.csv", rows)
    Path("data/processed/phase4c/paths.json").write_text(json.dumps(paths))


def trace(z, report, t):
    cfg = GaitConfig(**report["experimental_settings"]["gait"])
    scale = report["event_evidence"]["torso_scale_px"]
    xy = {}
    for r in csv.DictReader(io.StringIO(z.read("landmarks.csv").decode())):
        a = xy.setdefault(r["landmark"], np.full((len(t), 2), np.nan))
        if r["observed_valid"] == "1":
            a[int(r["frame"])] = [r["processed_x_px"], r["processed_y_px"]]
    rows = []
    continuous = np.r_[True, np.diff(t) <= 1.8 * np.median(np.diff(t))]
    for side in ("left", "right"):
        heel, toe, ankle, hip = [xy[side+"_"+k] for k in ("heel", "foot_index", "ankle", "hip")]
        y = np.maximum(heel[:, 1], toe[:, 1])
        x = (ankle[:, 0] - hip[:, 0]) * (1 if report["direction"] == "right" else -1)
        d = (local_ground(t, y, cfg) - y) / scale
        valid = np.isfinite(x+y)
        fringe = valid & continuous & (d <= cfg.release_band_torso)
        def log(a, b, reason, duration=None, sweep=None):
            rows.append(dict(side=side, first=int(a), last=int(b), start_s=t[a], end_s=t[b],
                             reason=reason, stance_s=duration, sweep_torso=sweep))
        for mask, label in [(~valid, "missing_foot_or_hip"), (valid & ~np.isfinite(d), "ground_unavailable")]:
            for a, b in runs(mask):
                log(a, b-1, label)
        for a, b in runs(fringe):
            near = np.flatnonzero(d[a:b] <= cfg.contact_band_torso) + a
            if not len(near):
                log(a, b-1, "outside_contact_band")
            elif not a or b == len(t):
                log(a, b-1, "clip_boundary")
            elif not (valid[a-1] and valid[b] and continuous[a] and continuous[b]):
                log(a, b-1, "missing_or_discontinuous_boundary")
            else:
                i = near[0]
                duration, sweep = t[b]-t[i], (x[i]-x[b])/scale
                reasons = []
                if duration < cfg.min_stance_sec:
                    reasons.append("too_short")
                if duration > cfg.max_stance_sec:
                    reasons.append("too_long")
                if sweep < cfg.min_forward_excursion_torso:
                    reasons.append("insufficient_sweep")
                log(i, b, "+".join(reasons) or "passed", duration, sweep)
    assert sum(r["reason"] == "passed" for r in rows) == report["event_evidence"]["candidate_stance_episodes"]
    return rows


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    for clip, key in [("A", "011ce0"), ("B", "a0071a")]:
        report = json.loads(Path(f"reports/phase4b_{key}.json").read_bytes())
        blind = table(ROOT / ("pilot_"+key) / "blind.csv")
        with ZipFile(ROOT / (key+".zip")) as z:
            t = np.array([float(r["timestamp_sec"]) for r in csv.DictReader(io.StringIO(z.read("frames.csv").decode()))])
            assert len(blind) == 2*len(t) == 600 and all(float(r["timestamp_sec"]) == t[i//2] and not r["event"] for i,r in enumerate(blind))
            save(f"phase4c_trace_{clip}.csv", trace(z, report, t))
        cap = cv2.VideoCapture(str(Path("data/raw/running_posture") / report["source"]))
        for i, ts in enumerate(t):
            ok, frame = cap.read()
            if not ok or abs(cap.get(cv2.CAP_PROP_POS_MSEC)/1000-ts) > .001:
                raise ValueError((clip, i, ts))
            if not cv2.imwrite(str(OUT / f"{clip}{i}.jpg"), frame):
                raise IOError(i)
        cap.release()
    import shutil
    shutil.copyfile(Path(__file__).with_name("phase4c.html"), OUT / "index.html")
    write_instructions()


def write_instructions():
    guide = Path("reports/phase4c_validation.md").read_text(encoding="utf8")
    instructions = guide.split("Open index.html locally.", 1)[1].split("## Analyst workflow", 1)[0]
    (OUT / "README.txt").write_text("Open index.html locally." + instructions, encoding="utf8")


if __name__ == "__main__":
    prepare()
    inventory()
