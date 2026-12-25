"""Audit cached author files, without importing or executing any author code."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from runform.ml.gait_author import load_series, metadata, spatial, temporal, from_runform
from scripts.gait_acquire import ROOT

REPORT = Path("reports")


def pilot(count):
    rid = "fd2b2e29-a0bb-4e9e-80fd-1589add5787b"
    cache = Path("data/processed/running_posture/cache")/rid/"9cr3fjhrzy"/rid
    digest = hashlib.sha256((Path("data/raw/running_posture")/(rid+".mov")).read_bytes()).hexdigest()
    if digest != json.loads((cache/"manifest.json").read_bytes())["video_sha256"]:
        raise ValueError("Wrong recording")
    with ZipFile(cache/"measurements.zip") as z:
        report = json.loads(z.read("analysis.json"))
        f = pd.read_csv(z.open("frames.csv"))
        m = pd.read_csv(z.open("landmarks.csv"))
    # A right-facing treadmill profile is treated as a left-entry analogue.
    raw = from_runform(m, f.width_px.iloc[0], f.height_px.iloc[0])
    segment = raw[:60]
    smooth, centered, scaled = spatial(segment,"L")
    final, indices, swap = temporal(scaled,"L",count)
    return dict(recording=rid, sha256=digest, decoded=len(raw), selected_frames=[0,59],
                direction=report["running_direction"]["value"], assumed_entry="L",
                raw_shape=segment.shape, final_shape=final.shape, indices=indices.tolist(),
                swapped=swap, finite=bool(np.isfinite(final).all()),
                max_center_residual=float(abs(centered[:,:,:3].mean(axis=1)).max()),
                max_scale_residual=float(abs(np.linalg.norm(scaled[:,0,:2]-scaled[:,6,:2],axis=1)-1000).max()))


def audit():
    rows = json.loads((ROOT/"drive.json").read_bytes())
    with ZipFile(ROOT/"official.zip") as z:
        split = {n:k for k in ("training","test") for n in
                 z.read("gAIt-main/"+k+"_examples.txt").decode().splitlines()}
        commit = z.comment.decode()
    files, arrays = [], {}
    for item in rows:
        path = ROOT/item["path"]
        name, stage = item["name"], item["stage"]
        info = metadata(name)
        data, blanks = load_series(path)
        group = info["candidate_group"]
        key = (stage,info["approach"])
        bucket = arrays.setdefault(group,{})
        if key in bucket:
            raise ValueError("Ambiguous filename linkage")
        bucket[key] = data
        files.append(dict(stage=stage, name=name, **info, steps=len(data), channels=64,
                          blanks=blanks, nonfinite=int((~np.isfinite(data)).sum()),
                          sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                          array_hash=hashlib.sha256(data.tobytes()).hexdigest(),
                          published_split=split.get(name,"") if stage==5 else "",
                          participant_id="", partition="unassigned"))
    frame = pd.DataFrame(files)
    frame["duplicate_array"] = frame.duplicated(["stage","array_hash"],keep=False)
    frame.to_csv(REPORT/"gait_inventory.csv",index=False)
    final = frame[frame.stage==5]
    count, = final.steps.unique()
    checks = []
    for group, bucket in arrays.items():
        side, = [s for stage,s in bucket if stage==1]
        smooth,center,scaled = spatial(bucket[1,side],side)
        row = dict(candidate_group=group, original_entry=side,
                   smooth_match=smooth.shape == bucket[2,side].shape and np.allclose(smooth,bucket[2,side],atol=1e-7,rtol=0),
                   scale_match=np.allclose(scaled,bucket[3,side],atol=1e-7,rtol=0),
                   center_match=np.allclose(center,bucket[4,side],atol=1e-7,rtol=0))
        row["smoothed_length_delta"] = len(bucket[2,side])-len(smooth)
        if not row["smooth_match"] and len(bucket[2,side]) < len(smooth):
            row["smoothed_prefix_match"] = np.allclose(
                smooth[:len(bucket[2,side])],bucket[2,side],atol=1e-7,rtol=0)
        if (5,side) in bucket:
            target = bucket[5,side]
            opposite = bucket[5,"R" if side=="L" else "L"]
            row["mirror_match"] = np.array_equal(target * [-1,1,1,1], opposite)
            row["split_overlap"] = final[final.candidate_group==group].published_split.nunique()>1
            matches = []
            for swap in (0,1):
                ref = bucket[3,side][:,np.arange(16)^swap]
                hits = [np.flatnonzero((ref==t).all(axis=(1,2))) for t in target]
                if all(len(h)==1 for h in hits):
                    matches.append((swap,[int(h[0]) for h in hits]))
            if len(matches)==1:
                row["channel_swap"], idx = matches[0]
                row["stage3_indices"] = json.dumps(idx)
            try:
                output, _, _ = temporal(bucket[3,side],side,int(count))
                row["fit_match"] = np.array_equal(output,target)
            except ValueError as exc:
                row["fit_error"] = str(exc)
        else:
            try:
                temporal(bucket[3,side],side,int(count))
                row["fit_error"] = "No published counterpart"
            except ValueError as exc:
                row["fit_error"] = str(exc)
        checks.append(row)
    pd.DataFrame(checks).to_csv(REPORT/"gait_groups.csv",index=False)
    stats = dict(reference_commit=commit, pilot=pilot(int(count)), stages={})
    for stage, block in frame.groupby("stage"):
        canonical = block.drop_duplicates("candidate_group")
        stats["stages"][int(stage)] = dict(files=len(block), candidates=len(canonical),
            lengths={int(k):int(v) for k,v in block.steps.value_counts().items()},
            nonfinite=int(block.nonfinite.sum()), duplicate_rows=int(block.duplicate_array.sum()),
            labels={key:{int(k):int(v) for k,v in canonical[key].value_counts().items()} for key in "OFBSL"})
    (REPORT/"gait_compatibility.json").write_text(json.dumps(stats,indent=2)+"\n")


if __name__ == "__main__":
    audit()
