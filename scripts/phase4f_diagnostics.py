"""Trace Phase 4E rejection and contact-angle missingness in cached exports."""
from pathlib import Path
import json
from zipfile import ZipFile

import numpy as np
import pandas as pd

from runform.pose.gait import GaitConfig, _episodes, _chains


def main():
    videos = pd.read_csv("reports/phase4e_video_results.csv")
    strides = pd.read_csv("reports/phase4e_feature_inventory.csv")
    failures, contacts = [], []
    for row in videos.itertuples():
        rid = row.video_id
        cache = Path("data/processed/running_posture/cache")/rid/"9cr3fjhrzy"/rid/"measurements.zip"
        if row.dataset == "online_controls":
            cache = Path("data/processed/phase4e")/(rid+".zip")
        with ZipFile(cache) as z:
            a = json.loads(z.read("analysis.json"))
            f = pd.read_csv(z.open("frames.csv"))
            m = pd.read_csv(z.open("landmarks.csv"))
        if row.status == "rejected":
            record = dict(video=rid, reason=row.reason, frames=len(f), multiple=int((f.poses_detected>1).sum()),
                          view=row.view, direction=row.direction)
            if row.view == "side" and row.direction in ("left","right"):
                points = np.full((len(f),33,2),np.nan)
                obs = m[m.observed_valid==1]
                points[obs.frame,obs.landmark_id] = obs[["processed_x_px","processed_y_px"]].values
                settings = a["temporal_metrics"]["configuration"]
                cfg = GaitConfig(**settings)
                t = f.timestamp_sec.values
                episodes, ground = _episodes(points,t,cfg,1 if row.direction=="right" else -1)
                failed = {}
                chains = _chains(episodes,t,ground,cfg,failed)
                record.update(episodes=len(episodes), chains=len(chains), **failed)
            failures.append(record)
            continue
        minimum = a["configuration"]["signals"]["min_visibility"]
        m = m.set_index(["frame","landmark"])
        for s in strides[strides.video_id==rid].itertuples():
            record = dict(video=rid, side=s.side, direction=row.direction, frame=s.contact_frame,
                          missing=pd.isna(s.elbow_angle_deg))
            for joint in ("shoulder","elbow","wrist"):
                p = m.loc[(s.contact_frame,s.side+"_"+joint)]
                reasons = []
                if p.visibility < minimum:
                    reasons.append("visibility")
                if p.presence < minimum:
                    reasons.append("presence")
                if not (0<=p.x_norm<=1 and 0<=p.y_norm<=1):
                    reasons.append("bounds")
                if p.jump_rejected:
                    reasons.append("jump")
                record[joint] = "valid" if p.observed_valid else "+".join(reasons) or "other"
            contacts.append(record)
    pd.DataFrame(failures).to_csv("reports/phase4f_rejections.csv", index=False)
    pd.DataFrame(contacts).to_csv("reports/phase4f_elbows.csv", index=False)


if __name__ == "__main__":
    main()
