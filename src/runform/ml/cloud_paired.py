"""Resumable CPU pilot and serial batch with durable, hashed outputs."""
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from runform.pose.acquisition import VideoClock
from runform.pose.biomechanics import extract_features
from runform.pose.detector import MediaPipePoseDetector
from runform.pose.signals import INDEX, SignalConfig

from .cloud_access import acquire
from .paired_reference import parse_c3d, project
from .reference import error_stats

VERSION = "paired-1"
METRICS = [f"{s}_{m}_angle" for s in ("left","right") for m in ("knee","hip","elbow")] + ["forward_lean"]


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def saved(folder, signature):
    marker=folder/"complete.json"
    try:
        record=json.loads(marker.read_bytes())
        return record["signature"]==signature and all(sha(folder/name)==digest for name,digest in record["outputs"].items())
    except (OSError, ValueError, KeyError):
        return False


def inspect_pair(video, reference, folder, pair, config=None, samples=20):
    import ezc3d

    trajectory, optical = parse_c3d(ezc3d.c3d(str(reference)))
    cap=cv2.VideoCapture(str(video))
    detector=MediaPipePoseDetector(static_image_mode=True,smooth_landmarks=False)
    frames, landmarks, times, geometry = [], [], [], []
    total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    clock=VideoClock(cap.get(cv2.CAP_PROP_FPS))
    chosen=set(np.linspace(0,max(0,total-1), min(samples,total),dtype=int))
    try:
        index=0
        while True:
            ok,image=cap.read()
            if not ok:
                break
            timestamp=clock.timestamp(cap.get(cv2.CAP_PROP_POS_MSEC))
            times.append(dict(frame_id=index,timestamp_s=timestamp))
            if index in chosen:
                h,w=image.shape[:2]
                gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
                pose=detector.detect(image)
                points=np.full((1,len(INDEX),2),np.nan)
                for name,p in (pose.landmarks.items() if pose else []):
                    valid=bool(np.isfinite([p.x,p.y,p.visibility]).all() and p.visibility>=.5
                               and (p.presence is None or p.presence>=.5) and 0<=p.x<1 and 0<=p.y<1)
                    landmarks.append(dict(frame_id=index,landmark=name,x=p.x,y=p.y,
                                          visibility=p.visibility,presence=p.presence,valid=valid))
                    if valid:
                        points[0,INDEX[name]]=[p.x*w,p.y*h]
                # Geometry can be inspected without assigning a verified sagittal interpretation.
                values,_=extract_features(points,"side",config["facing"] if config else "unknown",SignalConfig())
                row=dict(frame_id=index,timestamp_s=timestamp,width=w,height=h,pose_detected=bool(pose),
                         pose_visibility=float(np.isfinite(points).all(axis=2).mean()),
                         brightness=float(gray.mean()),contrast=float(gray.std()),
                         blur=float(cv2.Laplacian(gray,cv2.CV_64F).var()))
                frames.append(row)
                geometry.append({k:float(values[k][0]) for k in METRICS})
            index+=1
    finally:
        cap.release()
        detector.close()
    if not frames:
        raise ValueError("No decoded sample frames")
    if config and clock.fallback_frames:
        raise ValueError("Alignment requires observed presentation timestamps")
    refs={}
    if config:
        refs=project(trajectory,config,[f["timestamp_s"] for f in frames],frames[0]["width"],frames[0]["height"],
                     pair["participant_id"],pair["trial_id"],pair["camera_id"])
    rows=[]
    for i, (frame, estimates) in enumerate(zip(frames,geometry)):
        for metric in METRICS:
            estimated=estimates[metric]
            ref=float(refs[metric][i]) if metric in refs else float("nan")
            valid=bool(config and np.isfinite([estimated,ref]).all())
            rows.append(dict(source_dataset="10.26181/33383809.v2",
                **{k:pair[k] for k in ("participant_id","trial_id","camera_id")},**frame,
                camera_view=config["view"] if config else "unverified",metric=metric,
                side=metric.split("_")[0] if metric!="forward_lean" else "midline",
                estimated_angle_deg=estimated,reference_angle_deg=ref,
                absolute_angular_error_deg=abs(estimated-ref) if valid else None,
                estimate_valid=bool(np.isfinite(estimated)),reference_valid=bool(np.isfinite(ref)),
                alignment_valid=bool(config),measurement_valid=valid,partition="unassigned",
                rejection_reason="" if valid else ("missing_joint" if config else "projection_and_sync_unverified")))
    df=pd.DataFrame(rows)
    summary=[]
    for metric, group in df.groupby("metric"):
        valid=group[group.measurement_valid]
        summary.append(dict(metric=metric,scheduled=len(group),detection_coverage=float(group.pose_detected.mean()),
                            reference_coverage=float(group.reference_valid.mean()),
                            **error_stats((valid.estimated_angle_deg-valid.reference_angle_deg).to_numpy())))
    df.to_csv(folder/"measurements.csv",index=False)
    pd.DataFrame(landmarks).to_csv(folder/"landmarks.csv",index=False)
    pd.DataFrame(times).to_csv(folder/"timestamps.csv",index=False)
    pd.DataFrame(summary).to_csv(folder/"summary.csv",index=False)
    detail=dict(optical=optical,video=dict(decoded_frames=len(times),sampled_frames=len(frames),
                nominal_fps=clock.reported_fps,fallback_timestamps=clock.fallback_frames,
                width=frames[0]["width"],height=frames[0]["height"],last_timestamp_s=times[-1]["timestamp_s"]),
                model=detector.model_information,video_sha256=sha(video),c3d_sha256=sha(reference),
                alignment_valid=bool(config),configuration=config)
    (folder/"inspection.json").write_text(json.dumps(detail,indent=2),encoding="utf8")


def run(pairs, output, configs=None, graph=None, mode="pilot", participant_limit=2,
        trial_limit=2, camera="A1", dry_run=True, samples=20, enable_full=False):
    if mode not in ("pilot","small","full") or not 1<=samples<=500:
        raise ValueError("Invalid execution configuration")
    configs=configs or {}
    selected=[p for p in pairs if p["match_status"]=="candidate" and p["camera_id"]==camera]
    if mode=="pilot":
        selected=[p for p in selected if p["participant_id"]=="P01" and p["trial_id"]=="RUN_01"][:1]
    elif mode=="small":
        people=sorted({p["participant_id"] for p in selected})[:participant_limit]
        selected=[p for p in selected if p["participant_id"] in people]
        selected=[p for p in selected if p["trial_id"] in sorted({x["trial_id"] for x in selected if x["participant_id"]==p["participant_id"]})[:trial_limit]]
    if mode=="full" and not enable_full:
        raise ValueError("Full batch requires enable_full=True")
    output=Path(output)
    output.mkdir(parents=True,exist_ok=True)
    volume=sum(p["video_size"]+p["c3d_size"] for p in selected)
    print("Selected pairs",len(selected),"transfer bytes",volume,"peak source bytes",
          max((p["video_size"]+p["c3d_size"] for p in selected),default=0))
    outcomes=[]
    for pair in selected:
        key="_".join(pair[k] for k in ("participant_id","trial_id","camera_id"))
        config=configs.get(key)
        signature=hashlib.sha256(json.dumps([VERSION,pair,config,samples],sort_keys=True).encode()).hexdigest()
        folder=output/key
        if dry_run:
            outcomes.append(dict(pair=key,status="planned"))
            continue
        if mode!="pilot":
            pilot=output/"P01_RUN_01_A1"/"inspection.json"
            marker=output/"P01_RUN_01_A1"/"complete.json"
            if not marker.exists() or not pilot.exists() or not saved(pilot.parent,json.loads(marker.read_bytes())["signature"]) or not json.loads(pilot.read_bytes())["alignment_valid"] or not config:
                raise ValueError("Batch requires a completed aligned pilot and per-pair calibration")
        if saved(folder,signature):
            outcomes.append(dict(pair=key,status="verified_resume"))
            continue
        folder.mkdir(parents=True,exist_ok=True)
        try:
            temp = tempfile.mkdtemp(prefix="runform-pair-")
            video,reference=Path(temp)/"video.mp4",Path(temp)/"reference.c3d"
            acquire(pair["video"],video,graph)
            acquire(pair["reference"],reference,graph)
            inspect_pair(video,reference,folder,pair,config,samples)
            names=["measurements.csv","landmarks.csv","timestamps.csv","summary.csv","inspection.json"]
            marker=dict(signature=signature,outputs={n:sha(folder/n) for n in names})
            pending=folder/"complete.pending"
            pending.write_text(json.dumps(marker),encoding="utf8")
            pending.replace(folder/"complete.json")
            if not saved(folder,signature):
                raise ValueError("Output verification failed")
            shutil.rmtree(temp)
            outcomes.append(dict(pair=key,status="completed"))
        except Exception as exc:
            outcomes.append(dict(pair=key,status="failed",error_type=type(exc).__name__))
        pd.DataFrame(outcomes).to_csv(output/"batch_status.csv",index=False)
    return outcomes
