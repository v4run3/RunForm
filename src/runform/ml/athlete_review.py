"""Offline quality checks on a single fixed AthletePose3D recording."""
import json
from zipfile import ZipFile

import cv2
import numpy as np
import pandas as pd

from .athletepose import ROOT, agreement, joints, project


def read(name):
    return json.loads((ROOT/name).read_bytes())


def inspect(prefix, refresh=False):
    from runform.pose.service import analyze_pose_video_file
    meta = read(prefix+".json")
    camera = read("cam.json")[meta["cam"]]
    rig = read("rig.json")
    def array(suffix):
        return np.load(ROOT/(prefix+suffix+".npy"),allow_pickle=False)
    raw, coco, h36 = array(""), array("_coco"), array("_h36m")
    labels = meta["keypoint_name"]
    xyz = joints(raw,labels,rig["COCO_RM"])
    skeleton = joints(raw,labels,rig["Human3.6M_RM"])
    width, height = meta["video_width"], meta["video_height"]
    rotate = meta["rotation_ccw_90"]
    original = project(xyz,camera,rotate=False,width=width,undistort=True)
    pinhole = project(xyz,camera,rotate=False,width=width)
    pixels = project(xyz,camera,rotate=rotate,width=width,undistort=True)
    geometry = bool(np.allclose(original,coco,atol=1e-7,rtol=0,equal_nan=True)
                    and np.allclose(skeleton,h36,atol=1e-6,rtol=0))
    path = ROOT/(prefix+".mp4")
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    orientation = cap.get(cv2.CAP_PROP_ORIENTATION_META)
    pts = []
    previews = []
    while True:
        ok, image = cap.read()
        if not ok:
            break
        i = len(pts)
        pts.append(cap.get(cv2.CAP_PROP_POS_MSEC)/1000)
        h,w = image.shape[:2]
        if (w,h) != ((height,width) if rotate else (width,height)):
            raise ValueError("Unexpected geometry")
        if i in (0,33,66,99,132):
            for a,b in [(5,6),(5,11),(6,12),(11,12),(11,13),(13,15),(12,14),(14,16),(5,7),(7,9),(6,8),(8,10)]:
                pair = pixels[i,[a,b]]
                if np.isfinite(pair).all():
                    cv2.line(image,tuple(pair[0].astype(int)),tuple(pair[1].astype(int)),(0,220,255),2)
            for x,y in pixels[i,5:]:
                if np.isfinite([x,y]).all():
                    cv2.circle(image,(int(x),int(y)),5,(255,100,0),-1)
            cv2.putText(image,f"{i} / {pts[-1]:.4f}s",(10,40),0,1,(0,220,255),2)
            name = f"{prefix}_overlay_{i:03}.jpg"
            if not cv2.imwrite(str(ROOT/name),image):
                raise OSError(name)
            previews.append(cv2.resize(image,(round(320*w/h),320)))
    cap.release()
    if not cv2.imwrite(str(ROOT/(prefix+"_preview.jpg")),np.hstack(previews)):
        raise OSError("Preview write failed")
    archive = ROOT/(prefix+".zip")
    if refresh or not archive.exists():
        analyze_pose_video_file(path,export_path=archive)
    with ZipFile(archive) as z:
        report = json.loads(z.read("analysis.json"))
        frames = pd.read_csv(z.open("frames.csv"))
    count_ok = len(pts)==len(raw)==len(coco)==len(h36)==meta["source_end_frame"]-meta["source_start_frame"]+1
    clock = bool(count_ok and fps==meta["fps"] and np.allclose(pts,np.arange(len(pts))/fps,atol=1e-5)
                 and np.allclose(frames.timestamp_sec,pts,atol=1e-6))
    profile = report["camera_view"]["value"]=="side"
    masks = np.isfinite(pixels).all(axis=-1) & (pixels[:,:,0]>=0) & (pixels[:,:,0]<w) & (pixels[:,:,1]>=0) & (pixels[:,:,1]<h)
    result = {}
    detail = pd.DataFrame(dict(frame=np.arange(len(pts)),pts=pts,source_index_candidate=np.arange(len(pts))+meta["source_start_frame"],
                               pose_count=frames.poses_detected))
    for metric,idx in [("left_knee_flexion",[11,13,15]),("right_knee_flexion",[12,14,16]),("forward_lean",[5,6,11,12])]:
        xy = pixels[:,idx]
        valid = masks[:,idx].all(axis=1)
        if len(idx)==3:
            u,v = xy[:,0]-xy[:,1],xy[:,2]-xy[:,1]
            denom = np.linalg.norm(u,axis=1)*np.linalg.norm(v,axis=1)
            valid &= denom>0
            ref = 180-np.degrees(np.arccos(np.clip((u*v).sum(axis=1)/np.where(valid,denom,1),-1,1)))
        else:
            torso = xy[:,:2].mean(axis=1)-xy[:,2:].mean(axis=1)
            valid &= torso[:,1]<0
            ref = np.degrees(np.arctan2(torso[:,0],-torso[:,1]))
        pred = frames[metric].to_numpy(float)
        detail[metric+"_projected"+("_image_right" if len(idx)==4 else "")] = np.where(valid,ref,np.nan)
        detail[metric+"_estimate"] = pred
        detail[metric+"_in_bounds"] = valid
        reasons = ["landmark_equivalence_unverified","exported_clock_mapping_unconfirmed"]
        if not profile:
            reasons.append("non_profile")
        if not geometry:
            reasons.append("projection_mismatch")
        if len(idx)==4 and report["running_direction"]["value"]=="unknown":
            reasons.append("unknown_facing")
        detail[metric+"_exclusion"] = "|".join(reasons)
        result[metric] = dict(projected_valid=int(valid.sum()), estimates=int(np.isfinite(pred).sum()), exclusions=reasons,
                              **agreement(pred,ref,valid,timing=False,geometry=geometry,anatomy=False,profile=profile))
    detail.to_csv(ROOT/(prefix+"_measurements.csv"),index=False)
    return dict(camera=meta["cam"],subject="S3",frames=len(pts),fps=fps,dimensions=[w,h],rotation_tag=orientation,
                rotated=rotate,first=pts[0],last=pts[-1],clock_consistent=clock,
                source_range=[meta["source_start_frame"],meta["source_end_frame"]],
                arrays=[dict(shape=list(x.shape),dtype=str(x.dtype),invalid=int((~np.isfinite(x)).sum()),
                             zeros=int((x==0).all(axis=-1).sum())) for x in (raw,coco,h36)],
                geometry_matches=geometry, max_px=float(np.nanmax(abs(original-coco))),
                pinhole_max_px=float(np.nanmax(abs(pinhole-coco))), max_h36=float(np.max(abs(skeleton-h36))),
                pose_frames=int((frames.poses_detected>0).sum()),profile_votes=report["camera_view"]["frame_votes"],
                view=report["camera_view"]["value"],direction=report["running_direction"]["value"],
                smoothing_hz=report["processing_summary"]["effective_cutoff_hz"],metrics=result)
