"""Multi-block C3D reader and provenance-gated projection."""
import re

import numpy as np

from .reference import MarkerTrajectories, projected_reference


def parse_c3d(source):
    point = source["parameters"]["POINT"]
    blocks = sorted((k for k in point if re.fullmatch(r"LABELS\d*", k)), key=lambda k: int(k[6:] or 1))
    names = [str(n).strip() for key in blocks for n in point[key]["value"]]
    data = source["data"]["points"]
    if len(names) != data.shape[1] or len(set(names)) != len(names) or any(not n for n in names):
        raise ValueError("Ambiguous or incomplete C3D labels")
    rate = float(point["RATE"]["value"][0])
    if not np.isfinite(rate) or rate <= 0:
        raise ValueError("Invalid optical rate")
    residual = source["data"]["meta_points"]["residuals"][0]
    tracks = {}
    for i, name in enumerate(names):
        xyz = data[:3, i].T.copy()
        valid = np.isfinite(xyz).all(axis=1) & np.isfinite(residual[i]) & (residual[i] >= 0)
        xyz[~valid] = np.nan
        tracks[name] = xyz
    start = int(source["header"]["points"]["first_frame"])
    trajectory = MarkerTrajectories((start + np.arange(data.shape[2]))/rate, tracks, str(point["UNITS"]["value"][0]), rate)
    events = source["parameters"].get("EVENT", {})
    summary = dict(labels=names, label_blocks=blocks, frames=data.shape[2], rate_hz=rate,
                   units=trajectory.units, ezc3d_first_frame=start,
                   ezc3d_last_frame=int(source["header"]["points"]["last_frame"]),
                   time_convention="ezc3d zero-based frame index / rate; video synchronization unverified",
                   events={k: np.asarray(v["value"]).tolist() for k,v in events.items() if "value" in v},
                   valid_samples={k:int(np.isfinite(v).all(axis=1).sum()) for k,v in tracks.items()},
                   parameter_groups=list(source["parameters"]))
    return trajectory, summary


def validate_config(c, width, height, participant, trial, camera):
    if not c or not c.get("verified"):
        raise ValueError("Calibration and synchronization unverified")
    for key in ("calibration_source", "alignment_reference", "marker_mapping_reference", "coordinate_system"):
        if not c.get(key):
            raise ValueError("Missing provenance " + key)
    if [c.get(k) for k in ("participant_id","trial_id","camera_id","width","height")] != [participant,trial,camera,width,height]:
        raise ValueError("Configuration identity mismatch")
    k, t, d = (np.asarray(c[n],float) for n in ("intrinsic","world_to_camera","distortion"))
    if k.shape!=(3,3) or t.shape!=(4,4) or d.size not in (4,5,8,12,14):
        raise ValueError("Invalid calibration shape")
    if not all(np.isfinite(x).all() for x in (k,t,d)) or min(k[0,0],k[1,1])<=0:
        raise ValueError("Invalid calibration numbers")
    if not np.allclose(k[2],[0,0,1]) or not np.allclose(t[3],[0,0,0,1]):
        raise ValueError("Invalid homogeneous geometry")
    r=t[:3,:3]
    if not np.allclose(r.T@r,np.eye(3),atol=1e-5) or not np.isclose(np.linalg.det(r),1,atol=1e-5):
        raise ValueError("Invalid rotation")
    if c.get("view")!="side" or c.get("facing") not in ("left","right"):
        raise ValueError("Verified side view required")
    return dict(intrinsic=k,world_to_camera=t,distortion=d)


def project(trajectory, config, times, width, height, participant, trial, camera):
    calibration=validate_config(config,width,height,participant,trial,camera)
    if trajectory.units != config["reference_units"]:
        raise ValueError("Reference units mismatch")
    return projected_reference(trajectory,calibration,config,np.asarray(times),config["view"],config["facing"])
