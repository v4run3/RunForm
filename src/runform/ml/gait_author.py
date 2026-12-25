"""Read author-shared gAIt time series and adapt RunForm pose exports."""
import csv
import re
from pathlib import Path

import numpy as np
from scipy.signal import savgol_filter

JOINTS = tuple(side+"_"+joint for joint in
               ("shoulder","elbow","wrist","hip","knee","ankle","heel","foot_index")
               for side in ("left","right"))
HEADER = tuple(f"{j}_{k}" for j in JOINTS for k in "xyzv")


def metadata(name):
    match = re.fullmatch(r"(SR|WS)-O([0-9])-F([0-9])-B([0-9])-S([0-9])-L([0-9])-([LR])-([0-9]{4})\.csv", name)
    if not match:
        raise ValueError("Unexpected gAIt filename")
    prefix, *scores, approach, suffix = match.groups()
    return dict(provenance=prefix, approach=approach, candidate_group=f"{prefix}-{suffix}",
                **dict(zip("O F B S L".split(), map(int,scores))))


def load_series(path):
    """Return T x 16 x 4 and blank line count. Keep missing cells in position."""
    rows = []
    blanks = 0
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        if tuple(next(reader, ())) != HEADER:
            raise ValueError("Expected the author's 64 ordered channels")
        for row in reader:
            if not row or (len(row)==1 and not row[0].strip()):
                blanks += 1
                continue
            if len(row) != len(HEADER):
                raise ValueError(f"Incorrect width at line {reader.line_num}")
            rows.append([float(x) if x.strip() else np.nan for x in row])
    if not rows:
        raise ValueError("Empty series")
    return np.array(rows).reshape(-1,16,4), blanks


def from_runform(landmarks, width, height):
    """Use raw image-normalized MediaPipe values without RunForm's smoothing."""
    data = landmarks[landmarks.landmark.isin(JOINTS)]
    columns = ["x_norm", "y_norm", "z_model", "visibility"]
    frames = np.arange(int(landmarks.frame.max())+1)
    points = np.stack([data.pivot(index="frame",columns="landmark",values=c)
                       .reindex(index=frames,columns=JOINTS).to_numpy(float) for c in columns],axis=-1)
    return points * [width,-height,1,1]


def spatial(raw, approach):
    if approach not in ("L","R") or raw.shape[1:] != (16,4) or not np.isfinite(raw).all():
        raise ValueError("Require complete coordinates and documented entry side")
    smooth = raw.copy()
    smooth[:,:,:3] = savgol_filter(raw[:,:,:3],9,3,axis=0)
    centered = smooth.copy()
    centered[:,:,:3] -= smooth[:,:,:3].mean(axis=1,keepdims=True)
    side = int(approach=="R")
    lengths = np.linalg.norm(centered[:,side,:2]-centered[:,side+6,:2],axis=1)
    if np.any(lengths <= 1e-8):
        raise ValueError("Degenerate torso")
    scaled = centered.copy()
    scaled[:,:,:2] *= 1000 / lengths[:,None,None]
    return smooth, centered, scaled


def temporal(scaled, approach, count):
    """Reconstruct a single candidate period. No wall-clock interpretation."""
    from lmfit.models import SineModel

    if approach not in ("L","R") or count < 2 or not np.isfinite(scaled).all():
        raise ValueError("Invalid temporal input")
    frames = np.arange(len(scaled))
    candidates = []
    for i in (12,13):
        y = savgol_filter(scaled[:,i,1],11,3)
        if np.ptp(y) < 1e-8:
            raise ValueError("Constant heel")
        y = (y-y.mean())/np.ptp(y)
        model = SineModel()
        fit = model.fit(y,model.guess(y,x=frames),x=frames)
        w = fit.best_values["frequency"]
        if not fit.success or w <= 0:
            raise ValueError("No usable period")
        period = 2*np.pi/w
        phase = np.pi/2 - fit.best_values["shift"]
        if fit.best_values["amplitude"] < 0:
            phase -= np.pi
        candidates.append(((phase/w)%period, period))
    selected = int(candidates[1][0] <= candidates[0][0])
    offset, period = candidates[selected]
    indices = np.rint(np.linspace(offset, offset+period,count)).astype(int)
    if indices[-1] >= len(scaled):
        raise ValueError("Insufficient full period")
    swapped = "LR"[selected] != approach
    result = scaled[indices].copy()
    if swapped:
        result = result[:,np.arange(16)^1]
    return result, indices, swapped
