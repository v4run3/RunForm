"""Validated landmark trajectories and camera geometry for offline analysis."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, sosfiltfilt

from .landmarks import POSE_LANDMARK_NAMES, PoseLandmark, PoseResult

INDEX = {name: index for index, name in enumerate(POSE_LANDMARK_NAMES)}
TORSO = [INDEX[name] for name in ("left_shoulder", "right_shoulder", "left_hip", "right_hip")]
VIEWS = {"side", "front", "rear", "oblique", "unknown"}


@dataclass(frozen=True)
class SignalConfig:
    min_visibility: float = 0.5
    max_gap_sec: float = 0.075
    cutoff_hz: float = 6.0
    min_segment_px: float = 2.0
    jump_torso_lengths: float = 0.55
    jump_torso_lengths_per_sec: float = 6.0
    side_width_ratio: float = 0.34
    frontal_width_ratio: float = 0.57
    view_consensus: float = 0.70
    high_coverage: float = 0.8
    min_samples: int = 5


def pack_pose(pose: PoseResult | None) -> np.ndarray:
    row = np.full((len(INDEX), 8), np.nan, dtype=np.float32)
    if pose is None:
        return row
    for name, point in pose.landmarks.items():
        row[INDEX[name], :5] = (point.x, point.y, point.z, point.visibility, point.presence)
    if pose.world_landmarks:
        row[:len(pose.world_landmarks), 5:] = pose.world_landmarks
    return row


def observed_mask(raw, minimum):
    xy = raw[..., :2]
    visibility = raw[..., 3]
    presence = raw[..., 4]
    return (
        np.isfinite(xy).all(axis=-1) & ((xy >= 0) & (xy < 1)).all(axis=-1)
        & (visibility >= minimum) & (visibility <= 1)
        & (np.isnan(presence) | ((presence >= minimum) & (presence <= 1)))
    )


def runs(mask):
    """Return half-open intervals covering contiguous true samples."""
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return zip(edges[::2], edges[1::2])


def validate_trajectory(raw, dimensions, timestamps, people, cfg):
    pixels = raw[..., :2] * dimensions[:, None, :]
    observed = observed_mask(raw, cfg.min_visibility)
    observed[people > 1] = False
    lengths = np.full(len(pixels), np.nan)
    for shoulder, hip in ((TORSO[0], TORSO[2]), (TORSO[1], TORSO[3])):
        valid = observed[:, shoulder] & observed[:, hip] & ~np.isfinite(lengths)
        lengths[valid] = np.linalg.norm(pixels[valid, shoulder] - pixels[valid, hip], axis=1)
    typical = np.median(lengths[np.isfinite(lengths)]) if np.isfinite(lengths).any() else 0
    if typical <= cfg.min_segment_px:
        return pixels, observed, np.zeros_like(observed)

    dt = np.diff(timestamps)
    allowed = typical * (cfg.jump_torso_lengths + cfg.jump_torso_lengths_per_sec * dt)
    # Reject isolated one-frame out-and-back jumps. Estimate each jump in image space
    # so brief occlusion of one hip does not move the reference for the entire body.
    jumps = np.linalg.norm(np.diff(pixels, axis=0), axis=2) > allowed[:, None]
    bridge = np.linalg.norm(pixels[2:] - pixels[:-2], axis=2) <= (
        allowed[1:] + allowed[:-1]
    )[:, None] / 2
    rejected = np.zeros_like(observed)
    rejected[1:-1] = (
        jumps[:-1] & jumps[1:] & bridge & observed[:-2] & observed[1:-1] & observed[2:]
    )
    # Compare the same hips on both frames. Switching the visible side can move
    # the reference point without any corresponding movement by the runner.
    hips = TORSO[2:]
    shared = observed[:-1, hips] & observed[1:, hips]
    hip_displacements = np.diff(pixels[:, hips], axis=0)
    shared_count = shared.sum(axis=1)
    displacement = np.where(shared[..., None], hip_displacements, 0).sum(axis=1)
    switches = (shared_count > 0) & (np.linalg.norm(displacement, axis=1) > 2 * allowed * shared_count)
    rejected[1:][switches] = True
    return pixels, observed & ~rejected, rejected


def frontal_torso_conflicts(pixels, observed, cfg):
    """Find contradictory torso geometry in a confirmed front or rear view."""
    ls, rs, lh, rh = (pixels[:, index] for index in TORSO)
    shoulders = ls[:, 0] - rs[:, 0]
    hips = lh[:, 0] - rh[:, 0]
    clear = observed[:, TORSO].all(axis=1) & (np.abs(shoulders) > cfg.min_segment_px) & (np.abs(hips) > cfg.min_segment_px)
    aligned_right = clear & (shoulders > 0) & (hips > 0)
    aligned_left = clear & (shoulders < 0) & (hips < 0)
    n_right, n_left = np.count_nonzero(aligned_right), np.count_nonzero(aligned_left)
    consistent = max(n_right, n_left)
    if consistent < max(cfg.min_samples, cfg.view_consensus * np.count_nonzero(clear)):
        return np.zeros(len(pixels), dtype=bool)

    # Use the clip's observed orientation so mirrored footage is supported too.
    expected_order = aligned_right if n_right > n_left else aligned_left
    torso_up = ls[:, 1] + rs[:, 1] < lh[:, 1] + rh[:, 1]
    return clear & (~expected_order | ~torso_up)


def smooth_trajectories(pixels, observed, timestamps, cfg, hard_breaks=None):
    processed = np.where(observed[..., None], pixels, np.nan)
    interpolated = np.zeros_like(observed)
    if len(timestamps) < 3:
        return processed, interpolated, None, 0
    dt = np.diff(timestamps)
    nominal_dt = float(np.median(dt))
    cutoff = min(cfg.cutoff_hz, 0.4 / nominal_dt)
    sos = butter(2, cutoff, fs=1 / nominal_dt, output="sos") if cutoff > 0 else None
    filtered_segments = 0
    gaps = np.flatnonzero(dt > max(2.5 * nominal_dt, cfg.max_gap_sec)) + 1
    barriers = np.flatnonzero(hard_breaks) if hard_breaks is not None else np.array([], dtype=int)
    edges = np.unique(np.r_[0, gaps, barriers, barriers + 1, len(dt) + 1])
    for first, stop in zip(edges[:-1], edges[1:]):
        t = timestamps[first:stop]
        for landmark in range(pixels.shape[1]):
            values = processed[first:stop, landmark]
            valid = observed[first:stop, landmark].copy()
            for start, end in runs(~valid):
                if start and end < len(t) and t[end] - t[start - 1] <= cfg.max_gap_sec:
                    weight = (t[start:end] - t[start - 1]) / (t[end] - t[start - 1])
                    values[start:end] = values[start - 1] + weight[:, None] * (values[end] - values[start - 1])
                    valid[start:end] = True
                    interpolated[first + start:first + end, landmark] = True
            if sos is None:
                continue
            for start, end in runs(valid):
                if end - start < 10:
                    continue
                segment_t = t[start:end]
                uniform_t = np.linspace(segment_t[0], segment_t[-1], end - start)
                uniform_dt = uniform_t[1] - uniform_t[0]
                segment_sos = butter(2, min(cutoff, 0.4 / uniform_dt), fs=1 / uniform_dt, output="sos")
                for dim in range(2):
                    segment = values[start:end, dim]
                    uniform = np.interp(uniform_t, segment_t, segment)
                    segment[:] = np.interp(segment_t, uniform_t, sosfiltfilt(segment_sos, uniform))
                filtered_segments += 1
    return processed, interpolated, cutoff if filtered_segments else None, filtered_segments


def assess_view(raw, pixels, valid, timestamps, override, direction_override, cfg):
    points = np.where(valid[..., None], pixels, np.nan)
    ls, rs, lh, rh = (points[:, i] for i in TORSO)
    torso = np.linalg.norm((ls + rs - lh - rh) / 2, axis=1)
    delta = (ls - rs + lh - rh) / 2
    width = (np.linalg.norm(ls - rs, axis=1) + np.linalg.norm(lh - rh, axis=1)) / 2
    ratio = np.divide(width, torso, out=np.full_like(width, np.nan), where=torso > cfg.min_segment_px)
    view = np.full(len(raw), "unknown", dtype="<U7")
    view[ratio <= cfg.side_width_ratio] = "side"
    view[(ratio > cfg.side_width_ratio) & (ratio < cfg.frontal_width_ratio)] = "oblique"
    broad = ratio >= cfg.frontal_width_ratio
    view[broad & (delta[:, 0] >= 0)] = "front"
    view[broad & (delta[:, 0] < 0)] = "rear"
    count = Counter(v for v in view if v != "unknown")
    evidence = sum(count.values())
    dominant, votes = count.most_common(1)[0] if evidence else ("unknown", 0)
    agreement = votes / evidence if evidence else 0
    segments = []
    broad_segments = []
    # Track broad-torso orientation across time even when it is only oblique.
    confident_width = (cfg.side_width_ratio + cfg.frontal_width_ratio) / 2
    orientation = np.where(ratio >= confident_width, np.sign(delta[:, 0]), 0)
    _, cuts = np.unique(timestamps.astype(np.int64), return_index=True)
    for lo, hi in zip(cuts, np.r_[cuts[1:], len(timestamps)]):
        votes_in_segment = Counter(v for v in view[lo:hi] if v != "unknown")
        if votes_in_segment:
            name, n = votes_in_segment.most_common(1)[0]
            if n >= max(cfg.min_samples, 0.6 * (hi - lo)) and n / sum(votes_in_segment.values()) >= cfg.view_consensus:
                broad_facing = orientation[lo:hi]
                if np.count_nonzero(broad_facing == 1) >= 0.7 * (hi - lo):
                    segments.append("toward")
                elif np.count_nonzero(broad_facing == -1) >= 0.7 * (hi - lo):
                    segments.append("away")
                elif name == "side":
                    segments.append("profile")
                if name in {"front", "rear", "side"}:
                    broad_segments.append(name)
    changes = {"toward", "away"}.issubset(segments) or (
        "side" in broad_segments and any(name in broad_segments for name in ("front", "rear"))
    )
    auto = dominant if agreement >= cfg.view_consensus and evidence >= max(cfg.min_samples, 0.2 * len(raw)) else "unknown"
    selected = "unknown" if changes else (override if override != "unknown" else auto)
    camera = {
        "value": str(selected), "automatic_value": str(auto),
        "source": "override" if override != "unknown" and not changes else "automatic",
        "confidence": agreement if evidence else None, "evidence_frames": evidence,
        "frame_votes": {str(key): int(value) for key, value in count.items()},
        "changed": changes,
    }
    direction = {"value": "unknown", "source": "automatic", "confidence": None}
    if selected == "side":
        nose = points[:, INDEX["nose"], 0]
        face = np.column_stack([points[:, INDEX[name], 0] for name in ("left_ear", "right_ear")])
        use_left = np.isfinite(face[:, 0])
        use_right = np.isfinite(face[:, 1])
        ears = np.where(use_left & use_right, (face[:, 0] + face[:, 1]) / 2, np.where(use_left, face[:, 0], face[:, 1]))
        # Face votes can still use the visible side when one shoulder or hip
        # is hidden and a bilateral torso length is unavailable.
        face_scale = torso.copy()
        for shoulder, hip in zip(TORSO[:2], TORSO[2:]):
            side_length = np.linalg.norm(points[:, shoulder] - points[:, hip], axis=1)
            missing = ~np.isfinite(face_scale) | (face_scale <= cfg.min_segment_px)
            face_scale[missing] = side_length[missing]
        offset = nose - ears
        face_votes = offset[(face_scale > cfg.min_segment_px) & (np.abs(offset) > 0.07 * face_scale)]
        if len(face_votes) >= cfg.min_samples:
            right = float(np.mean(face_votes > 0))
            certainty = max(right, 1 - right)
            direction["confidence"] = certainty
            if certainty >= 0.75:
                direction["value"] = "right" if right > 0.5 else "left"
        if direction_override != "unknown":
            direction.update(value=direction_override, source="override")
    return camera, direction


def overlay_pose(raw, observed, width, height):
    if not observed.any():
        return None
    return PoseResult(
        landmarks={
            name: PoseLandmark(name, float(raw[i, 0]), float(raw[i, 1]), visibility=float(raw[i, 3]))
            for name, i in INDEX.items() if observed[i]
        },
        image_width=width,
        image_height=height,
    )
