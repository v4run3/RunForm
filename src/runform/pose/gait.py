"""Conservative, experimental gait estimates from side-view foot trajectories."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .biomechanics import statistics
from .signals import INDEX, TORSO, runs


@dataclass(frozen=True)
class GaitConfig:
    minimum_hz: float = 24.0
    ground_quantile: float = 0.94
    ground_window_sec: float = 1.6
    contact_band_torso: float = 0.065
    release_band_torso: float = 0.10
    min_step_sec: float = 0.19
    max_step_sec: float = 0.65
    min_stance_sec: float = 0.075
    max_stance_sec: float = 0.40
    min_forward_excursion_torso: float = 0.20
    max_unobserved_span_sec: float = 0.095
    max_flight_interval_sec: float = 0.22
    max_adjacent_step_ratio: float = 1.45
    min_flight_pairs: int = 2
    min_cycles_per_side: int = 2
    cycle_points: int = 101


def cadence_from_intervals(intervals):
    return 60 / float(np.mean(intervals)) if len(intervals) else None


def normalize_cycle(timestamps, values, points=101):
    if len(values) < 3 or not np.isfinite(values).all():
        return None
    phase = (timestamps - timestamps[0]) / (timestamps[-1] - timestamps[0])
    return np.interp(np.linspace(0, 1, points), phase, values)


def phase_comparison(curves, cfg):
    left, right = curves["left"], curves["right"]
    if min(len(left), len(right)) < cfg.min_cycles_per_side:
        return {
            "status": "unavailable",
            "unavailable_reason": "Requires at least two complete observed knee-flexion curves per side.",
        }
    left_mean, right_mean = np.mean(left, axis=0), np.mean(right, axis=0)
    return {
        "status": "available", "unit": "deg",
        "definition": "Left minus right where signed, using knee flexion aligned by ipsilateral initial contact.",
        "valid_cycles": {"left": len(left), "right": len(right)},
        "phase_percent": np.linspace(0, 100, cfg.cycle_points).tolist(),
        "left_mean": left_mean.tolist(), "right_mean": right_mean.tolist(),
        "left_sd": np.std(left, axis=0).tolist(), "right_sd": np.std(right, axis=0).tolist(),
        "peak_flexion_difference": float(np.mean(np.max(left, axis=1)) - np.mean(np.max(right, axis=1))),
        "range_of_motion_difference": float(np.mean(np.ptp(left, axis=1)) - np.mean(np.ptp(right, axis=1))),
        "waveform_rmse": float(np.sqrt(np.mean((left_mean - right_mean) ** 2))),
        "phase_differences": {
            str(p): float(left_mean[i] - right_mean[i])
            for p in (0, 25, 50, 75, 100) for i in [round(p * (len(left_mean) - 1) / 100)]
        },
    }


def _episodes(points, timestamps, cfg, direction):
    ls, rs, lh, rh = (points[:, i] for i in TORSO)
    length = np.linalg.norm((ls + rs - lh - rh) / 2, axis=1)
    lengths = length[np.isfinite(length)]
    if not lengths.size or np.median(lengths) <= 0:
        return [], None
    scale = float(np.median(lengths))
    feet = {}
    for side in ("left", "right"):
        heel, toe, ankle, hip = (points[:, INDEX[f"{side}_{name}"]]
                                 for name in ("heel", "foot_index", "ankle", "hip"))
        height = np.maximum(heel[:, 1], toe[:, 1])
        feet[side] = (height, direction * (ankle[:, 0] - hip[:, 0]), heel, toe)
    episodes = []
    clearances = {}
    ground_levels = {}
    dt = float(np.median(np.diff(timestamps)))
    for side, (height, fore_aft, heel, toe) in feet.items():
        ground = local_ground(timestamps, height, cfg)
        clearance = ground - height
        clearances[side] = clearance
        ground_levels[side] = float(np.median(ground[np.isfinite(ground)])) if np.isfinite(ground).any() else None
        valid = np.isfinite(height + fore_aft)
        # Core of a near-ground interval, expanded using a wider release band.
        core = valid & (clearance <= scale * cfg.contact_band_torso)
        fringe = valid & (clearance <= scale * cfg.release_band_torso)
        continuous = np.r_[True, np.diff(timestamps) <= 1.8 * dt]
        for start, end in runs(fringe & continuous):
            near = np.flatnonzero(core[start:end]) + start
            if not near.size or start == 0 or end == len(height):
                continue
            contact, toe_off = int(near[0]), int(end)
            if not (valid[start - 1] and valid[end] and continuous[start] and continuous[end]):
                continue
            stance = timestamps[toe_off] - timestamps[contact]
            sweep = (fore_aft[contact] - fore_aft[toe_off]) / scale
            if not (cfg.min_stance_sec <= stance <= cfg.max_stance_sec
                    and sweep >= cfg.min_forward_excursion_torso):
                continue
            episodes.append({
                "side": side, "contact_frame": contact, "toe_off_frame": toe_off,
                "contact_sec": float(timestamps[contact]), "toe_off_sec": float(timestamps[toe_off]),
                "stance_sec": float(stance), "foot_ahead_of_hip": float(fore_aft[contact] / scale),
                "heel_minus_forefoot_y_torso": float((heel[contact, 1] - toe[contact, 1]) / scale),
            })
    return sorted(episodes, key=lambda episode: episode["contact_sec"]), {
        "median_ground_y_px": ground_levels, "torso_scale_px": scale,
        "clearance_traces": clearances,
    }


def local_ground(timestamps, height, cfg):
    """Estimate a per-foot ground band at overlapping knots in presentation time."""
    interval = max(1, round(cfg.ground_window_sec / 4 / np.median(np.diff(timestamps))))
    knot_indices = np.unique(np.r_[np.arange(0, len(timestamps), interval), len(timestamps) - 1])
    knot_times = timestamps[knot_indices]
    levels = np.full(knot_times.shape, np.nan)
    for i, center in enumerate(knot_times):
        low, high = np.searchsorted(timestamps, [center - cfg.ground_window_sec / 2, center + cfg.ground_window_sec / 2])
        finite = height[low:high][np.isfinite(height[low:high])]
        if len(finite) >= max(5, 0.55 * (high - low)):
            levels[i] = np.quantile(finite, cfg.ground_quantile)
    ground = np.full(len(height), np.nan)
    for first, end in runs(np.isfinite(levels)):
        lo, hi = knot_indices[first], knot_indices[end - 1]
        ground[lo:hi + 1] = np.interp(timestamps[lo:hi + 1], knot_times[first:end], levels[first:end])
    return ground


def _has_observed_bounds(times, clearance, max_gap):
    observed_times = times[np.isfinite(clearance)]
    return (
        len(observed_times) >= 2 and np.isfinite(clearance[[0, -1]]).all()
        and np.all(np.diff(observed_times) <= max_gap)
    )


def _chains(episodes, timestamps, ground, cfg, diagnostics=None):
    """Require alternating intervals and independently visible flight between contacts."""
    if not episodes:
        return []
    chains = [[episodes[0]]]
    for prior, current in zip(episodes, episodes[1:]):
        step = current["contact_sec"] - prior["contact_sec"]
        first = prior["toe_off_frame"]
        last = current["contact_frame"]
        # A last sample may coincide with the next contact. Require at least one
        # earlier frame with both feet visibly above the wider release band.
        flight = np.arange(first, last)
        clear = np.ones(len(flight), dtype=bool)
        for clearance in ground["clearance_traces"].values():
            clear &= clearance[flight] > ground["torso_scale_px"] * cfg.release_band_torso
        span = slice(prior["contact_frame"], last + 1)
        time_span = timestamps[span]
        observed = all(
            _has_observed_bounds(time_span, clearance[span], cfg.max_unobserved_span_sec)
            for clearance in ground["clearance_traces"].values()
        )
        continuous = np.all(np.diff(timestamps[span]) <= 1.8 / cfg.minimum_hz)
        if len(chains[-1]) >= 2:
            previous_step = prior["contact_sec"] - chains[-1][-2]["contact_sec"]
            regular = max(previous_step, step) <= min(previous_step, step) * cfg.max_adjacent_step_ratio
        else:
            regular = True
        checks = {
            "alternation": prior["side"] != current["side"],
            "step_duration": cfg.min_step_sec <= step <= cfg.max_step_sec,
            "visible_flight": clear.any(), "foot_observations": observed,
            "sampling": continuous, "regularity": regular,
            "flight_duration": current["contact_sec"] - prior["toe_off_sec"] <= cfg.max_flight_interval_sec,
            "stance_duration": current["stance_sec"] < step and prior["stance_sec"] < step,
        }
        if diagnostics is not None:
            for name, passed in checks.items():
                diagnostics[name] = diagnostics.get(name, 0) + int(not passed)
        if all(checks.values()):
            chains[-1].append(current)
        else:
            chains.append([current])
    return [chain for chain in chains if len(chain) > cfg.min_flight_pairs]


def analyze_gait(points, timestamps, features, view, direction, cfg=None):
    cfg = cfg or GaitConfig()
    intervals = []
    cycles = []
    events = []
    curves = {"left": [], "right": []}
    evidence = {}
    reason = None
    if view != "side" or direction not in {"left", "right"}:
        reason = "Requires a stable side view and a known facing direction."
    elif len(timestamps) < 3 or 1 / np.median(np.diff(timestamps)) + 1e-6 < cfg.minimum_hz:
        reason = f"Requires at least {cfg.minimum_hz:g} effective frames per second."
    else:
        episodes, ground = _episodes(points, timestamps, cfg, 1 if direction == "right" else -1)
        failed = {}
        chains = _chains(episodes, timestamps, ground, cfg, failed)
        if ground:
            evidence = {key: value for key, value in ground.items() if key != "clearance_traces"}
        evidence.update(candidate_stance_episodes=len(episodes), accepted_sequences=len(chains),
                        failed_transition_checks=failed)
        for sequence, chain in enumerate(chains):
            for step_number, episode in enumerate(chain):
                side = episode["side"]
                for event, prefix in (("initial_contact", "contact"), ("toe_off", "toe_off")):
                    events.append({
                        "type": event, "side": side, "frame": episode[f"{prefix}_frame"],
                        "timestamp": episode[f"{prefix}_sec"], "sequence": sequence,
                        "status": "estimated",
                    })
                if step_number:
                    intervals.append({
                        "side": side,
                        "duration_sec": episode["contact_sec"] - chain[step_number - 1]["contact_sec"],
                    })
                if step_number + 2 >= len(chain):
                    continue
                end = chain[step_number + 2]
                start_frame, end_frame = episode["contact_frame"], end["contact_frame"]
                stride = end["contact_sec"] - episode["contact_sec"]
                contact_end = episode["toe_off_frame"]
                knee = features[f"{side}_knee_flexion"]
                sample = knee[start_frame:end_frame + 1]
                curve = normalize_cycle(timestamps[start_frame:end_frame + 1], sample, cfg.cycle_points)
                if curve is not None:
                    curves[side].append(curve)
                stance = episode["stance_sec"]
                elbow = features[f"{side}_elbow_angle"][start_frame:end_frame + 1]
                pelvis = features["pelvis_vertical"][start_frame:end_frame + 1]
                cycles.append({
                    **episode, "sequence": sequence, "end_frame": end_frame, "end_sec": end["contact_sec"],
                    "stride_sec": stride, "swing_sec": stride - stance, "stance_fraction": stance / stride,
                    "swing_fraction": 1 - stance / stride,
                    "knee_at_contact_deg": float(knee[start_frame]) if np.isfinite(knee[start_frame]) else None,
                    "knee_at_toe_off_deg": float(knee[contact_end]) if np.isfinite(knee[contact_end]) else None,
                    "knee_stance_deg": statistics(knee[start_frame:contact_end]),
                    "knee_swing_deg": statistics(knee[contact_end:end_frame]),
                    "knee_flexion_curve_deg": curve.tolist() if curve is not None else None,
                    "elbow_excursion_deg": float(np.ptp(elbow)) if np.isfinite(elbow).all() else None,
                    "vertical_hip_excursion_torso_lengths": float(np.ptp(pelvis)) if np.isfinite(pelvis).all() else None,
                })
        if not cycles:
            reason = "Alternating contact estimates with visible flight could not be established."
    step_times = [step["duration_sec"] for step in intervals]
    by_side = {
        side: statistics([s["duration_sec"] for s in intervals if s["side"] == side])
        for side in curves
    }
    timing = {
        "status": "estimated" if cycles else "unavailable",
        "unavailable_reason": reason, "valid_cycle_count": len(cycles),
        "cadence_spm": cadence_from_intervals(step_times), "step_sec": statistics(step_times),
        "step_by_side_sec": by_side,
        "step_left_minus_right_sec": by_side["left"]["mean"] - by_side["right"]["mean"] if all(by_side.values()) else None,
        "stride_sec": statistics([cycle["stride_sec"] for cycle in cycles]),
        "stance_sec": statistics([cycle["stance_sec"] for cycle in cycles]),
        "swing_sec": statistics([cycle["swing_sec"] for cycle in cycles]),
        "stance_fraction": statistics([cycle["stance_fraction"] for cycle in cycles]),
        "swing_fraction": statistics([cycle["swing_fraction"] for cycle in cycles]),
        "foot_ahead_of_hip_torso_lengths": statistics([cycle["foot_ahead_of_hip"] for cycle in cycles]),
        "vertical_hip_excursion_torso_lengths": statistics([cycle["vertical_hip_excursion_torso_lengths"] for cycle in cycles]),
        "elbow_excursion_by_side_deg": {
            side: statistics([cycle["elbow_excursion_deg"] for cycle in cycles if cycle["side"] == side])
            for side in curves
        },
        "timing_by_side": {
            side: {key: statistics([cycle[key] for cycle in cycles if cycle["side"] == side])
                   for key in ("stride_sec", "stance_sec", "swing_sec", "stance_fraction", "swing_fraction")}
            for side in curves
        },
        "stride_length": {"status": "unavailable", "unavailable_reason": "Requires spatial calibration."},
        "running_speed": {"status": "unavailable", "unavailable_reason": "Requires spatial calibration."},
        "foot_strike": {
            "status": "unavailable", "value": "unknown",
            "unavailable_reason": "Projected heel and forefoot heights do not establish which part of the foot touches first.",
        },
        "evidence": evidence, "configuration": asdict(cfg),
    }
    comparison = phase_comparison(curves, cfg)
    waveforms = {
        "phase_percent": np.linspace(0, 100, cfg.cycle_points).tolist(),
        **{side: np.mean(values, axis=0).tolist() if values else None for side, values in curves.items()},
    }
    return timing, cycles, events, comparison, waveforms
