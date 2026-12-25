"""Reusable services for MediaPipe running-form analysis in API and CLI code."""

from __future__ import annotations

import base64
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from runform.ml.features import clip_features
from runform.ml.inference import assess_ml
from runform.ml.motion import motion_assessment

from .acquisition import VIDEO_EXTENSIONS, ImageQualityConfig, assess_frame, prepare_frame
from .biomechanics import extract_features, summarize_features
from .detector import MediaPipePoseDetector
from .drawing import draw_pose_overlay
from .encoding import ensure_supported_input_video
from .gait import GaitConfig, analyze_gait
from .landmarks import POSE_LANDMARK_NAMES
from .metrics import (
    FrameMetrics,
    RunningFormMetrics,
    RunningFormSummary,
    analyze_frame_metrics,
    summarize_frame_metrics,
    write_metrics_csv,
)
from .offline import extract_clip, render_overlay
from .phase4b import live_review
from .quality import AngleQualityConfig, ReliabilityConfig
from .reporting import (
    finite_number,
    observations_for,
    plot_samples,
    posture_review_for,
    write_export,
)
from .signals import (
    TORSO,
    VIEWS,
    SignalConfig,
    assess_view,
    frontal_torso_conflicts,
    smooth_trajectories,
    validate_trajectory,
)
from .temporal_analysis import (
    TemporalAnalysisResult,
    analyze_temporal_movement,
)


@dataclass
class PoseVideoAnalysisResult:
    """Paths and summary returned after analyzing a video."""

    frames: list[FrameMetrics]
    summary: RunningFormSummary
    output_path: Path | None
    csv_path: Path | None
    fps: float | None
    width: int
    height: int
    temporal_analysis: TemporalAnalysisResult | None = None
    temporal_csv_path: Path | None = None
    quality_info: dict[str, object] | None = None
    report: dict | None = None


def summary_to_dict(summary: RunningFormSummary) -> dict[str, object]:
    """Convert a summary dataclass into an API-friendly dictionary."""
    return {
        "frames_processed": summary.frames_processed,
        "pose_detected_frames": summary.pose_detected_frames,
        "detection_rate": round(summary.detection_rate, 4),
        "average_left_knee_angle": _round_or_none(summary.average_left_knee_angle),
        "average_right_knee_angle": _round_or_none(summary.average_right_knee_angle),
        "average_left_hip_angle": _round_or_none(summary.average_left_hip_angle),
        "average_right_hip_angle": _round_or_none(summary.average_right_hip_angle),
        "average_trunk_lean": _round_or_none(summary.average_trunk_lean),
        "average_knee_asymmetry": _round_or_none(summary.average_knee_asymmetry),
        "observations": summary.observations or [],
    }


def frame_metrics_to_dict(frame: FrameMetrics) -> dict[str, object]:
    """Convert one frame metrics object into an API-friendly dictionary."""
    return {
        "frame": frame.frame,
        "timestamp": frame.timestamp,
        "pose_detected": frame.pose_detected,
        "pose_confidence": frame.pose_confidence,
        **frame.metrics.as_dict(),
    }


def _round_or_none(value: float | None) -> float | None:
    if value is None:
        return None
    finite = finite_number(float(value))
    return round(finite, 1) if finite is not None else None


def analyze_pose_frame_image(
    frame: np.ndarray,
    frame_index: int = 0,
    min_detection_confidence: float = 0.5,
    min_tracking_confidence: float = 0.5,
    min_landmark_visibility: float = 0.3,
    filter_implausible: bool = True,
    quality_config: AngleQualityConfig | None = None,
    enhancement_filter: str = "none",
    enhancement_strength: float = 1.0,
    enhancement_strengths: dict[str, float] | None = None,
) -> tuple[FrameMetrics, np.ndarray]:
    """Analyze one BGR frame and return metrics plus annotated image."""
    detector = MediaPipePoseDetector(
        min_detection_confidence=min_detection_confidence,
        min_tracking_confidence=min_tracking_confidence,
    )
    try:
        proc_frame = frame
        if enhancement_filter and enhancement_filter != "none":
            config = ImageQualityConfig()
            proc_frame, _ = prepare_frame(
                frame, assess_frame(frame, config), enhancement_filter.split(","),
                enhancement_strength, enhancement_strengths or {}, config,
            )

        result = detector.detect(proc_frame)
        metrics = analyze_frame_metrics(
            frame_index=frame_index,
            timestamp=time.time(),
            result=result,
            min_visibility=min_landmark_visibility,
            filter_implausible=filter_implausible,
            quality_config=quality_config,
        )
        annotated = draw_pose_overlay(
            frame,
            result,
            metrics=metrics.metrics,
            min_visibility=min_landmark_visibility,
        )
        return metrics, annotated
    finally:
        detector.close()


def encode_frame_as_data_url(frame: np.ndarray, quality: int = 80) -> str:
    """Encode a BGR frame as a browser-friendly JPEG data URL."""
    ok, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(buffer).decode("utf-8")


def analyze_pose_video_file(
    input_path: str | Path,
    output_path: str | Path | None = None,
    csv_path: str | Path | None = None,
    temporal_csv_path: str | Path | None = None,
    window_sec: float = 2.0,
    step_sec: float | None = None,
    smooth_window: int = 1,
    min_detection_confidence: float = 0.5,
    min_tracking_confidence: float = 0.5,
    min_landmark_visibility: float = 0.5,
    max_frames: int = 0,
    camera_view: str = "unknown",
    filter_implausible: bool = True,
    quality_config: AngleQualityConfig | None = None,
    reliability_config: ReliabilityConfig | None = None,
    enhancement_filter: str = "none",
    enhancement_strength: float = 1.0,
    enhancement_strengths: dict[str, float] | None = None,
    *,
    facing_direction: str = "unknown",
    export_path: str | Path | None = None,
    signal_config: SignalConfig | None = None,
    image_config: ImageQualityConfig | None = None,
    gait_config: GaitConfig | None = None,
    model_path: str | Path | None = None,
    model_complexity: int = 1,
    progress=None,
    analysis_id: str | None = None,
) -> PoseVideoAnalysisResult:
    """Decode once for inference and again for optional skeleton rendering."""
    started = time.perf_counter()
    notify = progress or (lambda *_: None)
    notify("validating_video", None, None)
    input_path = Path(input_path)
    if not input_path.is_file() or input_path.stat().st_size == 0:
        raise ValueError("The video file is missing or empty.")
    if input_path.suffix.lower() not in VIDEO_EXTENSIONS:
        raise ValueError("Unsupported video extension. Use MP4, MOV, WebM, AVI, M4V or MKV.")
    if camera_view == "auto":
        camera_view = "unknown"
    if camera_view not in VIEWS or facing_direction not in {"unknown", "left", "right"}:
        raise ValueError("Invalid camera view or facing direction.")
    cfg = signal_config or SignalConfig(
        min_visibility=min_landmark_visibility,
        min_segment_px=quality_config.min_segment_length_px if quality_config else 2.0,
    )
    image_cfg = image_config or ImageQualityConfig()
    filters = [name.strip().lower() for name in enhancement_filter.split(",") if name.strip()]
    if set(filters) - {"none", "off", "auto", "unblur", "low_light", "contrast", "denoise"}:
        raise ValueError("Unknown enhancement filter.")
    filters = [name for name in filters if name not in {"none", "off"}]
    strengths = enhancement_strengths or {}
    for value in (enhancement_strength, *strengths.values()):
        if not isinstance(value, (int, float)) or not 0.1 <= value <= 2.5:
            raise ValueError("Enhancement intensity must be between 0.1 and 2.5.")
    settings = {
        "min_detection_confidence": min_detection_confidence,
        "min_tracking_confidence": min_tracking_confidence,
        "model_path": model_path, "model_complexity": model_complexity,
    }
    usable_input, temporary = ensure_supported_input_video(input_path)
    try:
        clip = extract_clip(usable_input, image_cfg, settings, filters, enhancement_strength, strengths,
                            max_frames, notify)
        extracted = time.perf_counter()
        if temporary:
            clip.warnings.append("The source was transcoded for decoding. Measurements use the converted presentation times.")
        notify("processing_landmarks", None, None)
        t, raw, people = clip.timestamps, clip.raw, clip.people
        total = len(t)
        width, height = (int(value) for value in clip.dimensions[0])
        pixels, observed, rejected = validate_trajectory(raw, clip.dimensions, t, people, cfg)
        ambiguous = int(np.count_nonzero(people > 1))
        identity_breaks = int(np.count_nonzero(rejected.all(axis=1)))
        multiple_people_blocked_measurements = ambiguous >= max(3, 0.05 * total)
        unsafe_track = multiple_people_blocked_measurements or identity_breaks > max(2, 0.01 * total)
        if ambiguous:
            clip.warnings.append(f"Excluded {ambiguous} frames where MediaPipe detected multiple people.")
        if identity_breaks:
            clip.warnings.append(f"Rejected {identity_breaks} frames with abrupt pelvis motion or possible tracking switches.")
        if unsafe_track:
            observed[:] = False
            clip.warnings.append("Measurements were withheld because a single runner could not be tracked reliably.")
        camera, direction = assess_view(raw, pixels, observed, t, camera_view, facing_direction, cfg)
        if camera["changed"]:
            observed[:] = False
            clip.warnings.append("The camera view changed within the clip. Measurements were withheld.")
        if camera["value"] == "unknown":
            clip.warnings.append("Camera view is uncertain. Only view-independent measurements can be reported.")
        frontal_conflicts = np.zeros(total, dtype=bool)
        if camera["value"] in {"front", "rear"}:
            frontal_conflicts = frontal_torso_conflicts(pixels, observed, cfg)
            observed[frontal_conflicts] = False
            if frontal_conflicts.any():
                clip.warnings.append(
                    f"Excluded {np.count_nonzero(frontal_conflicts)} frames with inconsistent shoulder or hip tracking."
                )
        processed, interpolated, cutoff, filtered_segments = smooth_trajectories(
            pixels, observed, t, cfg, hard_breaks=(people > 1) | rejected.all(axis=1) | frontal_conflicts,
        )
        # Keep interpolated coordinates for the filter and export. Feature samples and
        # contact estimates require directly supported landmarks at the measured frame.
        measured = np.where(observed[..., None], processed, np.nan)
        notify("calculating_biomechanical_features", None, None)
        features, reasons = extract_features(measured, camera["value"], direction["value"], cfg)
        raw_features, _ = extract_features(np.where(observed[..., None], pixels, np.nan),
                                           camera["value"], direction["value"], cfg)
        track_issue = None
        if multiple_people_blocked_measurements:
            track_issue = "Multiple people were detected too often to measure one runner reliably."
        elif camera["changed"] or unsafe_track:
            track_issue = "A stable view of one runner could not be established."
        if track_issue:
            reasons = dict.fromkeys(features, track_issue)
        metrics = summarize_features(features, reasons, cfg)
        notify("analyzing_gait_cycles", None, None)
        timing, cycles, events, comparison, waveforms = analyze_gait(
            measured, t, features, camera["value"], direction["value"], gait_config,
        )
        if track_issue:
            timing["unavailable_reason"] = track_issue
        notify("generating_observations", None, None)
        observations = observations_for(metrics, timing, comparison)
        frames = compatibility_frames(t, raw, people, features, raw_features)
        summary = summarize_frame_metrics(frames)
        summary.observations = [entry["text"] for entry in observations]
        temporal = analyze_temporal_movement(
            frames, window_sec=window_sec, step_sec=step_sec, smooth_window=smooth_window,
            fps=clip.metadata["fps"], camera_view=camera["value"], quality_config=quality_config,
            reliability_config=reliability_config,
        )
        output = Path(output_path) if output_path else None
        csv_output = Path(csv_path) if csv_path else None
        temporal_output = Path(temporal_csv_path) if temporal_csv_path else None
        if output:
            notify("rendering_results", 0, total)
            render_overlay(usable_input, output, clip, observed, frames, notify)
        if csv_output:
            write_metrics_csv(frames, csv_output)
        if temporal_output:
            temporal.write_windows_csv(temporal_output)
        elapsed = time.perf_counter() - started
        valid_pose = int(np.count_nonzero(observed[:, TORSO].sum(axis=1) >= 3))
        if unsafe_track or camera["changed"] or valid_pose < cfg.min_samples:
            status = "insufficient_data"
        elif timing["status"] != "estimated":
            status = "measurements_only"
        else:
            status = "estimated_running_gait"
        brightness, contrast, sharpness = clip.image_quality.T
        coverage = observed.mean(axis=1)
        quality = {
            "mean_landmark_coverage": float(coverage.mean()),
            "pose_detection_coverage": summary.detection_rate,
            "valid_pose_coverage": valid_pose / total,
            "interpolated_frame_count": int(np.count_nonzero(interpolated.any(axis=1))),
            "multiple_person_frames": ambiguous,
            "multiple_people_blocked_measurements": multiple_people_blocked_measurements,
            "tracking_discontinuities": identity_breaks,
            "frontal_torso_conflict_frames": int(np.count_nonzero(frontal_conflicts)),
            "low_light_fraction": float(np.mean(brightness < image_cfg.low_light)),
            "high_brightness_fraction": float(np.mean(brightness > image_cfg.bright)),
            "low_contrast_fraction": float(np.mean(contrast < image_cfg.low_contrast)),
            "low_sharpness_fraction": float(np.mean(sharpness < image_cfg.low_sharpness)),
            "mean_brightness": float(np.mean(brightness)),
            "mean_contrast": float(np.mean(contrast)),
            "mean_laplacian_variance": float(np.mean(sharpness)),
            "enhanced_frames": sum(bool(value) for value in clip.filters),
            "landmarks": landmark_quality(raw, observed, interpolated, rejected),
        }
        report = {
            "analysis_id": analysis_id, "report_version": 1, "analysis_status": status, "model_information": clip.model,
            "video_metadata": clip.metadata, "camera_view": camera, "running_direction": direction,
            "processing_summary": {
                "frames_decoded": total, "frames_analyzed": total, "pose_detected_frames": summary.pose_detected_frames,
                "valid_pose_frames": valid_pose, "rejected_or_missing_pose_frames": total - valid_pose,
                "sampled": False, "effective_cutoff_hz": cutoff, "filtered_landmark_segments": filtered_segments,
                "effective_processing_fps": total / elapsed, "extraction_fps": total / (extracted - started),
            },
            "quality_assessment": quality, "biomechanical_metrics": metrics, "temporal_metrics": timing,
            "gait_cycles": {"count": len(cycles), "preview": cycles[:20], "normalized_knee_flexion": waveforms,
                            "same_foot_counts": {side: sum(c["side"] == side for c in cycles)
                                                 for side in ("left", "right")}},
            "gait_events": {"count": len(events), "preview": events[:400]},
            "asymmetry_analysis": comparison,
            "time_series": plot_samples(t, features, coverage), "observations_detail": observations,
            "warnings": clip.warnings,
            "limitations": [
                "Measurements are 2D projections. Camera tilt, perspective, and landmark error affect results.",
                "Timing uses experimental near-ground and flight estimates for steady side views. Running gait may be unavailable in usable clips.",
                "Camera motion and people missed by the pose detector may affect tracking and displacement.",
            ],
            "processing_time": {"seconds_before_full_export": elapsed, "extraction_seconds": extracted - started},
            "configuration": {
                "image": asdict(image_cfg), "signals": asdict(cfg), "pose": {
                    "min_detection_confidence": min_detection_confidence,
                    "min_tracking_confidence": min_tracking_confidence,
                },
                "overrides": {"camera_view": camera_view, "facing_direction": facing_direction},
                "enhancement": {"filters": filters, "strength": enhancement_strength, "strengths": strengths},
                "legacy_temporal": {"smooth_window": smooth_window, "filter_implausible": filter_implausible},
            },
        }
        report["posture_review"] = posture_review_for(report, features, t)
        report["ml_features"] = clip_features(report, features)
        report["ml_assessment"] = assess_ml(report["ml_features"], clip.metadata.get("duration_sec"))
        report["ml_assessment"]["movement_comparison"] = motion_assessment(report)
        report["stride_review"] = live_review(report, events, cycles, t, features, measured)
        if export_path:
            notify("exporting_measurements", None, None)
            write_export(Path(export_path), report, t, clip.dimensions, clip.image_quality,
                         clip.filters, people, raw, pixels, processed, observed,
                         interpolated, rejected, raw_features, features, events, cycles)
        report["processing_time"]["total_seconds"] = time.perf_counter() - started
        return PoseVideoAnalysisResult(
            frames=frames, summary=summary, output_path=output, csv_path=csv_output,
            fps=clip.metadata["fps"], width=width, height=height, temporal_analysis=temporal,
            temporal_csv_path=temporal_output,
            quality_info={"enhancement_filter": enhancement_filter, "applied": bool(quality["enhanced_frames"])},
            report=report,
        )
    finally:
        if temporary:
            usable_input.unlink(missing_ok=True)


def compatibility_frames(timestamps, raw, people, features, raw_features):
    """Keep historical summary and window CSV fields for existing clients."""
    fields = ("left_knee_angle", "right_knee_angle", "left_hip_angle", "right_hip_angle",
              "left_elbow_angle", "right_elbow_angle")
    lean = "forward_lean" if np.isfinite(features["forward_lean"]).any() else "lateral_lean"

    def row(source, index):
        return RunningFormMetrics(
            **{key: finite_number(source[key][index]) for key in fields},
            trunk_lean=finite_number(source[lean][index]),
        )

    visibility = np.where(np.isfinite(raw[..., 3]), raw[..., 3], 0).mean(axis=1)
    return [
        FrameMetrics(i, float(t), bool(people[i]), float(visibility[i]) if people[i] else None,
                     row(features, i), row(raw_features, i))
        for i, t in enumerate(timestamps)
    ]


def landmark_quality(raw, observed, interpolated, rejected):
    result = {}
    for index, name in enumerate(POSE_LANDMARK_NAMES):
        visibility = raw[:, index, 3]
        visibility = visibility[np.isfinite(visibility)]
        result[name] = {
            "mean_visibility": float(np.mean(visibility)) if visibility.size else None,
            "visibility_sample_count": int(visibility.size),
            "valid_samples": int(np.count_nonzero(observed[:, index])),
            "coverage": float(np.mean(observed[:, index])),
            "interpolated_samples": int(np.count_nonzero(interpolated[:, index])),
            "jump_rejections": int(np.count_nonzero(rejected[:, index])),
        }
    return result
