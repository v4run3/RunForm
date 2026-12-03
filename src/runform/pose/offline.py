"""Full-clip MediaPipe acquisition and overlay rendering."""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .acquisition import ImageQualityConfig, VideoClock, assess_frame, prepare_frame
from .detector import MediaPipePoseDetector
from .drawing import draw_pose_overlay
from .encoding import convert_to_browser_mp4
from .signals import overlay_pose, pack_pose


@dataclass
class DecodedClip:
    timestamps: np.ndarray
    raw: np.ndarray
    people: np.ndarray
    dimensions: np.ndarray
    image_quality: np.ndarray
    filters: list[str]
    metadata: dict
    model: dict
    warnings: list[str]


def extract_clip(
    path, image_config: ImageQualityConfig, settings, filters, strength, strengths, max_frames, progress,
):
    timestamps, raw, people, dimensions, quality, applied_filters = [], [], [], [], [], []
    with ExitStack() as stack:
        cap = cv2.VideoCapture(str(path))
        stack.callback(cap.release)
        if not cap.isOpened():
            raise ValueError("Could not open the video stream.")
        clock = VideoClock(float(cap.get(cv2.CAP_PROP_FPS)))
        reported = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        frame_count = int(reported) if np.isfinite(reported) and reported > 0 else None
        progress_frame_count = frame_count if clock.fps else None
        rotation = cap.get(cv2.CAP_PROP_ORIENTATION_META)
        detector = MediaPipePoseDetector(video_mode=True, num_poses=2, **settings)
        stack.callback(detector.close)
        progress("assessing_frame_quality", 0, progress_frame_count)
        while not max_frames or len(timestamps) < max_frames:
            ok, frame = cap.read()
            if not ok or frame is None or not frame.size:
                break
            height, width = frame.shape[:2]
            timestamp = clock.timestamp(cap.get(cv2.CAP_PROP_POS_MSEC))
            assessed = assess_frame(frame, image_config)
            prepared, applied = prepare_frame(frame, assessed, filters, strength, strengths, image_config)
            pose = detector.detect(prepared, timestamp)
            timestamps.append(timestamp)
            dimensions.append((width, height))
            raw.append(pack_pose(pose))
            people.append(pose.person_count if pose else 0)
            quality.append((assessed.brightness, assessed.contrast, assessed.blur_score))
            applied_filters.append(",".join(applied))
            if len(timestamps) == 1 or len(timestamps) % 15 == 0:
                progress("extracting_pose_landmarks", len(timestamps), progress_frame_count)
        model = detector.model_information.copy()

    if not timestamps:
        raise ValueError("The video contains no decodable frames.")
    t = np.asarray(timestamps)
    dt = np.diff(t)
    median_dt = float(np.median(dt)) if dt.size else (1 / clock.fps if clock.fps else None)
    duration = float(t[-1]) + median_dt if median_dt else None
    average_fps = len(t) / duration if duration else None
    width, height = dimensions[0]
    irregular = bool(dt.size and np.any(np.abs(dt - median_dt) > max(0.002, 0.12 * median_dt)))
    warnings = []
    if clock.fallback_frames:
        warnings.append(f"Nominal frame-rate timing was used for {clock.fallback_frames} frames with unavailable presentation times.")
    if irregular:
        warnings.append("Frame intervals vary. Plots use source timestamps and the overlay uses constant-rate playback.")
    if clock.reported_fps is not None and clock.fps is None:
        detail = "The decoder-reported frame rate and frame count are unreliable. Playback uses presentation timing."
        if average_fps is None:
            detail = "The video has no reliable frame rate or duration."
        warnings.append(detail)
    if progress_frame_count and len(t) < progress_frame_count and not max_frames:
        warnings.append(f"Decoded {len(t)} frames out of {frame_count} reported by the container. The stream may be incomplete.")
    if max_frames:
        warnings.append("Frame-limited research mode was requested.")
    if any(size != (width, height) for size in dimensions):
        raise ValueError("Videos that change resolution during playback are unsupported.")
    metadata = {
        "width": width, "height": height, "fps": clock.fps or average_fps,
        "reported_fps": clock.reported_fps,
        "effective_sampling_hz": 1 / median_dt if dt.size else None,
        "reported_frame_count": frame_count, "decoded_frames": len(t),
        "duration_sec": duration,
        "timestamp_source": "decoder_with_nominal_fallback" if clock.fallback_frames else "decoder_presentation_time",
        "timestamp_fallback_frames": clock.fallback_frames, "irregular_frame_intervals": irregular,
        "rotation_metadata_deg": float(rotation) if np.isfinite(rotation) else None,
        "overlay_fps": average_fps if irregular or clock.fps is None else clock.fps,
    }
    return DecodedClip(t, np.stack(raw), np.asarray(people), np.asarray(dimensions),
                       np.asarray(quality), applied_filters, metadata, model, warnings)


def render_overlay(source, target: Path, clip, observed, frames, progress):
    fps = clip.metadata["overlay_fps"]
    if not fps:
        raise ValueError("The video has no usable frame rate for overlay rendering.")
    width, height = clip.dimensions[0]
    cap = cv2.VideoCapture(str(source))
    target.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(target), cv2.VideoWriter_fourcc(*"mp4v"), fps, (int(width + width % 2), int(height + height % 2)),
    )
    try:
        if not cap.isOpened() or not writer.isOpened():
            raise RuntimeError("Could not open video resources for skeleton rendering.")
        for index, record in enumerate(frames):
            ok, original = cap.read()
            if not ok or original is None:
                raise RuntimeError("Second video decode ended before all analyzed frames were rendered.")
            pose = overlay_pose(clip.raw[index], observed[index], width, height)
            annotated = draw_pose_overlay(original, pose, metrics=record.metrics, min_visibility=0.0)
            if width % 2 or height % 2:
                annotated = cv2.copyMakeBorder(annotated, 0, int(height % 2), 0, int(width % 2), cv2.BORDER_REPLICATE)
            writer.write(annotated)
            if index % 30 == 0:
                progress("rendering_results", index + 1, len(frames))
    finally:
        writer.release()
        cap.release()
    progress("encoding_overlay", None, None)
    convert_to_browser_mp4(target, target)
