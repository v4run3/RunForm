"""Sequential video decoding and preparation for MediaPipe inference."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import cv2

from .enhancement import QualityMetrics, compute_frame_quality, enhance_frame

VIDEO_EXTENSIONS = {".mp4", ".mov", ".webm", ".avi", ".m4v", ".mkv"}
MAX_NOMINAL_FPS = 1000.0


@dataclass(frozen=True)
class ImageQualityConfig:
    max_inference_edge: int = 960
    diagnostic_edge: int = 480
    low_light: float = 75.0
    bright: float = 220.0
    low_contrast: float = 35.0
    low_sharpness: float = 110.0


class VideoClock:
    """Use monotonic decoder presentation times, with a recorded nominal FPS fallback."""

    def __init__(self, fps: float) -> None:
        self.reported_fps = fps if isfinite(fps) and fps > 0 else None
        # Some decoders expose the container time base as the nominal frame rate.
        self.fps = self.reported_fps if self.reported_fps and self.reported_fps <= MAX_NOMINAL_FPS else None
        self.origin = None
        self.previous = None
        self.fallback_frames = 0

    def timestamp(self, milliseconds: float) -> float:
        if self.previous is None:
            self.origin = milliseconds if isfinite(milliseconds) and milliseconds >= 0 else None
            self.fallback_frames += int(self.origin is None)
            self.previous = 0.0
            return 0.0
        if self.origin is not None and isfinite(milliseconds):
            candidate = (milliseconds - self.origin) / 1000.0
            if candidate > self.previous + 1e-7:
                self.previous = candidate
                return candidate
        if self.fps is None:
            raise ValueError("Video frame timestamps and a valid frame rate are unavailable.")
        self.fallback_frames += 1
        self.previous += 1 / self.fps
        return self.previous


def resize_for_pose(frame, edge: int):
    height, width = frame.shape[:2]
    scale = min(1.0, edge / max(height, width))
    if scale == 1.0:
        return frame
    return cv2.resize(
        frame, (max(1, round(width * scale)), max(1, round(height * scale))),
        interpolation=cv2.INTER_AREA,
    )


def assess_frame(frame, config: ImageQualityConfig) -> QualityMetrics:
    measured = compute_frame_quality(resize_for_pose(frame, config.diagnostic_edge))
    return QualityMetrics(
        measured.blur_score,
        measured.blur_score < config.low_sharpness,
        measured.brightness,
        measured.contrast,
        measured.brightness < config.low_light,
        measured.contrast < config.low_contrast,
    )


def prepare_frame(frame, quality, filters, strength, strengths, config):
    """Reuse the explicit filters and apply automatic enhancement selectively."""
    selected = []
    for name in filters:
        if name == "auto":
            if quality.is_low_light:
                selected.append("low_light")
            elif quality.is_low_contrast:
                selected.append("contrast")
        else:
            selected.append(name)
    prepared = resize_for_pose(frame, config.max_inference_edge)
    if selected:
        parameters = {name: strengths.get(name, strengths.get("auto", strength)) for name in selected}
        prepared = enhance_frame(prepared, selected, strength, parameters)
    return prepared, selected
