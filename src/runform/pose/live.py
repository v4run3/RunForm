"""Causal filtering and a rolling measurement window for live camera preview."""

from __future__ import annotations

from collections import deque
from math import exp, pi

import cv2
import numpy as np

from .acquisition import resize_for_pose
from .biomechanics import extract_features
from .detector import MediaPipePoseDetector
from .reporting import finite_number
from .signals import SignalConfig, observed_mask, pack_pose


class LivePosePreview:
    def __init__(self, view, direction):
        self.view = view
        self.direction = direction
        self.config = SignalConfig(cutoff_hz=3)
        self.detector = MediaPipePoseDetector(video_mode=True, num_poses=2)
        self.previous_time = None
        self.previous_points = None
        self.window = deque()

    def close(self):
        self.detector.close()

    def process(self, encoded, timestamp):
        frame = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None or max(frame.shape[:2]) > 800:
            raise ValueError("Invalid preview frame.")
        prepared = resize_for_pose(frame, 640)
        pose = self.detector.detect(prepared, timestamp)
        raw = pack_pose(pose)
        observed = observed_mask(raw, self.config.min_visibility)
        if pose and pose.person_count > 1:
            observed[:] = False
        height, width = frame.shape[:2]
        points = np.where(observed[:, None], raw[:, :2] * [width, height], np.nan)
        if self.previous_time is not None and 0 < timestamp - self.previous_time <= 0.35:
            alpha = 1 - exp(-2 * pi * self.config.cutoff_hz * (timestamp - self.previous_time))
            contiguous = observed & np.isfinite(self.previous_points).all(axis=1)
            points[contiguous] = self.previous_points[contiguous] + alpha * (
                points[contiguous] - self.previous_points[contiguous]
            )
        self.previous_time, self.previous_points = timestamp, points
        features, _ = extract_features(points[None, ...], self.view, self.direction, self.config)
        features.pop("pelvis_vertical")
        self.window.append((timestamp, float(observed.mean())))
        while timestamp - self.window[0][0] > 2:
            self.window.popleft()
        return {
            "timestamp": timestamp, "samples": len(self.window),
            "landmark_coverage": float(np.mean([coverage for _, coverage in self.window])),
            "multiple_people": bool(pose and pose.person_count > 1),
            "metrics": {key: finite_number(values[0]) for key, values in features.items()},
        }
