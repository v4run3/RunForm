"""Run pose detection and basic running-form analysis on a saved video file."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from .metrics import print_summary
from .service import analyze_pose_video_file


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="RunForm video pose detection and running-form analysis.")
    parser.add_argument("video_path", type=Path, help="Path to the input video.")
    parser.add_argument("--report", type=Path, help="Structured JSON analysis report.")
    parser.add_argument("--export", type=Path, help="Full measurements ZIP file.")
    parser.add_argument("--facing-direction", choices=["left", "right", "unknown"], default="unknown")
    parser.add_argument("--output", type=Path, default=None, help="Optional path for annotated MP4 output.")
    parser.add_argument("--csv", type=Path, default=None, help="Optional frame-level metrics CSV output.")
    parser.add_argument("--temporal-csv", type=Path, default=None, help="Optional window-level temporal features CSV output.")
    parser.add_argument("--window-sec", type=float, default=2.0, help="Window duration for temporal analysis (seconds).")
    parser.add_argument("--step-sec", type=float, default=None, help="Step duration between windows (seconds).")
    parser.add_argument("--smooth-window", type=int, default=1, help="Optional smoothing window size (1 = no smoothing).")
    parser.add_argument("--no-display", action="store_true", help="Process without opening a display window.")
    parser.add_argument("--camera-view", choices=["side", "front", "rear", "oblique", "unknown"], default="unknown", help="Optional camera viewpoint metadata.")
    parser.add_argument("--enhancement-filter", choices=["none", "auto", "unblur", "contrast", "low_light", "denoise"], default="none", help="Video enhancement filter to improve pose estimation quality.")
    parser.add_argument("--enhancement-strength", type=float, default=1.0, help="Intensity of the enhancement filter (0.1 to 2.5).")
    parser.add_argument("--no-filter-implausible", action="store_true", help="Disable biomechanical plausibility filtering.")
    parser.add_argument(
        "--model-complexity", type=int, default=1, choices=[0, 1, 2],
        help="Legacy Solutions option. Use --model-path to select a Tasks model for video.",
    )
    parser.add_argument("--model-path", type=Path, default=None, help="Optional MediaPipe .task model path.")
    parser.add_argument("--min-detection-confidence", type=float, default=0.5)
    parser.add_argument("--min-tracking-confidence", type=float, default=0.5)
    parser.add_argument("--min-landmark-visibility", type=float, default=0.5)
    parser.add_argument("--max-frames", type=int, default=0, help="Optional limit for quick tests.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    import tempfile

    with tempfile.TemporaryDirectory() as directory:
        overlay = args.output
        if overlay is None and not args.no_display:
            overlay = Path(directory) / "overlay.mp4"
        try:
            result = analyze_pose_video_file(
                args.video_path, output_path=overlay, csv_path=args.csv, temporal_csv_path=args.temporal_csv,
                export_path=args.export, camera_view=args.camera_view, facing_direction=args.facing_direction,
                window_sec=args.window_sec, step_sec=args.step_sec, smooth_window=args.smooth_window,
                min_detection_confidence=args.min_detection_confidence,
                min_tracking_confidence=args.min_tracking_confidence,
                min_landmark_visibility=args.min_landmark_visibility, max_frames=args.max_frames,
                filter_implausible=not args.no_filter_implausible, model_path=args.model_path,
                model_complexity=args.model_complexity, enhancement_filter=args.enhancement_filter,
                enhancement_strength=args.enhancement_strength,
            )
        except (ValueError, RuntimeError, OSError) as error:
            print(f"Analysis failed — {error}")
            return 1
        print_summary(result.summary)
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps(result.report, indent=2, allow_nan=False), encoding="utf-8")
        if not args.no_display:
            show_overlay(overlay, result.report["video_metadata"]["overlay_fps"])
    return 0


def show_overlay(path, fps):
    capture = cv2.VideoCapture(str(path))
    delay = max(1, round(1000 / fps))
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            cv2.imshow("RunForm Pose - Video", frame)
            if cv2.waitKey(delay) & 0xFF in {ord("q"), ord("Q")}:
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(main())
