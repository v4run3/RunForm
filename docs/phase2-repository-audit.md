# RunForm Phase II repository audit

Baseline inspected on 2026-12-11: GitHub `v4run3/RunForm` main at `35741820b76062bcfc2c605345f1274abb42e764`. [Baseline commit](https://github.com/v4run3/RunForm/commit/35741820b76062bcfc2c605345f1274abb42e764)

| Existing component | Verified behavior and Phase II use |
|---|---|
| `pose/acquisition.py`, `pose/offline.py` | Stateful decode uses presentation time with a bounded nominal fallback. Each frame is read as needed. Persist the resulting tracks and diagnostics, rather than decoding raw frames into a notebook tensor. |
| `pose/signals.py` | Landmark validity, discontinuity detection, frontal ordering checks, smoothing and view assessment remain in the canonical pipeline. Missing samples are preserved. |
| `pose/biomechanics.py` | Shared 2D definitions provide clip features and the matching projection math for calibrated reference points. Confidence and coverage describe availability. |
| `pose/gait.py` | Estimates stance from heel and forefoot clearance against a local image-space ground estimate. It requires observed boundaries, foot excursion relative to the ipsilateral hip, alternating contacts, visible flight, plausible intervals and sufficient sampling. Real validation is still needed. |
| `pose/service.py`, `pose/reporting.py` | One analysis function serves CLI and FastAPI. It writes finite-or-null JSON, full frame/landmark tables and complete estimated gait events and cycles. ML features are built here from the same full-resolution observed signals. |
| `api.py`, `PoseAnalysisResults.jsx` | Existing upload, camera, saved reports, downloads, posture review and measurement charts remain available. The extra assessment section reports supported classifications or the exact availability reason. |
| `scripts/evaluate_pose_analysis.py` | Existing independent frame/event ZIP evaluator remains usable. Phase II adds paired raw/smoothed angles, reviewed event intervals, alternatives, calibration adapters and validation figures. |
| `tests/test_mediapipe_pipeline.py` and existing CI | Real MediaPipe smoke tests exercise uploads, artifacts and live samples. Synthetic trajectory cases check gait logic. Software tests are separate from biomechanics validation. |
| YOLO and legacy feature CSVs | Retained for offline research. Existing feature CSVs are not independent form labels or interchangeable with Phase II MediaPipe features. |

The main deployment bottlenecks are independent target labels, synchronized footage/reference data, reliable automatic stride segmentation, runner identity linkage, and credible held-out evaluation. The checked-in target configuration deliberately leaves the protocol, permission and holdout fields blank.
