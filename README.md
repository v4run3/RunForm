# 🏃 RunForm — Video-Based Running Form Analysis Using Pose Estimation

> **Thesis Workflow & Execution Plan**
>
> - **Programme:** M.Tech Computer Engineering (Batch 2025–2027)
> - **Student:** Varun Bhonslay (Roll No. 16030725019)
> - **Guide:** Dr. Nirmala Baloorkar
> - **Department Thrust Area:** Intelligent System & Data Processing
> - **Institution:** K.J. Somaiya College of Engineering, Somaiya Vidyavihar University

---

## Running the application

RunForm processes uploaded videos and camera recordings with MediaPipe Pose Landmarker on CPU. It reports camera-compatible 2D measurements, a landmark overlay, timeline plots, descriptive observations, and exportable measurements. Experimental gait timing is available when the recording supports alternating contact estimates and visible flight.

Install Python 3.10 or newer (3.11 was used for verification) and a Node version supported by the checked-in Vite dependency. From the repository root on Windows:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
python -m pip install -e .
python -m uvicorn runform.api:app --host 127.0.0.1 --port 8000
```

In another terminal:

```powershell
cd frontend
npm ci
npm run dev -- --configLoader native
```

Open [the web application](http://localhost:5173), sign in, and use **Upload** or **Camera**. Use the camera-view override if you know the recording orientation and the automatic decision is uncertain. Camera access requires localhost or HTTPS. Account analyses appear under **History**.

The first inference uses the public MediaPipe Pose Landmarker Lite model at `data/models/pose_landmarker_lite.task`. If it is absent, RunForm downloads the model on first use. FFmpeg is located via PATH or the `imageio-ffmpeg` package.

## Tests and offline analysis

```powershell
python -m pytest
ruff check src tests scripts/evaluate_pose_analysis.py
python -m runform.pose.video data/videos/RUN_SIDE_03.mp4 --no-display --output data/output/overlay.mp4 --report data/output/analysis.json --export data/output/measurements.zip
python scripts/evaluate_pose_analysis.py data/output/measurements.zip
```

In `frontend`, run `npm run lint` and `npm run build -- --configLoader native`. The example clip is available in workspaces that contain the local video collection. Supply your own clip path if needed.

- [Pipeline, API, measurement definitions and evaluation protocol](docs/mediapipe-pipeline.md)
- [Documentation index](docs/README.md)

The YOLO research implementation remains in `src/runform/pipeline.py` and its existing modules. Install `requirements-yolo.txt` for those offline comparison workflows. The FastAPI service uses MediaPipe for all pose analysis routes.

## Experimental movement comparison

The [dataset audit](reports/dataset_audit.md) found no independently aligned posture labels or verified participant key. RunForm compares six observed profile measurements with a treadmill reference. The [technical report](reports/ml_experiments.md) covers Isolation Forest, PCA reconstruction and an autoencoder. The result measures relative deviation and has no clinical interpretation.

See [reproduction and local opt-in](docs/running-posture-study.md) for the [feature table](data/features/running_posture.csv), model training, evaluation, SHAP and API checks. The application keeps supervised classification and the optional movement comparison separate. The experimental model is disabled by default.
