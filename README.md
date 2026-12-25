# 🏃 RunForm — Video-Based Running Form Analysis Using Pose Estimation

> **Thesis Workflow & Execution Plan**
>
> - **Programme:** M.Tech Computer Engineering (Batch 2025–2027)
> - **Student:** Varun Bhonslay (Roll No. 16030725019)
> - **Guide:** Dr. Nirmala Baloorkar
> - **Department Thrust Area:** Intelligent System & Data Processing
> - **Institution:** K.J. Somaiya College of Engineering, Somaiya Vidyavihar University

---

## Phase III assessment

Current development is on `phase-4-q2e-gate-cp`. The Phase 3 release remains historical. Start with the [research status index](reports/README.md) and [command guide](scripts/README.md) for subsequent work. The active app includes an experimental stride panel and insufficient-evidence messages. Independent reviewer returns are still pending. The gAIt ordinal experiment is prepared but untrained. AthletePose3D is paused for author clarification. No supervised form or Q2E model has been trained in Phase 4.

For optional offline YOLO inference, use the [YOLO setup guide](docs/optional-yolo.md). MediaPipe remains the application default. Restricted data, reviewer returns and private audit artifacts stay outside Git.

Start with the [completion report and reproduction guide](reports/phase3_completion.md), [93-recording audit](reports/full_dataset_audit.md) and [independent review instructions](reports/reference_validation.md).

React sends completed files to FastAPI. MediaPipe Pose Landmarker supplies 2D tracks. Track quality, timestamps and camera geometry control which measurements are available. An optional locally trained Isolation Forest compares six clip summaries with 35 development recordings. A separate gait estimator adds timing and phase-aligned observations when supported. The application keeps measurements, model explanations and review suggestions separate. Live preview does not assign full-clip scores.

The comparison supports one visible runner in an automatically detected right-facing profile, with regular 29–31 Hz sampling, 14–30 seconds, sufficient movement and at least 80% torso and input coverage. The reference comes from treadmill clips. A higher raw score means a less typical pattern in this reference. The percentile ranks that score among training clips. Neither measure establishes running quality or injury risk. Other recordings can still receive compatible measurements and a reason for any unavailable comparison.

## Running the application

RunForm processes uploaded videos and camera recordings with MediaPipe Pose Landmarker on CPU. It reports camera-compatible 2D measurements, a landmark overlay, timeline plots, descriptive observations, and exportable measurements. Experimental gait timing is available when the recording supports alternating contact estimates and visible flight.

The Phase III research environment uses Python 3.11, OpenCV, NumPy, SciPy, pandas, PyArrow and scikit-learn. FastAPI serves the React and Vite application through its API and stores account history in SQLite. The verified Windows environment used Python 3.11.5 and Node 24.11.0. Run these commands from the repository root.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-phase2.txt
python -m pip install fastapi "uvicorn[standard]" python-multipart pydantic httpx pyyaml psutil pytest pytest-asyncio ruff
python -m pip install -e .
# Optional comparison for a workspace with the verified Phase III snapshot
$env:RUNFORM_MOTION_MODEL='data/models/trained/baselines/runform-motion-1/running_posture.joblib'
$env:RUNFORM_MOTION_SHA256='50f5a5dc7fb6c162c02990d41530b43c2f6ea78fb3d024caf7de8955f4bf60fb'
python -m uvicorn runform.api:app --host 127.0.0.1 --port 8000
```

In another terminal:

```powershell
Set-Location frontend
npm.cmd ci
npm.cmd run dev -- --configLoader native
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

## Dataset, training and evaluation

RunForm uses **unsupervised anomaly detection**. Verified posture classes would be required for supervised running-form classification. The forest learns a reference distribution from observed motion, and SHAP describes how each measurement contributes to the score.

Ian Chester Tabumpama, [Running Posture Analysis Dataset v1](https://doi.org/10.17632/9cr3fjhrzy.1), Mendeley Data, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). RunForm derives pose measurements, aggregate features, scores and figures. No verified posture labels or participant key are available. The 44 unlinked recordings remain separate from training. Raw media, names, tracks, annotation files and joblib snapshots stay local.

The preprocessing pipeline verifies source hashes and frame order, extracts 33 pose landmarks per frame, masks unreliable observations and summarizes filtered signals over each clip. The six core features are the mean and standard deviation of projected right knee angle, right trunk–thigh angle and forward lean. Of 93 recordings, 84 passed the comparison gates. The original grouped subset supplied 35 development recordings across 16 provisional groups and 12 historical holdout recordings across five others.

### Model comparison

Each result is the mean of four development-fold Spearman correlations between first-half and second-half score ranks. Each fold fits its scaler and model on the other groups. The expanded input set adds right elbow mean and normalized vertical hip displacement SD. The halves share tracking and filtering. The statistic measures within-recording stability. [Experimental table](reports/phase3_model_comparison.csv)

| Model | Six inputs, 35 pairs | Eight inputs, 34 pairs |
|---|---:|---:|
| PCA reconstruction | 0.662825 | 0.751028 |
| Isolation Forest | **0.809740** | 0.624513 |
| Bottleneck autoencoder | 0.613366 | 0.817370 |
| Standardized RMS distance | 0.717208 | 0.655736 |

The six-input Isolation Forest led the core comparison. The expanded autoencoder's small improvement used fewer pairs and had overlapping group sensitivity ranges. RunForm retains the forest pending independent confirmation. Historical holdout results are exploratory because the PCA scoring correction followed inspection of those results. [Original experiments](reports/ml_experiments.md) · [Phase III evaluation](reports/phase3_evaluation.json)

### Reproduce the local model and evaluation

The two environment settings above enable the comparison in that terminal only. Omit them for measurement-only startup. Only use the trusted pinned artifact. For a fresh checkout, first run the following from the repository root in the research environment above. Skip the first three commands when the verified download and 49 historical exports already exist.

```powershell
python -m runform.ml.posture_data
python -m runform.ml.posture_verify
python -m runform.ml.posture_extract --workers 2
python -m runform.ml.phase3_baseline --reproduce
python -m runform.ml.phase3_cache --workers 2
python -m runform.ml.phase3_audit
python -m runform.ml.phase3_models
python -m runform.ml.phase3_probes --workers 2
python -m runform.ml.phase3_reference
```

Training uses the [versioned aggregate table](data/features/running_posture.csv). The reproduction command retrains in a temporary directory and accepts only the original checksum. For an existing installation use `python -m runform.ml.phase3_baseline` to verify without fitting. Use one worker if multiprocessing is unavailable. The [full protocol](reports/phase3_completion.md) includes figure generation, external testing, browser verification and limits. The [historical experiment](docs/running-posture-study.md) records the original split and model selection.

## Limitations and future research

Participant overlap is possible among unlinked clips. Half-score correlation was 0.451 for the 37 eligible supplemental recordings. Only six recordings supported bilateral phase comparison. All nine external uploads completed, but none met the model's eligibility criteria. Independent angle, timing and cadence errors remain unknown. [External tests](reports/external_video_validation.md) · [Gait audit](reports/gait_analysis_audit.md)

The next research steps are blinded annotation of the prepared 24 frames and four gait windows, evaluation on independently identified participants, and testing compatible external footage across camera directions and recording conditions. [Review protocol](reports/reference_validation.md) · [Research notebooks](notebooks/)
