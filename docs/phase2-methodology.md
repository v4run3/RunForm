# RunForm Phase II methods and Colab workflow

Start with the [repository audit](phase2-repository-audit.md), [dataset audit](phase2-dataset-audit.md), and [annotation guide](phase2-annotation-guide.md). See the [experimental report](phase2-experimental-report.md) for measured pilot outputs and remaining validation.

```mermaid
flowchart LR
  A[RGB clip] --> B[Existing MediaPipe video service]
  B --> C[Observed 2D measurements and gait estimates]
  C --> D[Versioned clip features]
  C --> E[ZIP and per-video Parquet cache]
  E --> F[Reference angles and gait validation]
  G[Independent landmarks, optical data or event labels] --> F
  E --> H[Clip or independently aligned cycle samples]
  I[Independent accepted target labels and runner IDs] --> H
  H --> J[Grouped development tuning]
  J --> K[Final unseen runners and research artifact]
  D --> L[Quality and schema checks]
  K --> M[Explicit deployment review]
  M --> L
  L --> N[Prediction with measured inputs or reason for abstention]
  C --> O[Existing analysis and posture review]
```

## Run in Colab

1. Open [RunForm_Colab_Training.ipynb](../notebooks/RunForm_Colab_Training.ipynb) in Colab. Choose a Python 3.11 or 3.12 CPU runtime. Set a Drive workspace and either a repository commit containing these files or a Drive source snapshot. The current repository revision must contain the Phase II modules and the committed MediaPipe task asset.
2. Set `INSTALL = True` for the first run. Bootstrap installs Linux EGL and FFmpeg, then the research requirements and editable package. It checks the actual MediaPipe Tasks load and prints its model hash. The running pipeline uses CPU on a GPU runtime as well. A fresh runtime avoids conflicts with packages imported before dependency installation.
3. Enable stages individually. Acquisition defaults to the small version-pinned Zenodo files. Set `USE_PUBLIC_DEMO` to fetch the three checksum-pinned licensed pilot clips and automatically build a descriptive video manifest. Selected ZIP entries use bounded range requests and CRC checks. Larger complete archive downloads require explicit filenames and a byte budget. For restricted sources, place only legitimately acquired files in the Drive workspace and add a permission reference in the video manifest.
4. Fill the video manifest path and run extraction. Caches live under `features/<case>/<dataset_id>/<video_id>/`. Record source and protocol separately from model features. The index records per-video failures; rerunning reuses completed entries when checksums, settings and environment match. Different enhancement settings should have different cache roots.
5. Use the CSV templates to prepare independent annotations. Provide a validation plan with a measurements ZIP, optional independent angle/event/cycle CSVs or a calibrated projection specification, and the reviewed time window for events. Open the reference-validation notebook for the exact keys. For event error use a tolerance fixed before the held-out review.
6. Use the preparation notebook to build one target only after independent annotation and data permissions are recorded. The template intentionally blocks preparation before those fields exist. Set the grouped holdout IDs from the preregistered protocol. On a successful experiment, the Drive output contains the selected research ZIP, exact feature order, provenance, score and gate settings, and human-readable model card.

The numbered notebooks expose each of the seven stages separately. All heavy computation is delegated to the same Python modules used from the command line.

```text
python -m runform.ml --help
python -m runform.ml acquire data/phase2/raw/zenodo-18399031
python -m runform.ml extract VIDEO_MANIFEST.csv data/phase2/features
python -m runform.ml describe data/phase2/features/index.json data/phase2/results/eda
python -m runform.ml validate MEASUREMENTS.zip data/phase2/results/reference --metrics REFERENCE_METRICS.csv
python -m runform.ml prepare data/phase2/features/index.json ANNOTATIONS.csv TARGET.json data/phase2/prepared
python -m runform.ml train data/phase2/prepared data/phase2/models/experiment-01
python -m runform.ml plots data/phase2/models/experiment-01/excessive_forward_trunk_lean
```

## Features and evaluation

Clip features summarize finite observed samples using canonical signed 2D definitions, including tenth and ninetieth percentiles. Gait and phase features are null when their estimates are unavailable. The feature schema separates values, units, measurement support, view and processing provenance. Phase II uses the exact same clip feature object in the ZIP, API and training cache. Quality variables gate suggestions and predictions; they are excluded from the predictor allowlist.

Stride research supports automatic cycles aligned to independent labels and a separate mode that uses independent cycle boundaries directly. It uses signed projected ankle and heel distance from the same-side hip, normalized to the observed torso length, plus contact and phase-specific knee, trunk and timing features. Signed tibial and leg inclinations are measured relative to image down along the facing direction. Elbow internal angle is retained as projected geometry. Clip pelvic tilt is a projected hip line angle; pelvic-drop classification still needs an independently justified phase-based definition and reference data. Manual-boundary research cannot be carried over to automatic production inference.

Validation compares like units and definitions. Either use reviewed projected 2D reference values or supply a calibrated 3D-to-2D projection with documented marker mapping, clock offset and rate, reference units and OpenCV camera model. Anatomical inverse-kinematic angles are separate continuous outcomes. A future continuous regression experiment should predict a comparable independent reference measurement and quantify bias and agreement on unseen runners.

The current gait detector uses local foot clearance and visible flight, with foot position relative to the hip, continuous samples and alternating contacts. The reference evaluator can compare its output with a simple pelvis-relative ankle extrema candidate, using a development-defined prominence and separation. An extrema candidate does not establish contact or flight. Log errors by side and event against a fully reviewed interval, and use force-plate timing or independent adjudication to select and freeze a detector. Evaluate cadence and complete-cycle coverage on held-out runners and report the camera view, visibility and clock. Preserve the current gate when there is no independent evidence for a replacement.

The classifier compares a dummy prior, logistic regression, decision tree, random forest, SVM and XGBoost. The held-out runner list is declared before tuning. Every fold keeps all clips and cycles for one runner together. Common video checks prevent two runner IDs from hiding one repeated recording. Median imputation and scaling fit within each development fold. Use group-level tuning macro F1 as a selection criterion, then report separate final performance before and after abstention. Report each class's sample and participant support. Scores are raw model scores, including a monotone score from the SVM decision margin. Calibrated probabilities require suitable additional grouped calibration evidence.

For ablations, keep the same runner/video rows and analysis window across original and enhanced runs; compare the paired cache reports with `ablation`. Use the reference evaluator's paired unfiltered and smoothed angle outputs for agreement, and run separate preregistered target experiments for feature subsets, automatic vs provided cycle boundaries and external test data. A dummy baseline replaces a threshold classifier when no independently justified threshold is available. No classification values or plots are generated if an experiment has no eligible labels.

## Serving gate

The app can run on the normal runtime requirements without scikit-learn or XGBoost while ML is disabled. For a successfully reviewed clip model, deploy its complete trusted artifact in a local directory named by target. Use the artifact dependency versions and set `RUNFORM_ML_ARTIFACTS` explicitly. Supply a `deployment_approval.json` beside `model_metadata.json`, with `approved: true`, reviewer and reference to independent held-out validation, and the SHA-256 of that exact metadata file. The server verifies the artifact checksum before joblib reads it. Approval is a manual review of the model card and evidence, not a result of running a notebook. Research artifacts are exported without an approval file.

The serving path checks schema, camera, exact pose-processing configuration, required measurements, coverage, observed development feature ranges and the score acceptance threshold. An incompatible or missing artifact leaves measurements and posture feedback available. Only clip classifiers are eligible for this path until automatic stride segmentation is independently validated.
