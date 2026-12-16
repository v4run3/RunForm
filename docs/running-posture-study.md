# RunForm movement comparison study

## Repository audit and design

Baseline `4119a482283e2cceda4b52baf34129d408d01311`. The audit covered the tracked inventory, code structure, configuration, notebooks, reports, tests and frontend entry points. The active implementation differs from the earlier YOLO feature notes.

| Existing component | Role in this study |
| --- | --- |
| `pose/service.py`, `offline.py`, `acquisition.py`, `detector.py` | Sequential decoding, original timestamps, image checks and pretrained MediaPipe Pose Landmarker Lite. Keep the default enhancement setting off. No pose model training. |
| `pose/signals.py`, `biomechanics.py`, `gait.py`, `reporting.py` | Preserve visibility, presence, track discontinuities, multiple-person rejection, view checks, filtering, valid-sample masks, gait availability and ZIP output. All 33 landmarks have explicit validity indicators. Interpolation supports filtering only. |
| `ml/batch.py`, `features.py` | Use resumable per-video exports and canonical clip statistics. The batch adapter's required runner field holds the provisional group token. Only the separate research manifest describes identity status. |
| `ml/prepare.py`, `train.py`, `inference.py` | The supervised workflow already requires accepted labels and reviewed artifacts. Leave it disabled for this source. Reuse shared feature definitions, quality gates and hashes. |
| `pipeline.py`, `features/extractor.py`, `feedback/advisor.py` | Retain optional YOLO comparisons, legacy feature CSVs and heuristic feedback. They supply no ground truth and have no comparable deviation target. |
| `api.py`, React `PoseAnalysisResults.jsx` | Extend the full report and its shared results panel. Saved camera recordings and uploads use the same service. Live preview remains causal and receives no clip score. Original auth, history, charts, overlays and report URLs remain in place. |

## Reproduction

Use a clean Python 3.11 environment at the repository root with curl on PATH. The pinned CPU environment includes the OpenCV contrib build. Avoid installing a second OpenCV distribution in the research environment. These commands download the [CC BY 4.0 source](../reports/dataset_audit.md) and generate local caches. Allow several GB of free storage. On a machine without multiprocessing support use one worker.

```powershell
python -m pip install -r requirements-phase2.txt
python -m pip install -e .
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
python -m runform.ml.posture_data
python -m runform.ml.posture_verify
python -m runform.ml.posture_extract --workers 4
python -m runform.ml.posture_features
python -m runform.ml.posture_trial
python -m runform.ml.posture_figures
```

The acquisition command reuses an existing version ZIP after validation. Compare the source and cache checksums, then inspect the manifest before training. The last two commands also work with the supplied aggregate CSV. They regenerate the fitted research artifact, comparison CSV, JSON and figures. Numeric results may vary by platform. Runtime and serialized bytes may vary between runs. Do not tune the study on the published test scores.

## Inputs and exclusions

A row represents a whole recording. The fixed inputs are the mean and population standard deviation over observed, smoothed samples of each of three degree-valued signals.

- Right internal knee angle uses the hip, knee and ankle.
- Right projected trunk–thigh angle uses the shoulder, hip and knee.
- Forward trunk lean uses the signed trunk projection from image vertical, positive toward the facing direction.

The right-facing profile restriction keeps camera geometry consistent. Joint angles use the existing pixel-space dot product and segment-length gates. The [measurement specification](mediapipe-pipeline.md) explains the torso fallback and smoothing. No simultaneous left–right differences are interpreted as asymmetry. The derived CSV includes other metrics for auditing, including gait fields only where supported. Empty cells encode missing measurements. IDs, quality, speed, view, timing, filenames and missingness are never predictors.

The same eligibility function runs before fitting and at inference. Require an accepted track, an automatic side view, automatic rightward direction, at least 80% torso and each input's measurement coverage, finite inputs and at least 1° right knee SD to exclude near-static samples. Require regular sampling at 29–31 Hz and 14–30 seconds. These engineering limits bracket the 29 s recordings and their halves. Their boundaries and running activity have no independent validation. No imputation is applied.

## Frozen experiment

1. Assign groups before exclusions. Hash the prefix without its take or speed, sort the group keys and shuffle using Python `Random(20261216)`. Reserve the first five for testing. Allocate the rest round-robin to four validation folds. The [JSON record](../reports/evaluation_results.json) lists each group. One recording contributes one row regardless of cycle count. Groups can contribute unequal numbers of rows.
2. Fit a standard scaler on each training partition. Use two full-SVD PCA components, a 128-tree Isolation Forest, and a 6 → 2 → 6 autoencoder with tanh bottleneck, linear output, Adam and L2 coefficient 0.1. Each uses a fixed configuration. PCA and the autoencoder use mean squared reconstruction residuals in standardized coordinates. The forest uses negative sample scores. Raw scores are model-specific.
3. Select the largest unweighted mean validation Spearman correlation between scores for first and last 435-frame halves. A fold needs three complete paired recordings with nonconstant scores. Require at least two defined folds. Ties follow PCA, forest, autoencoder order. Halves reuse the full track, filtering and quality decision. They are paired stability probes, never independent training examples.
4. Fit the three fixed models on all eligible development recordings and freeze the selected pipeline before test scoring. Report half stability, coverage, warm single-row scoring latency (median of 50 calls, excluding loading and pose estimation), repeat-fit maximum difference and seed + 1 rank stability. The study tests held-out recording consistency. It cannot establish clinical validity, deviation detection accuracy or cross-person generalization.
5. Drop the SDs and repeat the selected method with means alone. Mask the same seeded 10% of frame positions in each clip's input signals, then recompute moments and coverage. This tests post-tracking sample loss. Add two training SDs to mean lean in feature space and measure score change. These are numerical probes with no assigned class or assumed correct direction. Report associations with landmark and torso coverage. A single view cannot establish viewpoint effects.

For explanation, replace one input with its development mean and subtract the resulting score from the original. Positive differences indicate how much this replacement reduced the score. Report measured values, standardized distances, training means and signed differences. Correlation among inputs makes replacements potentially unrealistic. These local sensitivities are neither additive nor causal. No classifier probability, clinical threshold, injury prediction or corrective coaching is inferred.

## Local opt-in and explanation

The trained scaler and forest are stored in `data/models/trained/running_posture.joblib`, outside Git. Only load trusted local models. Set the expected digest from the training console in the API process. The example identifies this experiment's artifact. Use the digest printed by your own trusted run if you regenerate it. Never accept a model or digest from an uploader.

```powershell
$env:RUNFORM_MOTION_SHA256='50f5a5dc7fb6c162c02990d41530b43c2f6ea78fb3d024caf7de8955f4bf60fb'
python -m runform.ml.posture_explain
python -m pip install fastapi uvicorn python-multipart pydantic httpx pyyaml
python scripts/check_motion_api.py
python -m uvicorn runform.api:app --host 127.0.0.1 --port 8000
```

The optional `RUNFORM_MOTION_MODEL` overrides the local path. SHA-256 verification precedes joblib deserialization. The loader checks the feature schema, gates, dependency versions and processing fingerprint. Missing models, incompatible measurements or changed settings yield an explicit reason. The API smoke check requires downloaded videos. It submits a held-out clip to a local FastAPI test client and verifies the returned and downloadable reports.

Both full-video endpoints include `ml_assessment.movement_comparison` with model and dataset versions, availability, a deviation score, training median and size, quality, supporting measurements and an unavailable reason. Label and probability containers remain empty. The parent status covers approved supervised classifiers only. The React panel supports old reports and displays the experimental result separately. Use automatic view and direction with enhancement off.

The offline explanation command enumerates all subsets of six features to compute exact interventional SHAP values for the forest score against the empirical development background. The [JSON](../reports/motion_shap.json) includes mean absolute importance and signed per-clip values. The UI uses the less expensive single-input substitutions described above.
