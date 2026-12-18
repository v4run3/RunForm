# RunForm Phase III · Results and reproducibility

## Outcome

RunForm processed all 93 primary recordings on CPU. The application can return an explained movement-deviation score for an eligible completed recording even when gait timing is unavailable. The retained six-input Isolation Forest reproduced the historical artifact byte for byte. Human reference annotation is pending. The current evidence supports a demonstration of quality-aware 2D measurement and exploratory movement comparison. Accuracy of joint angles, contact times and cadence remains unknown.

## Dataset and methodology

The primary source was Ian Chester Tabumpama’s Running Posture Analysis Dataset v1, DOI 10.17632/9cr3fjhrzy.1 (CC BY 4.0). We reused 49 cached recordings and processed the remaining 44. Across 80,910 frames, the pipeline recorded 33 landmark slots per frame with observed-valid flags. The 21 filename-derived group tokens supplied provisional split constraints. Participant identity and posture labels were unavailable. The 44 unlinked recordings were reserved for frozen-model inference because the same people could appear in other partitions. [Full audit and attribution](full_dataset_audit.md) · [Recording table](full_dataset_coverage.csv)

The pipeline uses pretrained MediaPipe on video frames, filters supported tracks and computes image-plane angles. Tier A uses the clip mean and population SD of the right knee internal angle, projected right trunk–thigh angle and direction-normalized forward lean. The optional expansion adds mean right elbow angle and vertical hip SD in torso lengths. The gates require single-runner evidence, automatic right-facing side view, regular 29–31 Hz sampling, 14–30 s duration, sufficient movement and 80% coverage for torso and core signals. Tier B reports experimental timing and phase-aligned knee measurements. Only three development groups supported bilateral phase comparisons, so Tier B remains descriptive. [Feature audit](feature_audit.md) · [Gait audit](gait_analysis_audit.md)

| Cohort | Processed | Eligible | With accepted cycles | Phase comparison |
|---|---:|---:|---:|---:|
| Development (16 provisional groups) | 37 | 35 | 19 | 3 |
| Historical holdout (5 other groups) | 12 | 12 | 10 | 3 |
| Supplemental (unknown linkage) | 44 | 37 | 28 | 0 |
| Total | 93 | 84 | 57 | 6 |

## Training, selection and stability

The scaler and competing models were fitted on training folds only. All recordings sharing a provisional token stayed in the same partition. Four fixed validation folds used seed 20261216. Models were two-component PCA, 128-tree Isolation Forest, a two-unit tanh bottleneck autoencoder trained to reconstruct standardized inputs, and standardized RMS distance. Each development recording contributed one whole-clip row. The primary stability statistic was the unweighted mean of four Spearman correlations, comparing first-half and last-half score ranks across recordings within each validation fold. The halves shared the original tracking and filtering. These correlations quantify rank repeatability.

| Model | Core mean ρ (35 pairs) | Expanded mean ρ (34 pairs) | Core median scoring time (ms) |
|---|---:|---:|---:|
| PCA | 0.663 | 0.751 | 0.130 |
| Isolation Forest | 0.810 | 0.625 | 9.711 |
| Autoencoder | 0.613 | 0.817 | 0.231 |
| Standardized RMS distance | 0.717 | 0.656 | 0.139 |

All configurations scored 35 whole clips. The expanded autoencoder’s 0.817 on fewer paired halves offered insufficient evidence for replacement under the development rule requiring fresh confirmation. Omitting one provisional group at a time from validation statistics gave 0.739–0.862 for the core forest and 0.710–0.860 for the expanded autoencoder. These conditional ranges describe group influence with fixed fitted folds. A new cohort with verified participant IDs would be needed to quantify participant generalization. Historical holdout correlations were 0.965 PCA, 0.804 forest and 0.909 autoencoder (12 pairs). A PCA scoring correction followed inspection of that holdout. Its results are exploratory. [Comparison table](phase3_model_comparison.csv) · [Fold results and parameters](phase3_evaluation.json) · [Historical evaluation](evaluation_results.json)

For the forest, retaining means only gave ρ = 0.665. Removing knee, trunk–thigh or lean SD gave 0.771, 0.757 and 0.693. Adding only elbow or only hip displacement gave 0.688 and 0.727. Changing the seed by one gave mean whole-clip rank agreement of 0.929 for the core forest. Adding half a training SD to mean lean yielded a median across folds of median absolute score changes of 0.00782. This describes numerical sensitivity. [Ablations](feature_ablation.csv)

Among 37 eligible supplemental clips the median raw score was 0.4880 (IQR 0.4565–0.5133). Half-score agreement dropped to 0.451. Masking 10% of filtered frame values gave 0.996 rank agreement with whole-clip scores. These results distinguish isolated missing measurements from the real temporal variation between halves. [Supplemental results](supplemental_cohort_results.json)

We independently decoded and processed eight variants for each of four development recordings from different groups. Independent first and second halves both scored in four cases, with ρ = 0.600 and median absolute change 0.0121. Halving the resolution gave median absolute change 0.00383, and darkening the image gave 0.02775. All four horizontal flips, 15 Hz decodes, irregular frame-drop variants and 5 s excerpts abstained. Right-leg coordinates matched opposite-side labels more closely after reflection in all four examples. The app consequently restricts scoring to the supported direction. These four recordings belonged to the fitted reference and provide limited evidence about robustness. [Probe data](robustness_results.csv) · [Direction audit](camera_direction_validation.md)

## Artifact and application

The selected local artifact is `data/models/trained/baselines/runform-motion-1/running_posture.joblib`. The directory contains metadata, dependencies, configuration, split, original reports and checksums. The snapshot refuses conflicting replacements. Refit in a temporary directory reproduced SHA-256 `50f5a5dc7fb6c162c02990d41530b43c2f6ea78fb3d024caf7de8955f4bf60fb`. Maximum absolute difference across 12 historical scores was zero. The feature schema is `runform-ml-1`.

FastAPI verifies the pinned model digest before deserialization, caches the verified bundle and checks schema, dependency versions and pose-processing fingerprint. The local operator enables the model explicitly. Higher negative sample scores indicate a less typical training-reference pattern. The empirical percentile is 100 times the fraction of the 35 training scores at or below the observed score. The React results panel includes quality, coverage, actual inputs and units, signed differences from training means, reference median, descriptive observations and conditional gait measures. Live preview provides frame feedback. Completed uploads and camera recordings use the full analysis path.

Exact interventional SHAP enumerated all 64 input subsets using the 35 development backgrounds. Maximum additive residuals were 1.11 × 10⁻¹⁶ in development and 5.55 × 10⁻¹⁷ in the historical report. Development mean absolute contributions were highest for knee mean (0.01472), lean mean (0.01415) and trunk–thigh SD (0.01407). The historical holdout’s leading variables were knee SD, knee mean and lean mean. Contributions describe the fitted model relative to this reference. Correlated inputs, camera geometry and training composition affect their interpretation.

## Executed verification

- **Python and frontend**. The final Python suite passed all 124 tests in 5.40 s. Ruff passed. Frontend lint and Vite 8.2.2 production build both exited successfully.
- **Actual browser upload**. Local Uvicorn and Vite served an authenticated Chrome session. A real MOV returned 0.428478, training median 0.448283 and training percentile 22.9. The test verified six explanation rows, SHAP, downloaded JSON and history reopening. An initial mobile check found horizontal overflow from a minimum table width. The corrected view passed at 390 px. The test also opened and advanced the blind annotation interface.
- **Completed camera workflow**. An authenticated submission of an existing MOV as a completed camera recording returned 0.452559 with zero accepted cycles. History, saved JSON and ZIP agreed. Physical device capture remains untested.
- **External videos**. All six licensed originals and three transformations completed analysis, overlay and report retrieval. Seven failed single-runner requirements and two had an unsupported automatic view. External prediction coverage was 0/9. The uploads took 16.04–67.11 s. Peak sampled Python process RSS ranged from 389.4 to 456.8 MiB. External score behavior for a genuinely compatible clip remains untested. [External audit](external_video_validation.md)
- **Replay**. An initial gait replay encountered a read-only NumPy array and then exposed three discrepancies caused by timestamp precision in older Parquet exports. Replaying original ZIP observations with round-trip parsing reproduced all 35 development cycle counts. The corrected conversion preserves timestamp precision for new exports. A repeated cache run found all 93 exports and queued zero tasks.

## Figures for the dissertation

1. Recording utilization, group distribution before exclusions, torso and landmark support, and development feature availability. Overlapping points represent multiple clips with the same coverage. [Figure 1 PDF](figures/phase3_dataset.pdf)
2. Mean fold half-score rank correlation by model and input set. Lines show group-omission sensitivity. The dashed line marks the six-input forest for the ablations. [Figure 2 PDF](figures/phase3_models.pdf)
3. Frozen development and supplemental scores with cohort medians, and mean absolute development SHAP contributions in raw score units. [Figure 3 PDF](figures/phase3_explanations.pdf)
4. Mirrored landmark correspondence, independently processed score changes and end-to-end external upload time. [Figure 4 PDF](figures/phase3_robustness.pdf)

## Reproduction on Windows

Use PowerShell at repository root. This run used Python 3.11.5, Node 24.11.0 and the pinned CPU research environment. Browser verification also uses installed Chrome, the local checkout of licensed external clips and free ports 8000 and 5173. Local model binaries, frame derivatives and raw data are excluded from Git.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-phase2.txt
python -m pip install fastapi "uvicorn[standard]" python-multipart pydantic httpx pyyaml psutil pytest pytest-asyncio ruff
python -m pip install -e .
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
npm.cmd ci --prefix frontend
```

On a new checkout, obtain the primary data and the original 49 exports first. This Phase III run reused these files. Keep the included historical aggregate CSV for exact reproduction.

```powershell
python -m runform.ml.posture_data
python -m runform.ml.posture_verify
python -m runform.ml.posture_extract --workers 2
```

Run the remaining stages in order. A one-worker cache or probe run can be used on memory-constrained systems. The baseline command also supports verification alone by omitting the reproduction flag.

```powershell
python -m runform.ml.phase3_baseline --reproduce
python -m runform.ml.phase3_cache --workers 4
python -m runform.ml.phase3_cache --workers 1
python -m runform.ml.phase3_audit
python -m runform.ml.phase3_models
python -m runform.ml.phase3_probes --workers 2
python -m runform.ml.phase3_reference
```

The external test uses the six local originals listed in the source register. To populate missing files on a new checkout, use their recorded URLs. The test script verifies each digest. The figure command consumes the completed result tables.

```powershell
$mediaRoot='data/online_clip_tests'
New-Item -ItemType Directory -Force "$mediaRoot/inputs" | Out-Null
foreach ($clip in (Import-Csv "$mediaRoot/sources.csv")) {
    $destination=Join-Path $mediaRoot $clip.file
    if (-not (Test-Path -LiteralPath $destination)) {
        curl.exe --fail --location --output $destination $clip.download_url
        if ($LASTEXITCODE -ne 0) { throw "External clip download failed" }
    }
}
python scripts/phase3_external.py
python -m runform.ml.phase3_figures
```

Run the software and application checks from the root. This workspace supplied XGBoost via `$env:PYTHONPATH=(Resolve-Path data/phase2/tooling).Path` and used the local Ruff executable at `data/processed/running_posture/tools/bin/ruff.exe`. A clean installation using the pins supplies both packages directly.

```powershell
$env:RUNFORM_MOTION_MODEL='data/models/trained/baselines/runform-motion-1/running_posture.joblib'
$env:RUNFORM_MOTION_SHA256='50f5a5dc7fb6c162c02990d41530b43c2f6ea78fb3d024caf7de8955f4bf60fb'
python -m pytest --tb=short -ra
ruff check src tests app scripts/check_motion_api.py scripts/check_phase3_browser.py scripts/phase3_external.py
npm.cmd --prefix frontend run lint
npm.cmd --prefix frontend run build -- --configLoader native
npm.cmd install --prefix data/processed/running_posture/browser --no-save --no-audit --ignore-scripts playwright-core@1.56.1
python scripts/check_motion_api.py --camera
python scripts/check_phase3_browser.py
```

For interactive use, start `python -m uvicorn runform.api:app --host 127.0.0.1 --port 8000` in the configured terminal, then `npm.cmd --prefix frontend run dev -- --configLoader native` in another. Open localhost:5173. The smoke test starts and stops its own local services. There is no hosted deployment.

## Remaining human work and research limits

One independent reviewer must open the prepared local file `data/processed/running_posture/blind_review/index.html`, mark eight joint locations or visibility decisions on each of 24 frames across four recordings, review four 5 s event windows and count visible steps across each full 29 s clip. Save the confirmed export next to the interface and run the command below. The reviewer can complete this using the existing videos. [Detailed instructions and exact frame list](reference_validation.md) · [Current result](reference_validation_results.json)

```powershell
python -m runform.ml.phase3_reference --review data/processed/running_posture/blind_review/review.json
```

Projected angle agreement, gait event timing error and cadence error require those independent observations. Even then, a four-clip pilot offers limited precision. Clinical validity, verified participant-level generalization and form classification would require different reference evidence. Camera roll, occlusion, mirrored laterality, pace, shared filtering, selection by track quality and changes in recording conditions can all affect the reported measurements and scores.
