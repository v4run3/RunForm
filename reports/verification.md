# Local verification · 16 December 2026

Windows, Python 3.11.5, Node 24.11.0, Vite 8.2.2. Commands ran from the repository root except npm commands in `frontend`. The [protocol](../docs/running-posture-study.md) includes the environment and digest. The following lines are captured results or condensed command summaries. No external deployment, physical camera trial or clinical validation was performed.

## Acquisition and extraction

- The sandboxed curl request failed to connect. Authorized network access retrieved version metadata. Python urllib and individual video URLs returned HTTP 403. The official ZIP GET succeeded. The archive and inventory were fetched with curl and verified with `runform.ml.posture_data.unpack()`. A final `python -m runform.ml.posture_data` run refreshed the public metadata, reused the ZIP, returned exit 0 and printed `Verified all 93 recordings.`
- `python -m runform.ml.posture_verify` exited 0. The full local log contains 93 records of 870 video frames.
- `python -m runform.ml.posture_extract --workers 4` first hit `PermissionError: [WinError 5] Access is denied` creating process pipes. An authorized retry through a PowerShell tee pipeline wrote all 49 reports but returned shell status 1. MediaPipe printed feedback tensor and projection warnings. No terminating Python exception appeared in the retry log. The exact shell failure cause was unresolved.
- A separate cache check printed `All cache keys verified`. `python -m runform.ml.posture_extract --workers 1` reused the caches and exited 0. `python -m runform.ml.posture_features` exited 0 after checking video identity, frame indices, landmark alignment, coverage and agreement with clip statistics. Partition row counts before exclusions were 9, 10, 9, 9 and 12 (test). Two entries reported `The analysis did not establish a stable single-runner track.`
- An initial software fixture passed with an L-BFGS convergence warning. The autoencoder was changed to Adam before fitting the real dataset. The seven motion tests then passed with convergence warnings promoted to errors. Training also treats these warnings as errors.

## Modeling and serving

- `python -m runform.ml.posture_trial` and `python -m runform.ml.posture_figures` exited 0. The first run exposed the PCA scorer issue described in [the report](ml_experiments.md). The corrected run selected the same forest. [Final score table](model_comparison.csv) and [experiment JSON](evaluation_results.json).
- `python -m runform.ml.posture_explain` exited 0 and printed `SHAP additivity verified for 12 recordings.`
- `python scripts/check_motion_api.py` exited 0. The original test video was decoded again by FastAPI with the trusted model enabled. The score matched the offline result and its saved report. Output was `POST 200 GET 200 8920eb92-5fcb-45d6-b899-b24135fb656d Isolation Forest 0.4284779959384519 6 inputs`.

## Regression checks

The existing local XGBoost 3.1.3 installation was added to the Python path to exercise the optional baseline fixture. The pinned research requirements also provide XGBoost. The test suite ran before integration (118 passed in 13.67s) and after integration.

```powershell
$env:PYTHONPATH=(Resolve-Path data/phase2/tooling).Path
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
python -m pytest --tb=short -ra
```

```text
........................................................................ [ 61%]
..............................................                           [100%]
118 passed in 9.32s
```

Ruff was absent and the sandboxed pip request failed. Installed Ruff 0.17.7 under the ignored research tools folder with authorized network access. `ruff check src tests app scripts/check_motion_api.py` returned `All checks passed!`

```text
> npm.cmd run lint
> frontend@0.0.0 lint
> oxlint

> npm.cmd run build -- --configLoader native
> frontend@0.0.0 build
> vite build --configLoader native
vite v8.2.2 building client environment for production...
✓ 1815 modules transformed.
dist/index.html                   0.59 kB │ gzip:  0.35 kB
dist/assets/index-D33gB5gh.css   23.22 kB │ gzip:  5.56 kB
dist/assets/index-Vi427kr6.js   277.82 kB │ gzip: 83.28 kB
✓ built in 864ms
```

Both npm checks exited 0. An additional Vite development SSR harness failed with `module is not defined`. A production Vite SSR bundle plus React renderToStaticMarkup succeeded with the cached real report and three availability variants. Output was `Rendered available, unavailable and both legacy report formats.` This checks markup only. Browser interaction and layout were not manually tested.
