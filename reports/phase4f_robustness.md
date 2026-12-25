# Phase 4F • Local robustness pilot

The existing Phase 4E tables supplied the cohort and sample selection. No new labels, training or threshold changes were used. All results describe algorithm behavior. Clean estimates are a paired baseline only. Agreement cannot establish the correctness of a running-form judgment.

## Failure investigation

The [42-recording diagnostic table](phase4f_rejections.csv) uses cached full-length observations and the existing episode and transition checks. Blank downstream checks mean the recording did not reach that stage.

- Thirteen recordings failed the multiple-person gate (nine primary, four external). Their multiple-pose frame counts ranged from 44 to 428. These are detector outputs. The actual number of people has not been manually confirmed.
- Two external controls lacked a usable side view or direction. Two primary recordings had no eligible stance episodes.
- The other 25 primary videos produced 1,292 candidate episodes and no accepted chains. Of 1,267 adjacent transitions, 511 failed the flight-duration check, 484 step duration, 471 alternation, 450 visible flight, 280 stance duration, 149 foot observations and 98 regularity. Zero failed the sampling check. Checks overlap. Every one of these 25 clips had some step and flight duration failures. Twenty-one had visible-flight failures. No single failure explains the whole group.

The [contact trace](phase4f_elbows.csv) covers 628 accepted strides. Right elbows were available at 328/328 right contacts, left elbows at 2/300 left contacts. All recordings contributing strides were classified as right-facing. All 298 missing elbows failed the elbow visibility threshold. In 296 cases the wrist also failed visibility. All shoulders passed. This is a side-dependent availability problem. Occlusion, viewpoint and tracking behavior remain possible explanations. Do not pool sides as if completeness were equal. Keep the existing gates and compare opposite camera views or independently annotated frames before changing them.

## Paired experiment

The first 120 decoded frames of each of two deliberately selected recordings from Ian Chester Tabumpama's [Running Posture Analysis Dataset v1](https://doi.org/10.17632/9cr3fjhrzy.1), CC BY 4.0, were processed serially. Clip A starts with fd2b2e and had multiple usable early strides. Clip B starts with 3d2aab and had failed the sequence checks. These are recording identifiers. Selection and the tiny sample preclude population comparisons.

Each condition started a fresh MediaPipe detector. The script modified only the resized inference image after normal frame preparation. Timing and image dimensions were preserved without re-encoding. Darkening multiplied 8-bit intensities by 0.35. Blur used a 13×13 Gaussian kernel with sigma 3 pixels. Enhancement used the existing default low-light boost or unsharp mask on the degraded image. Original image-quality diagnostics precede these transforms and were excluded from the comparison.

| Condition | A strides | A cadence, steps/min | B strides | A + B wall seconds | Available angle samples / 1,200 |
|---|---:|---:|---:|---:|---:|
| Clean | 6 | 172.80 | 0 | 12.73 | 847 |
| Dark | 7 | 170.27 | 0 | 12.65 | 837 |
| Dark + boost | 7 | 170.27 | 0 | 16.82 | 844 |
| Blur | 0 | — | 0 | 14.51 | 869 |
| Blur + sharpen | 0 | — | 0 | 18.68 | 862 |

Each condition has 240 frames across two videos and five frame-level signals (lean and bilateral knee flexion and elbow angles). Each of the 1,200 frame passes across all conditions detected a pose. Seven of ten runs could not establish alternating contacts with visible flight. All five B runs withheld cadence. Neither video supplied a valid left elbow in any pilot condition. Right elbow and trunk lean each remained available on every frame. Extra detected strides could reflect timing changes or errors. No event labels establish which count is correct.

[Run timings](phase4f_runs.csv) include decoding, enhancement, inference, analysis and temporary ZIP export. The first complete pass took 75.384 summed seconds. A separate local Jupyter run took 43.798 summed seconds. The runtime varied considerably, so single-pass timings are descriptive only. The final [job error file](phase4f_failures.csv) is empty. An initial development run stopped during serialization. After correcting that issue, all ten jobs completed.

## Consistency on common frames

The [three-way table](phase4f_common_frames.csv) compares absolute changes from the clean prediction on identical clip, frame, side and metric observed in all three versions. Before and after are mean absolute changes in degrees. Pooling weights each observed metric-frame equally. [Pairwise comparisons](phase4f_consistency.csv) separately include every clean–variant intersection and give signed change and 95th percentile absolute change. Neither table uses independent references.

| Degradation | Common samples | Before enhancement | After enhancement |
|---|---:|---:|---:|
| Dark | 811 | 3.409° | 2.883° |
| Blur | 824 | 3.742° | 3.522° |

The aggregate hides differences. On 95 shared left-knee samples darkening changed estimates by 5.48° on average and boosting changed them by 6.25°. Sharpening reduced pooled change but recovered no lost strides. There is insufficient evidence to enable enhancement by default.

## Reproduction and Colab

Local reference environment used Python 3.11.5, MediaPipe 1.0.1, NumPy 2.3.1 and OpenCV 5.0.0. Each condition JSON records versions, platform, source and script fingerprints, model hash, frame timestamps and measurements. Use a fresh output directory when the underlying RunForm code changes. The runner temporarily patches frame preparation inside a serial research process. Do not run it inside the application server or concurrently in one interpreter.

From the project root with the existing data and RunForm environment:

```powershell
python -m scripts.phase4f_diagnostics
python -m scripts.phase4f
python -m scripts.phase4f_summary
python -m scripts.phase4f_bundle
python -m pytest -rs
```

The default pilot resumes existing checkpoints. For fresh inference use `python -m scripts.phase4f --output data/processed/phase4f/repeat`. The summary command uses the default pilot folder. For another folder call `scripts.phase4f_summary.summarize` with input and output Path objects. Diagnostics require the existing Phase 3 and Phase 4E caches. The cloud pilot only needs the bundle.

1. Upload `data/processed/phase4f/phase4f_colab.zip` to your private Google Drive under My Drive/RunForm. Open [Phase4F_Robustness.ipynb](../notebooks/Phase4F_Robustness.ipynb) in Colab with a CPU runtime.
2. Run in order, authorize Drive mounting, and leave pilot mode selected for the first pass. The ZIP includes local code, the detector, registry and both pilot videos. No GitHub push is required.
3. For the next experiment set MODE to subset, COUNT to 6, FRAMES to 120 and EXECUTE to False. Run the selection cell. Supply the listed original UUID-named MOV files under My Drive/RunForm/videos with lowercase .mov extensions. Set EXECUTE to True only when ready. Use 870 frames for full-length Mendeley clips. The notebook checks source hashes and writes compact results in the configured Drive folder. Keep environments separate if package versions change.
4. Inspect runs.csv, failures.csv and consistency.csv. Resume by rerunning unchanged settings. Collect independent reviewer returns through the separate [Phase 4D pilot](phase4d_milestone.md).

**Executed locally** — full diagnostics, two fresh ten-condition passes including the notebook against the extracted ZIP, a checkpoint reuse run, and six-recording selection dry run. All ten time series and accepted stride counts matched across the two fresh passes. The test suite passed 146 tests with one optional XGBoost skip. The Phase 4D pilot ZIP retained its original SHA-256.

**Unexecuted** — hosted Colab package installation, Drive I/O, interruption recovery on Drive, six-video inference and any full-cohort degradation study. Colab dependency versions may differ. No independent reviewer results were available.
