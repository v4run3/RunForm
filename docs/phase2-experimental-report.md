# Phase II preliminary experimental report

## Data and protocol

The local pilot used the PLOS supplementary side and rear 3 m/s treadmill-running clips and the PLOS treadmill walking clip. Their source URLs, licenses, original checksums and contributors are in the [media manifest](../data/online_clip_tests/sources.csv). The runner IDs for the pilot are unresolved, so the number of independent runners is unknown. The walking clip is descriptive only and lacks a compatible matched side view for measuring the specificity of the current gait detector.

The same local CPU pipeline and MediaPipe Pose Landmarker Lite processed each source in original mode and with the optional automatic enhancement policy. Original and enhanced samples used the same view selections. Analysis durations include measurement export and exclude subsequent Parquet conversion. The runs shared the machine with other tasks and did not use a controlled timing design.

| Clip | Decoded frames | Valid pose coverage, original → auto | Enhanced frames in auto | Accepted cycles in either run | Runtime original / auto |
|---|---:|---:|---:|---:|---:|
| 3 m/s rear | 301 | 79.4% → 79.4% | 0 | 0 | 27.01 / 12.09 s |
| 3 m/s side | 299 | 0.0% → 0.0% | 0 | 0 | 23.28 / 10.18 s |
| Walking | 1,063 | 76.3% → 76.5% | 204 | 0 | 63.04 / 32.06 s |

The side clip triggered the single-runner guard. The rear and walking clips could return supported projected measurements. This comparison describes coverage and observed time only. Two clips had no enhanced frames, and the timing differences do not establish a speed effect.

## Projected angle spot check

Six rear-view frames were inspected on the unannotated publisher video with an image-coordinate grid. This was a single visual spot check by Codex, with approximate shoulder and hip centers. The samples include two frames deliberately chosen from a previously identified tracking failure. No MediaPipe overlay was used to place the reference points. This is not a blinded clinical assessment or a representative runner sample.

| Rear-view lateral lean | Matched / reviewed | MAE | RMSE | Mean bias, RunForm minus visual reference |
|---|---:|---:|---:|---:|
| Unfiltered landmarks after validity checks | 2 / 6 | 2.54° | 2.54° | +0.09° |
| Smoothed landmarks after validity checks | 2 / 6 | 1.43° | 1.75° | −1.02° |

RunForm withheld the other four samples. The numeric comparison is too small to establish an accuracy improvement. It demonstrates that both error and coverage are measurable with equivalent 2D definitions. Reproduce it with [the visual coordinates](../configs/phase2/pilot_rear_visual_points.csv):

```text
python -m runform.ml validate REAR_MEASUREMENTS.zip data/phase2/results/visual-reference --manual-rear-points configs/phase2/pilot_rear_visual_points.csv
```

The visualization and tabular outputs are written to `data/phase2/results`. They include camera coverage, feature distributions, correlations, paired ablation data, and reference agreement in CSV, JSON, high-resolution PNG and vector PDF as applicable. Generated outputs and participant media are ignored by Git.

## Independent validation and training status

- The pinned Zenodo release yielded checksum-verified metadata/code archives and two CRC-validated participant-13 TRCs. The parser verified 14,455 samples in `Walk_2km.trc` and 14,596 in `Walk_8km.trc`, with 39 named markers, meter coordinates, and a 120 Hz rate in both. The public archive listings do not provide corresponding RGB, so optical-to-RunForm error and force event error were not calculated.
- The decoded footage was insufficient to make an exhaustive independent IC/toe-off table for the running pilot, especially when the foreground bystander covers the far foot. No event accuracy, cadence error or cycle-detection coverage is claimed. Zero accepted cycles on the three clips is an extraction result.
- No independently verified form labels or athlete-separated reference test set were obtained. All proposed classifiers remain unavailable. Automated tests exercise six-model training and export with artificial software fixtures in a temporary folder. These fixtures provide no experimental performance evidence.
- Apply to the BioCV archive for a synchronized running and walking subset, or obtain verified paired RGB/calibration and reference intervals elsewhere. Obtain StrideVision's participant-linked videos, independent annotation rubric and reuse terms, or commission independent labels using the guide. Use development runners to assess gait gates before measuring held-out event and form performance.
- Notebook code cells and the shared workflow were verified locally. A hosted Google Colab training run was not executed.
