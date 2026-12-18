# RunForm · Feature engineering and model scope

[Availability and spread](feature_availability.csv) · [Spearman matrix](feature_correlation.csv) · [Pair denominators](feature_pair_counts.csv) · [Ablations](feature_ablation.csv)

## Measurement conventions

The audit uses the 35 eligible development clips in 16 provisional groups. The [geometry implementation](../src/runform/pose/biomechanics.py) works in projected image pixels. At vertex B the internal angle is the arccosine of the normalized dot product of BA and BC in degrees. The knee uses hip, knee and ankle. The trunk–thigh angle uses shoulder, hip and knee. The elbow uses shoulder, elbow and wrist. Short or missing segments do not define an angle. The legacy key `right_hip_angle` denotes a projected trunk–thigh angle. Three-dimensional anatomical hip motion cannot be recovered from it.

Lean uses the hip-to-shoulder midpoint vector, with a supported single-side fallback. The signed angle from image vertical is positive toward the facing direction. Camera roll and out-of-plane motion change it. Hip displacement is upward from the clip median, divided by median projected torso length. Camera movement can resemble body motion. Neither speed nor metric stride length is estimated.

The six core inputs are the mean and population standard deviation of `right_knee_angle`, `right_hip_angle` and `forward_lean`. Temporal SD measures spread over frames and loses their order. Peak-to-peak range is sensitive to isolated errors. The 10th and 90th percentiles describe less extreme positions. Knee flexion equals 180° minus the internal angle and is reserved for phase curves. Stance and swing fractions are complementary. These redundant forms are excluded from the model. The audit counts them where relevant to existing descriptive outputs.

## Availability

A measured value can have sparse support. For frame channels the audit requires ≥80% coverage per clip before computing across-clip statistics. Timing and phase variables require accepted events or curves. Empty cells represent unavailable evidence. The CSV gives raw missing counts, coverage-qualified counts, distinct values, medians and sample SD across supported recordings. No missing value is filled with zero.

| Statistic | Supported clips | Groups | Median | Across-clip SD |
|---|---:|---:|---:|---:|
| Right knee mean (°) | 35 | 16 | 133.58 | 7.36 |
| Right knee SD (°) | 35 | 16 | 17.46 | 4.03 |
| Right trunk–thigh mean (°) | 35 | 16 | 154.31 | 9.76 |
| Right trunk–thigh SD (°) | 35 | 16 | 13.31 | 4.13 |
| Forward lean mean (°) | 35 | 16 | 11.61 | 5.41 |
| Forward lean SD (°) | 35 | 16 | 2.38 | 1.30 |
| Right elbow mean (°) | 35 | 16 | 94.58 | 10.78 |
| Right elbow excursion (°) | 35 | 16 | 77.51 | 23.57 |
| Vertical hip SD (torso lengths) | 35 | 16 | 0.0557 | 0.0332 |
| Left knee mean (°) | 19 | 8 | 144.41 | 9.02 |
| Left elbow mean (°) | 0 | 0 | — | — |
| Cadence (steps/min) | 19 | 11 | 170.27 | 32.61 |
| Mean stance (s) | 19 | 11 | 0.233 | 0.046 |
| Mean swing (s) | 19 | 11 | 0.467 | 0.072 |
| Mean cycle hip excursion (torso lengths) | 19 | 11 | 0.174 | 0.039 |
| Right elbow cycle excursion SD (°) | 12 | 7 | 3.90 | 2.83 |
| Phase-aligned knee waveform RMSE (°) | 3 | 3 | 10.61 | 6.49 |

Only seven clips yielded any left elbow estimate. None passed the coverage rule. Right elbow cycle variability requires at least two available right cycle excursions. Phase differences compare same-foot contact-aligned mean flexion curves on a common phase axis. Instantaneous opposite-leg differences would confound normal alternating motion with asymmetry.

Pairwise Spearman coefficients require five complete observations and nonconstant ranks. Range versus SD gave approximately 0.603 for right knee, 0.723 for trunk–thigh, 0.867 for lean and 0.718 for right elbow. Sparse pairs and repeated recordings restrict interpretation. These exploratory associations were never used for automated feature selection.

## Decision

**Tier A** uses the six original inputs. The fixed expansion adds right elbow mean and normalized vertical hip SD to represent arms and vertical motion without requiring gait events. All 35 clips support the expansion, but only 34 have both qualifying halves. The expanded forest was less stable (0.625 versus 0.810). The expanded autoencoder reached 0.817 on fewer pairs. The [comparison](phase3_completion.md) provides insufficient evidence to change the model.

**Tier B** provides conditional descriptions only. Timing covers 11 groups, arm consistency seven and bilateral phase comparisons three across just two folds. There is no independent event reference. Fitting another model on this selected subset would provide little evidence about reliability in the remaining recordings. No quality measurements, filenames, identity tokens or source metadata enter either model configuration. All thresholds here are engineering support rules. None define ideal running form.
