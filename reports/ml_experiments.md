# Movement-pattern stability in treadmill running video

**M.Tech technical report · 16 December 2026**

## Research question and design

Can a model fitted without posture labels consistently rank movement-pattern deviations in two halves of a held-out running recording? RunForm processed the public [Running Posture Analysis Dataset v1](dataset_audit.md) with pretrained MediaPipe Pose Landmarker Lite. The experiment contributes a reproducible comparison of unsupervised scoring methods. There is no independent reference for abnormal posture, injury or clinical outcomes.

Of 93 videos, 44 lacked a usable grouping convention. The other 49 produced 42,630 frame rows and 1,406,790 landmark rows, including explicit invalid samples. Two clips failed the single-runner requirement. The 47 eligible profiles included 29 with accepted experimental gait cycles and 18 with measurements alone. All 47 faced right. The six inputs were mean and population SD of projected right knee angle, right trunk–thigh angle and forward lean. The [protocol](../docs/running-posture-study.md) describes the camera and quality gates.

Five of 21 provisional filename groups were held out before eligibility filtering. The models used 35 development clips from 16 groups, with scaling fitted inside each of four validation folds. Each final model then used those 35 clips only. All 12 held-out clips from five other groups passed the gates. Coverage was 12/12 on this restricted test, 47/49 among processed clips and 47/93 across the deposit. Participant identities were unavailable, so these splits establish separation by recording and filename group only.

## Results

The primary statistic is Spearman rank correlation (ρ) between scores on the first and second 14.5 seconds. Each clip contributes one pair. The development value is an unweighted mean across four held-out folds. Latency measures the median of 50 warm calls on one feature row. It excludes loading, pose extraction and explanations.

| Method | Development ρ | Test ρ | 10% masked vs original ρ | Alternate seed vs original ρ | Median ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| PCA reconstruction | 0.663 | 0.965 | 0.993 | 1.000 | 0.183 |
| **Isolation Forest** | **0.810** | 0.804 | 0.979 | 0.944 | 5.317 |
| Bottleneck autoencoder | 0.613 | 0.909 | 0.944 | 0.545 | 0.174 |

Isolation Forest ranked highest in development. PCA and the autoencoder both ranked higher on the final test. The original selection stands. Omitting one test group at a time without retraining produced forest correlations from 0.683 to 0.933. The ranking is sensitive to the composition of this small sample. Identical-seed refits reproduced all test scores exactly in this environment.

![Half-score stability across folds and held-out recordings](figures/motion_stability.png)

## Sensitivity and interpretation

- Removing the three variability features reduced forest stability to 0.665 in development and 0.720 on test. The paired halves share upstream filtering and recording conditions, so these results do not show between-session repeatability.
- Removing 10% of frame positions after tracking retained all 12 test clips. Adding two training SDs to mean lean increased all 12 forest scores by a median 0.0515. A numerical perturbation does not establish a posture fault.
- The forest score had ρ = −0.280 with overall landmark coverage. Torso coverage was constant in the test set. Ten test clips had accepted cycles and two did not. There is too little variation to infer cycle effects or assess different camera views.
- The median forest deviation was 0.4512 on test and 0.4483 on training. A high score indicates less typical measurements relative to this sample. No operating threshold was fitted.
- [Exact interventional SHAP](motion_shap.json) evaluated all 64 feature subsets against all 35 development rows. The common baseline was the mean training score of 0.46949. Baseline plus the six contributions reproduced each test score. Right knee angle SD had the largest mean absolute contribution (0.01468 score units), followed by mean right knee angle (0.01027) and mean lean (0.01014). Correlated features and unrealistic combinations limit attribution. These are model sensitivities, with no causal or clinical interpretation.

![Held-out scores with the six measurements in training standard deviations](figures/motion_reference.png)

G1–G5 index provisional test groups. μ and σ denote within-clip mean and population SD. The heatmap shows standardized measurements, separate from feature attribution.

## Limits and audit trail

Only automatic right-facing treadmill profiles were represented. Camera tilt, speed, environment, tracking artefacts and repeated recordings may influence scores. The reference population has no established ideal-form status. The experiment provides no basis for binary or multilabel classification metrics, rule-based accuracy comparisons or injury prediction. A verified crosswalk, independent annotations and new participants at other sites would be required for such claims.

An initial implementation dispatched PCA through its log-likelihood method. After seeing the first output, we corrected it to the specified standardized reconstruction MSE, added a numerical regression test and reran all methods. The split, candidate configurations, selection criterion and selected forest artifact digest remained unchanged. The test data were observed during that correction. A future confirmatory study should use a fresh holdout.

[Comparison CSV](model_comparison.csv) · [Per-fold, per-recording and configuration JSON](evaluation_results.json) · [Verification log](verification.md) · [Vector stability plot](figures/motion_stability.pdf) · [Vector measurement plot](figures/motion_reference.pdf)
