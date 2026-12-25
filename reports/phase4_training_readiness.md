# Readiness for supervised quality-to-error estimation

| Source | Current independent targets | Permissible use now |
|---|---:|---|
| Pipelines running trials | 0 verified videoâ€“optical pairs | Acquisition and camera/clock alignment study |
| SRKD | 0 inspected images locally | Checksum-gated synthetic benchmark prepared |
| RunForm blind pilot | 0 human labels, 24 frames available | Independent annotation and subsequent pilot agreement |

**No source currently supplies validated local rows for supervised fitting.** Preserve separate real and synthetic evaluation tables. A successful SRKD evaluation can supply synthetic targets after mapping, visibility and grouping checks. Real-world error calibration requires real independent observations.

## Proposed LightGBM table

One row per source version, recording/image, view, frame, side and metric. Keep failed estimates as availability observations. Use only finite independently paired rows to fit angular error regression.

| Fields | Meaning |
|---|---|
| source_dataset, source_version, domain, reference_method | DOI/version and provenance, real or synthetic, optical projection, human pixels or rendered keypoints |
| participant_id, motion_id, recording_id, image_id, frame_id, timestamp_s, variant_id | Stable source IDs and presentation time, nullable if unknown. Retain grouping links across derived images. |
| camera_view, facing, side, metric, geometry_version | Projection, angle vertex and sign convention. Record evidence for view and facing. |
| brightness, contrast, blur | Mean and SD of 8-bit grayscale intensity and variance of the grayscale Laplacian (larger generally sharper). Record resolution, resizing, kernel and enhancement settings. |
| pose_detected, pose_visibility, landmark_confidence | Detection flag, fraction of required points passing visibility, per-point visibility/presence where available. Retain missing confidence as null. |
| estimated_angle_deg, reference_angle_deg, absolute_angular_error_deg | Predictor output, independent compatible reference and absolute difference. Compute only on matched valid pairs. Reference and residual are unavailable at inference. |
| estimate_valid, reference_valid, measurement_valid, rejection_reason | Separate coverage flags plus joint compatibility, sync, bounds and occlusion checks. |
| group_id, partition, split_version | Verified grouping unit and immutable fit/calibration/test assignment. Unknown linkage stays unassigned. |

Use only inference-time quality features and, if prespecified, the estimated angle for prediction. Keep identity, partition, reference annotation and realized errors out of the input features. Record per-metric coverage as well as error and report performance per participant before aggregation. The current image benchmark exports pairs and summaries; the table above is the schema for a future joined training export.

## Conformal scope

Define the estimand before splitting. For simultaneous coverage over a fixed set of frames for a new participant, use one maximum residual per calibration participant under a common sampling protocol. For a randomly selected single frame from a new participant, one independently sampled frame per participant under the deployment protocol gives a different, narrower coverage target. Freeze quality thresholds, fitting, frame selection and hyperparameters before using calibration labels. A gate can change the population of accepted predictions. State whether the claim is marginal over all participants or over an exchangeable accepted population, and report abstention.

With n exchangeable participant scores and target coverage 1âˆ’Î±, use the ordered score at ceil((n+1)(1âˆ’Î±)). If the rank exceeds n, a finite distribution-free cutoff is unavailable. Minimum calibration counts for a finite bound are 4 at 80%, 9 at 90% and 19 at 95%. With 18 reported primary participants, nine calibration subjects at 90% would leave only nine for fitting and testing together. Four pilot recordings with provisional identities cannot establish participant-level coverage. Multiple frames or synthetic perturbations from one person add no independent calibration participants. [Split conformal tutorial](https://conferences.cirm-math.fr/wp-content/uploads/2025/02/CIRM_tutorial_1.pdf)

Defensible options are to collect more independent participants, prespecify a lower coverage level with adequate calibration and held-out testing, or use grouped cross-validation for descriptive error estimation while deferring a coverage guarantee. Report uncertainty at the participant level. Calibrating on synthetic renders requires a synthetic deployment claim unless transfer assumptions are independently supported.

## Paired cloud pilot update

The P01/RUN_01/A1 video and optical file have now been inspected and a 20-frame MediaPipe sample processed. Independent aligned labels remain at zero because calibration and synchronization are unresolved. Candidate participant and trial IDs are parsed from filenames and require source-manifest confirmation.

The paired export adds trial_id, camera_id, frame_id, timestamp_s, metric, side, brightness, contrast, blur, pose_visibility, pose_detected, estimated_angle_deg, reference_angle_deg, absolute_angular_error_deg, estimate_valid, reference_valid, alignment_valid, measurement_valid, rejection_reason and partition. source_dataset carries the versioned DOI. Camera views and derived variants must share the participant partition. The notebook exports only measurement_valid, alignment_valid and reference_valid rows from hash-verified completed trials. All partition assignments default to unassigned.

Calibration and independent reference values belong to the label-generation workflow. Quality-to-Error predictors may use inference-time quality and estimates only. No new fitting has run. See [cloud configuration](phase4_cloud_acquisition.md) and [pilot evidence](phase4_paired_pilot.md).
