# SRKD synthetic-domain validation

**Observed SRKD sample size is zero.** The official file route returned 503 and no original archive was supplied. Detection coverage, reference availability, MAE, RMSE and bias are undefined for every metric. The deposited description specifies 92,824 rendered images, motion-capture-driven animations, 30 anatomical keypoints and COCO JSON. Actual category ordering, visibility values, image linkage, performer IDs and motion IDs await archive inspection. [Official dataset](https://doi.org/10.57745/Y2Y2QD) · [File access and checksum](phase4_dataset_access_report.md)

The notebook requires the published whole-file checksum before processing a remote or manual ZIP. It reads the chosen COCO member directly, displays category names and grouping-field coverage, and maps normalized anatomical names rather than integer positions. COCO visibility 0 denotes unlabeled, 1 labeled but occluded, and 2 labeled and visible. The benchmark uses only in-bounds v=2 points. Confirm this convention against the archive documentation. Preserve the original IDs and inspect filenames or external manifests for grouping metadata if explicit fields are absent.

| Projected measure | Required points on each image |
|---|---|
| Left/right knee internal angle | Hip, knee, ankle on the same side |
| Left/right trunk–thigh angle | Shoulder, hip, knee on the same side |
| Left/right elbow internal angle | Shoulder, elbow, wrist on the same side |
| Trunk lean from image vertical | Hip and shoulder midpoints with both sides visible |

The still-image benchmark uses original pixel coordinates. Positive lean points to image right. Conversion to forward lean requires independently known facing direction. Anatomical interpretation of projected angles requires compatible camera views. Unknown views can support an image-plane geometry comparison only. These are single-image measurements without the video pipeline’s temporal filtering.

The evaluator selects up to 500 single-annotated-person, non-crowd images uniformly with fixed seed 42 from the selected COCO file. This samples images and can overweight long sequences. MediaPipe runs independently on decoded pixels. Estimated landmarks need visibility ≥0.5 and presence ≥0.5 when supplied. Each triple needs segments at least two pixels long. For each metric the output includes sampled, reference, estimated and matched counts, any-pose detection fraction over sampled images, and degree-valued mean absolute error, root mean square error and signed bias (estimate minus reference) over matched pairs. Estimate coverage can be computed as estimates/images. Errors and coverage must be interpreted together.

Before splitting, verify which fields track an actual performer and underlying animation. Group all views and perturbations of one motion together and keep the same performer in one partition when studying unseen performers. Group connected records if motions or performers are shared across renderings. If identifiers cannot be verified, restrict conclusions to exploratory rendered-image performance.
