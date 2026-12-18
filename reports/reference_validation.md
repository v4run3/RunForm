# Independent measurement review

**Awaiting human review.** Zero of 24 frames have independent joint marks. There are no completed event windows or step counts. [Results](reference_validation_results.json) therefore leave accuracy null. The available legacy rear-view spot check does not supply independent sagittal angles or a synchronized contact reference for these recordings. Pose estimates and model consistency cannot substitute for a reviewer.

## Prepared pilot

The [sampling and evaluation code](../src/runform/ml/phase3_reference.py) selected four development recordings from distinct provisional groups. Within clips with and without accepted cycles it sampled low and high landmark support, excluding previously selected groups. Each clip was divided into six time blocks. Targets nearest the 10th, 90th, 50th, 25th, 75th and 40th observed knee angle percentiles in successive blocks sample a range of motions without asserting known gait phases. This purposeful selection depends on model output and cannot estimate unbiased population errors.

[Blank joint template](reference_frames.csv) · [Blank event template](reference_events.csv) · [Interface source](../scripts/blind_review.html)

| Local recording | UUID | Zero-based target frames |
|---|---|---|
| 1 | a0071a49-5725-40a3-aa71-ca0a0ef66423 | 16, 153, 371, 435, 585, 818 |
| 2 | 52ffe00c-c6d8-47dd-b41c-3a7dcc62984d | 51, 268, 398, 437, 597, 788 |
| 3 | 563d9659-f74d-4ae6-8e8d-ca23650a11bd | 103, 185, 301, 493, 580, 845 |
| 4 | 0e5900c5-28be-4f48-ad93-5a41764dc85b | 51, 212, 334, 502, 702, 747 |

## Reviewer instructions

Open **`data/processed/running_posture/blind_review/index.html`** in Chrome. This file is already prepared locally. It reads 870 JPEGs per UUID from sibling folders. Only target frames need full-resolution coordinates. On another machine with the source and caches, run `python -m runform.ml.phase3_reference` first. Do not open the analysis overlays, prediction tables or gait results before annotation.

1. For a minimum pilot, one independent reviewer should complete six frames per recording. At each target, click the apparent joint center for the anatomical right shoulder, hip, knee, ankle, elbow and wrist, then left shoulder and hip. Use the runner's side. Choose **Invisible** if the joint or side is uncertain. This is 192 decisions across 24 frames. Coordinates refer to original pixels from the top left, x rightward and y downward. Frame 0 is the first decoded frame.
2. Step through frames 300–449 inclusive in each recording (10 ≤ time < 15 s, 600 frames total). Inspect neighboring frames for context. Mark every visible initial contact at the first apparent shoe–belt contact and toe-off at the first frame fully clear. Select the appropriate foot before marking. Check the exhaustive box only if both sides can be followed throughout. Leave it unchecked when ambiguous.
3. Count all left and right initial contacts during each full 29 s recording (116 s of source time in total). Enter a single combined count per recording. Leave uncertain counts blank. Use the frame clock rather than playback speed.
4. **Save progress** downloads a resumable JSON. Use **Confirm review and export** when finished. Save the resulting `review.json` alongside the generated `index.html`. Keep reviewer files local. The evaluator consumes JSON. The CSV templates document the assignment and conventions.

```powershell
python -m runform.ml.phase3_reference --review data/processed/running_posture/blind_review/review.json
```

## Planned analysis

The evaluator checks recording and frame identities, bounds and missingness. It applies the [same geometric definitions](feature_audit.md) to independently marked pixels. For knee, trunk–thigh, forward lean and elbow, it reports scheduled, reference-available, estimate-available and matched counts. It calculates MAE, RMSE and signed bias (RunForm minus reviewer) in degrees on valid pairs. The main comparison uses filtered measurements. Per-recording results also include the unfiltered comparator. A local `blind_review/reference_agreement.pdf` plots difference against pair mean when matched pairs exist. Descriptive limits use bias ± 1.96 sample SD when defined. Repeated frames are clustered within recordings.

Only exhaustive event windows enter one-to-one minimum-cost matching by side and event type within two frames (2/30 s). The tolerance is a protocol choice. Counts distinguish reference, detected, matched, missed and unmatched detections. Timing residuals use seconds. Full-clip counts yield steps/min as count × 60 / 29, compared with the accepted-interval estimate where available. Differences in temporal coverage can affect this comparison.

No human results or agreement plot have yet been generated. A second blinded reviewer and repeated annotations would help quantify observer variability. Even a completed pilot would measure agreement with 2D human observations and visible events. It cannot establish 3D joint mechanics, force-defined contact, clinical validity or diagnostic performance.
