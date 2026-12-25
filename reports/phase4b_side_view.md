# Phase 4B side-view review

This experimental CLI uses the installed RunForm MediaPipe pipeline. Choose a continuous, level, full-body side view of one runner with both feet visible. Use a fresh output directory for each run. Omit `--max-frames 300` to review a complete video.

```powershell
python -m runform.pose.phase4b data/raw/running_posture/011ce0d5-ec33-48ac-b101-5442fab108dd.mov data/processed/phase4b/new_review --max-frames 300
```

The CLI prints observations and cadence, writes `review.json` and creates a separate `blind.csv`. The full intermediate measurement ZIP is temporary. The existing frontend and historical evaluation paths are unchanged.

## Interpreting a review

All thresholds and findings are experimental and unvalidated. The report records view, direction, timing source, settings, failed transition counts and frame numbers. A missing value indicates insufficient evidence. A flag-free event still has unknown timing error. Local frame spacing describes sampling resolution only.

RunForm uses observed, smoothed 2D pixel coordinates. The existing gait detector requires a stable side view, known facing direction and at least 24 effective Hz. It estimates initial contact from entry into a local near-ground band and toe-off from exit through a wider band. It checks forward sweep, stance duration, alternating steps, sampling and visible flight. These are motion proxies. Camera movement, cropped feet, obscured limbs, left/right tracking swaps and perspective can change the estimates.

A stride begins and ends at consecutive accepted contacts of the same foot. Phase 4B excludes strides with incomplete heel, forefoot or ankle observations around events, a frame interval above 1.5 times the median, or nominal timing fallback anywhere in the clip. The clock check is conservative because only a clip-level fallback count is available. Flagged candidates remain available for inspection. Missing contact measurements are omitted individually. Timing and contact summaries include counts and dispersion. Cadence equals 120 divided by mean accepted stride duration in seconds, counting both steps per stride. Adjacent strides can overlap in time.

At the starting contact, foot offset is the horizontal heel–forefoot midpoint minus the horizontal midpoint of both hips, signed positive toward travel and divided by median projected torso length. This proxy does not identify the first shoe surface to touch down. Forward trunk lean is measured from image vertical using shoulder and hip midpoints with the existing single-side fallback. Knee flexion equals 180 degrees minus the hip–knee–ankle angle. Elbow angle is the shoulder–elbow–wrist interior angle. Limb angles use the contacting side.

Comparisons use consecutive overlapping opposite strides in the same accepted sequence with a duration ratio at most 1.15. Each metric needs two pairs with measurements on both sides. Each stride is used once per metric. Signed results subtract right from left. The output records the contributing contact frames. No difference establishes a persistent pattern across sessions. Feedback highlights forward placement when at least 75% of three or more measured contacts are positive. This descriptive rule has no normative interpretation. Very small offsets may change sign with landmark error.

## Development examples

The first 300 frames of two local [Running Posture dataset](https://doi.org/10.17632/9cr3fjhrzy.1) recordings were processed through MediaPipe and the review exporter. Both were automatically assessed as right-facing side views.

| Example | Observations |
|---|---|
| [011ce0](phase4b_011ce0.json) | 26 estimated events, 7 accepted strides in 3 sequences, 155.6 steps/min. Mean contact offset +0.39 torso lengths, trunk lean +6.65°, knee flexion 33.66° across 7 contacts. Mean elbow angle 106.28° across 4. Two comparable knee pairs gave a mean left-minus-right difference of +6.20°. |
| [a0071a](phase4b_a0071a.json) | Zero candidate stance episodes passed the trajectory checks. Cadence, contact measurements and paired differences were withheld. |

The examples demonstrate behavior on selected clips. There are no independent labels or accuracy estimates. The seven Phase 4B software tests use controlled inputs. The combined Phase 4B, MediaPipe pipeline, Phase 3, cloud pairing and acquisition suites passed 42 tests.

## Independent review protocol

Give a reviewer only each original video and its blank CSV from `data/processed/phase4b/pilot_011ce0/` or `data/processed/phase4b/pilot_a0071a/`. Keep predictions, overlays and this report hidden. The source column uses a clip/ prefix for the basename. Each export contains both anatomical sides for every decoded frame, including frames where the detector abstained.

1. Save a separate copy per reviewer. Check dimensions, frame order and timestamps against the original in a frame-stepping viewer. Use zero-based frame numbers. Stop if playback or transcoding changes frame correspondence.
2. Review all 300 frames in order. Enter a reviewer ID and mark each anatomical side as initial_contact on the first visible shoe contact after flight, toe_off on the first airborne frame after stance, none for confidently reviewed non-events or unknown if obscured. Mark uncertain as yes or no and explain ambiguous timing or side identity in notes. Blank cells mean unreviewed.
3. At independently identified contacts, use a pixel measurement tool to mark the landmarks defined above. Retain the original coordinates separately. Use independently measured median torso length from a prespecified set of visible frames for normalization. Record the frame set and scale in notes. Leave unsupported values blank. Never use model points or scale for annotation.
4. Freeze reviewer files before opening predictions. Compare independent raters first. Prespecify event tolerance, one-to-one matching by type and side, and how uncertainty will be handled before estimating timing or angular agreement. Include missing and extra events and report coverage separately. The two development clips cannot establish generalization.
