# Phase 4C independent validation

The reviewer package is ready. No independent event, placement, pattern or joint labels have been collected. All 1,200 side-frame decisions remain outstanding. Experimental predictions and rejection traces belong with the analyst. Do not give this report to reviewers.

## Reviewer instructions to share separately

Give each independent reviewer a separate copy of only `data/processed/phase4c/reviewer/`. It contains index.html and 600 unmarked JPEGs, with all frames from both ten-second windows. Open index.html locally. Enter a pseudonymous reviewer code. Work independently without predictions or discussion.

1. Review A and B from frame 0 through 299 for each anatomical side. Arrow buttons step frames. Use the slider to revisit a transition. Choose No event + next to record a reviewed negative. Blank means unfinished. Mark ambiguity as unclear and hidden anatomy as unobservable.
2. Mark initial contact on the first frame with visible shoe contact and toe-off on the first airborne frame following stance. Step across the transition to check. Do not guess a side or infer events outside the window.
3. At each contact, select each landmark by name and click its centre in the image. Use the contacting side's hip, knee, ankle, shoulder, elbow, wrist, heel and forefoot (toe), plus opposite hip and shoulder. Clear erroneous points. Leave obscured points unset. Use the visible joint centre, the back of the heel and distal forefoot consistently.
4. Record whether the heel–forefoot midpoint appears ahead of, level with or behind the midpoint of both hips along travel. Both pilot clips face right. Use unclear for ambiguous cases. Add free-text observations separately. Do not enter a pattern for a non-contact.
5. Save JSON frequently and before closing. Reload the saved file to resume. There is no automatic save. Return a final file under a unique name. Freeze each review before comparing raters or running analysis.

## Analyst workflow

Run from the repository root with the existing RunForm environment. The package is already built. To regenerate, retain the two Phase 4B ZIPs, pilot blind CSVs, original MOV files and reports. The preparation command recreates only Phase 4C outputs. The analyst's local path index is in `data/processed/phase4c/paths.json` in inventory order.

```powershell
python scripts/phase4c_prepare.py
python -m runform.pose.phase4c review.json reports/phase4c_rater01.json
python -m pytest
```

Use a fresh output filename per review. The scorer accepts the interface's 4c-v1 JSON. Verify reviewer provenance and completion before interpreting metrics. Keep partial reviews for workflow checks only. The two windows are constant 30 Hz with source timestamps verified against the frame export during preparation. The scorer uses zero-based frame/30 seconds for these clips only.

Within each clip, side, event type and contiguous reviewed interval, match unflagged predictions one-to-one within an experimental ±100 ms (three frames), maximizing count then minimizing absolute timing error. Never bridge unknown frames. Report missed and extra events, matched/reference detection, matched/predicted precision and signed prediction-minus-reference timing errors in ms. Coverage can be biased by partial reviews. A zero denominator gives null.

For accepted strides with a matched initial contact, compare Phase 4B estimates at predicted contact to independently clicked geometry at reviewed contact. This combines timing and pose error. Knee flexion is 180° minus hip–knee–ankle, elbow is shoulder–elbow–wrist, and forward lean uses shoulder and hip midpoints relative to image vertical. Foot offset uses the signed horizontal foot midpoint minus hip midpoint divided by median independent torso length across measurable annotated contacts in the clip. Phase 4B used a clip-wide torso scale, so scale sampling can contribute to offset disagreement. The original trunk estimator can use one side if the other is hidden. Report valid pairs, independent counts, coverage, MAE, RMSE and signed bias per measurement. Candidate rejection fraction uses flagged strides divided by generated strides. No generated strides gives null. It excludes failures before stride formation.

Pattern scoring treats positive predicted foot offset as ahead and level/behind as negatives in the human labels. Precision and recall are conditional on matched scored contacts. Missing detections appear separately in event coverage. Free text and the session-level repetition rule remain unscored. No participant independence, accuracy or generalization claim follows from this pilot.

## Why Video 2 abstained

[Video 2 trace](phase4c_trace_B.csv) reproduces the unchanged ground-band and ankle sweep tests using observed processed points. [Video 1 trace](phase4c_trace_A.csv) is the control. The replay reproduced the Phase 4B totals of 23 and zero stance episodes respectively. Video 2 never reached the flight test. The earlier generic explanation about flight was too broad.

| Side and frames | Seconds | Evidence |
|---|---|---|
| Left 18–20 | 0.600–0.667 | 67 ms stance and 0.027 torso lengths of sweep fail both minima |
| Left 59–62 | 1.967–2.067 | Missing boundary support |
| Right 102–105 | 3.400–3.500 | 100 ms passes duration, sweep 0.193 falls below 0.20 |
| Left 110–114 | 3.667–3.800 | Local ground unavailable |
| Left 278–280 | 9.267–9.333 | Sweep 0.251 passes, duration 67 ms falls below 75 ms |

Among 18 bounded candidates, 10 failed sweep alone, one failed duration alone and seven failed both. Sweep is forward ankle displacement relative to the same-side hip at contact minus that at release, normalized by median torso length. It differs from the placement measurement. A further eight windows lacked boundary support, five missed the contact band and four touched clip boundaries. There were 73 runs of missing required foot or hip support and 17 runs without a ground estimate on otherwise supported frames. These runs are diagnostic intervals, not counts of steps. The CSV includes the release frame for bounded candidates and the last affected frame for other intervals. Occlusion, tracking errors and actual motion cannot be distinguished from the trace alone.

## Inventory and test evidence

[Inventory](phase4c_inventory.csv) covers 171 loose video files with 161 distinct SHA-256 values. First-frame decoding succeeded for 170. One annotated derivative failed. The local Running Posture ZIP also contains 93 video entries. Archive entries are excluded from loose-file counts. The earlier [Pipelines manifest](phase4_candidate_manifest.csv) records two candidate views of P01 RUN_01 from an external bulk download. This linkage remains provisional.

Of 93 manifest-matched Running Posture files, 29 previously produced gait estimates, 18 measurements only, two insufficient data and 44 were excluded for missing grouping. These historical statuses cover complete recordings and can differ from a ten-second window. The remaining inventory includes 49 derived outputs excluded from blind review, 18 likely incompatible activities/views, seven side-view candidates, three requiring manual view checks and the one decode failure. Filename and decoder screening cannot verify stride visibility throughout. No verified participant IDs were found in the matched manifest. The 21 nonempty filename groups are provisional. Repeated content, folders and recordings cannot establish unique participant counts.

Full suite ran with 140 passed and one skipped. The optional Phase 2 fitting fixture requires unavailable xgboost. Phase 4C synthetic tests cover independent geometry, assignment, signed metrics, unknown labels, abstention, pattern counts and coverage. A Node mock verified reviewer navigation, state and coordinate scaling. Browser save/resume still needs a real-browser check. No models were trained.

Next, collect independent reviews of both complete windows, ideally from two raters. Compare their event and landmark agreement before interpreting algorithm comparisons. Keep these development videos separate from future held-out validation.
