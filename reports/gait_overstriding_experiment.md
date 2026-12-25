# Prepared gAIt O-rating experiment

Prepared 25 December 2026 on phase-4-q2e-gate-cp. No model was fitted. AthletePose3D remains paused. Existing gAIt audit and compatibility artifacts are preserved.

The audited final stage supplies 232 original-direction examples. All 232 loaded with matching audited SHA-256 values and finite, nondegenerate feature geometry. The 464 mirrored files are not 464 independent examples. All five stages inherit group assignments. Current records remain unassigned because verified recording linkage is absent.

O support for ratings 0 through 9 is 24, 58, 48, 35, 24, 17, 10, 11, 5, 0. This final-stage distribution differs from the raw-stage inventory. There is no final-stage example of rating 9, so performance at that rating cannot be assessed.

## Prespecified comparison

Use twelve XY-only features, comprising mean, standard deviation, minimum and maximum of projected knee flexion, absolute ankle-to-hip horizontal displacement divided by torso length, and absolute heel-to-hip displacement divided by torso length. Pool both sides and seven normalized samples. This choice makes features invariant to reflection and side swapping. These are clip summaries without contact timing or cadence interpretation. Filenames, identifiers, provenance and all other ratings are excluded as predictors.

Compare the lower training-set median O rating with an L2 proportional-odds logistic model. Nine ordered cutpoints define probabilities over the original ten rating codes. Predict the posterior median rating. Fit standardization on training rows only. Select penalty from 0.01, 0.1, 1 and 10 using validation ordinal MAE, breaking ties toward stronger regularization. Keep the selected training-only model frozen for one final test evaluation. No refitting on test or validation is performed. Optimizer failures stop evaluation.

Outputs from the future evaluator include ordinal MAE in rating steps, quadratic weighted kappa, fixed 10-by-10 confusion matrices and observed/predicted rating distributions. Undefined kappa is null. These are ordinal-rating agreement measures. No percentages, binary thresholds or physical angle-reference accuracy are inferred. The callable returns a JSON-serializable dictionary. It has not been executed. No accuracy results exist.

## Reproducible preparation and mapping

Run `python -m scripts.gait_experiment_prepare --output data/processed/gait_author/ordinal_preparation_v2` from the repository root. Existing output directories are refused to protect frozen preparations. The completed initial preparation is in data/processed/gait_author/ordinal_preparation. It contains features.csv, all_variants.csv, rating_support.csv and plan.json. Dataset-derived files remain private.

Optionally supply `--mapping PATH_TO_AUTHOR_CSV`. Required columns are candidate_group, recording_id, participant_id and evidence. Cover all 239 audited candidate groups, including seven omitted from final preprocessing, because their links may connect retained recordings. recording_id and evidence must be nonempty. participant_id may be blank. Evidence should identify the author correspondence or documented source. A field's presence cannot establish authenticity, so review that source before confirming training prerequisites.

Connected components join shared recordings and any known participants transitively. All mirrors, variants and linked segments inherit the component split. A deterministic seed 20261225 partitions components approximately 60/20/20 into training, validation and test. At least five components are required by this proposed allocation. The mapping is snapshotted. Review and freeze the proposal before training, including eligible group counts and rating support. Do not repeatedly change the seed based on test outcomes.

Without a mapping, preparation still works and leaves every partition unassigned. With complete recording mappings but incomplete participant mappings, only recording-disjoint evaluation can be described. Even that requires confirmation that the recording IDs join all segments from each original source. Full participant mapping permits a participant-disjoint split proposal, subject to source verification. Known overlapping groups never cross partitions.

## Remaining blockers

- Confirm the O rubric, rating direction, anchors and whether released codes are original 0–9 ratings or subject to recoding. Code order alone does not establish ordinal semantics or equal clinical increments.
- Confirm annotation provenance, rater independence and adjudication. The audit found scripts but could not verify their execution history or reliability.
- Obtain complete anonymous recording/segment linkage. Filename suffixes identify provisional candidate groups and are not participant identities. Re-encoded or separately scraped segments may share sources.
- Obtain participant mappings before making participant-disjoint claims. Unknown participants can occur in multiple recording groups.
- Clarify permission for research training and aggregate reporting. Dataset redistribution and trained-weight publication remain separate unresolved permissions in the existing audit.

The future evaluator requires explicit prerequisite confirmations and frozen, nonoverlapping partitions. Preparation does not grant training authorization. Q2E angle-error regression remains separate because O ratings supply no independent angle reference.

## Reviewer handoff verification

Exact ZIP path is `D:\Varun\KJSCE\KJ FINAL PROJECT\data\processed\phase4d\pilot.zip`.

The existing ZIP passed CRC checks and contains 242 files, including 240 JPEGs, index.html and README.txt. Every archived byte matched the extracted folder used in fresh Chrome 159 annotation, download, reload and resume checks. SHA-256 is 23ddcf57deb9bc4ca3a7c725f59f651e0c7b5f634fde109883b6cf9cd692e224. The package is technically ready for the existing independent reviewer workflow. It has not been distributed during this task.

Give each reviewer the ZIP and a separate reviewer code. Extract the entire ZIP and open index.html in Chrome or Edge. Review clips A and B on both sides, scoring frames 180–269 with surrounding context. Mark events and visible landmarks independently, using unclear or unobservable when necessary. Save JSON regularly and use Resume to reload it. At 360/360 return only the final JSON renamed YOURCODE-pilot.json through the agreed private channel. Full instructions remain in docs/phase4d_reviewer.md. Keep predictions and analyst reports withheld.

Eight focused tests passed across the experiment, gAIt loader and Phase 4D evaluator. Fixtures checked known ordinal metrics, degenerate kappa, ordered probabilities, mirror invariance, transitive grouping, incomplete mappings and the training prerequisite guard. No test fitted a model. Browser verification passed for both the full and pilot reviewer interfaces.
