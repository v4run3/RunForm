# Experimental gait analysis audit

[Per-recording evidence](full_dataset_coverage.csv) · [Development transition checks](gait_transition_checks.csv) · [Estimator](../src/runform/pose/gait.py)

## What a cycle means

One accepted cycle spans an initial contact to the next contact of the **same foot**. A chain of N alternating contacts contributes N − 2 overlapping cycles. For example, L–R–L gives one left cycle. L–R–L–R gives one left and one right cycle. Summing these yields individual side-specific estimates, neither a count of bilateral pairs nor independent samples. The dashboard and exports distinguish sides.

| Cohort | Eligible | With cycles | Without cycles | Individual cycles | Bilateral phase available |
|---|---:|---:|---:|---:|---:|
| Development | 35 | 19 | 16 | 117 | 3 |
| Historical test | 12 | 10 | 2 | 153 | 3 |
| Supplemental | 37 | 28 | 9 | 365 | 0 |
| All eligible | 84 | 57 | 27 | 635 | 6 |

The historical 29/47 with cycles and 18/47 without were preserved. The 635 cycles comprise 303 left and 332 right. Nine tracking rejections lie outside the eligible denominator. Missing cycles do not prevent a supported Tier A comparison.

## Estimation and failure analysis

The lower observed heel or forefoot point supplies a per-foot ground proxy using the 94th percentile in local 1.6 s windows. Near-ground intervals, separate release bands, ankle sweep relative to the hip and surrounding observations delimit candidate stances. A chain needs alternating sides, regular step durations, observed feet and visible flight. The existing engineering settings in `GaitConfig` include ≥24 Hz, 0.19–0.65 s steps, 0.075–0.40 s stance, ≤0.22 s flight gaps and at least two qualifying flight transitions. They are heuristic evidence filters for side-view video. No clinical or population-specific normality ranges are implied.

The audit replayed all 35 development clips and instrumented the existing decisions. The 19 clips with cycles contained 1,191 adjacent candidate pairs. The remaining 16 contained 463. The latter failed the following checks, often several at once.

| Check failed | Pairs among 463 |
|---|---:|
| Step duration | 235 |
| Flight gap | 232 |
| Alternating side | 177 |
| Visible flight | 167 |
| Stance shorter than step | 125 |
| Foot observations | 82 |
| Adjacent step regularity | 25 |
| Sampling | 0 |

Counts describe candidate transitions, not mutually exclusive causes. A valid pair alone cannot form a full cycle. Candidate generation can miss episodes before any pair is tested. Blank counters represent checks without a recorded failure. A tracking failure, an invisible contact or an implausible event sequence cannot establish that a runner did anything wrong.

Local inspection of frames 60, 64, 68, 72 and 76 showed alternating foot positions in both examples. In development clip `2da411ed-9834-4641-8e3b-fef7210fb2df` both shoes are visible against the belt in several frames. The clip produced 26 cycles from 72 candidate pairs, with no foot-observation failures. Clip `0702e048-21ff-4898-bab4-1ef08f136f15` shows shoe blur and overlap with a bright foreground object. All nine pairs failed step duration, flight gap and foot observation checks. The inspection cannot assign a physical cause or time a contact accurately.

## Numerical and scientific limits

Initial replay exposed a read-only array and, after fixing that, differences in three development clips when rounded Parquet timestamps crossed a ground-window boundary. Counts changed between 5 and 4, 6 and 4, and 14 and 12. Replaying the original ZIP landmark CSV with round-trip parsing matched all 35 original counts. Future Parquet conversion preserves that precision. Existing caches and thresholds stayed intact. The dependence on window boundaries remains a sensitivity.

Cadence uses 60 divided by mean accepted step duration. Sparse accepted sequences may poorly represent the whole recording. Stance and swing depend on the same contact proxy. A phase comparison needs at least two complete 101-point knee-flexion curves per side aligned at same-foot initial contact. Only three development groups qualified. Tier B therefore reports descriptive timing or phase differences when supported and otherwise abstains. No historical test tuning was performed. Event validity and cadence error await the [independent review](reference_validation.md).
