# Phase 4E • Training readiness

**No supervised fitting or calibration is supported yet.** There are 628 usable estimated stride rows, zero verified participant mappings and zero independent targets. No model was trained. [Evidence and unsent request](phase4e_dataset_label_audit.md) · [Video results](phase4e_video_results.csv) · [Stride features](phase4e_feature_inventory.csv)

| Objective | Decision | Evidence needed |
|---|---|---|
| Multi-label running-form classification | Blocked | Verified taxonomy, independent labels with unit, provenance, unknowns and timing, and participant grouping. Keep clip labels at clip level unless stride assignments are documented. |
| LightGBM quality-to-error regression | Blocked | Independent matching 2D geometry at comparable events and times. For each valid metric compute absolute error in degrees from matched estimate and reference. Keep placement error in torso lengths separate. Class labels alone cannot supply angular residuals. |
| Participant-level conformal prediction | Blocked | Frozen predictor, independent labelled calibration participants, untouched test participants and explicit coverage target. Current verified count is zero. |

## Feature extraction and measurement distributions

Run `python -m runform.ml.phase4e` at the repository root with the original ZIP, extracted files, publisher JSON, Phase 3 caches, Phase 4C inventory and paths, and external originals. The command regenerates the Phase 4E tables. External ZIPs are reused if present. Remove or relocate only stale Phase 4E external exports before a deliberate refresh. The [module](../src/runform/ml/phase4e.py) exposes the numeric FEATURES allowlist and split_verified helper.

Each row is one accepted same-foot stride keyed by dataset, video hash, sequence, side and contact frame. Source identifiers, frame indices, timestamps, licence and partition are metadata. Positive offset is forward from pelvis midpoint. Angles below use the starting contact. Means and quartiles are stride-weighted and rounded. Repeated and overlapping cycles contribute correlated observations. These distributions describe retained observations only.

| Estimate | Valid | Mean | 25th | Median | 75th |
|---|---:|---:|---:|---:|---:|
| Foot offset, torso lengths | 628 | 0.260 | 0.159 | 0.301 | 0.390 |
| Forward trunk lean, degrees | 628 | 9.80 | 6.15 | 9.32 | 12.89 |
| Knee flexion, degrees | 618 | 29.81 | 20.72 | 29.20 | 37.38 |
| Elbow angle, degrees | 330 | 96.81 | 85.89 | 96.95 | 106.93 |
| Stride duration, seconds | 628 | 0.679 | 0.633 | 0.667 | 0.733 |
| Stance duration, seconds | 628 | 0.213 | 0.167 | 0.200 | 0.233 |
| Swing duration, seconds | 628 | 0.467 | 0.433 | 0.467 | 0.600 |
| Per-stride cadence, steps/min | 628 | 178.14 | 163.64 | 180.00 | 189.47 |

Temporal features include stance fraction and change from the previous consecutive accepted stride of the same side and sequence (226 available). Peak flexion (352) and elbow range (300) require complete observations from contact up to but excluding the next same-side contact. The same interval supplies mean grayscale brightness, within-frame grayscale SD, Laplacian variance and valid-landmark fraction. These are offline stride features. Contact-only deployment would require causal features. Keep missing values explicit and learn preprocessing only on training participants. Review extreme estimates such as 300 steps/min independently before interpreting them.

## Partition and validation protocol

Every row currently has a blank participant_id and partition unassigned. For future use, pass a list of stride records and a dictionary keyed by SHA-256 to split_verified. Each dictionary entry requires a documented participant_id, evidence reference, verified boolean true and prespecified partition train, validation or test. Use globally unique, consistently linked anonymous codes across views, repeats and variants. Verify evidence manually before setting the flag. The helper checks completeness, participant overlap and nonempty partitions. It cannot authenticate a supplied mapping. A split is intentionally withheld here.

Reserve additional independent people for calibration if pursuing conformal prediction. Do not reuse validation subjects used for tuning. With one exchangeable score per participant, the finite split-conformal rank is ceil((n+1)(1-alpha)). At least nine calibration participants are needed for a finite 90% bound and 19 for 95%. These minima do not guarantee useful precision. Define whether the target is a randomly sampled event or simultaneous coverage using a prespecified participant maximum. Report abstention separately. See [Phase 4A statistical protocol](phase4_training_readiness.md).

First obtain independent Phase 4D returns using the [existing pilot](phase4d_milestone.md). Score each reviewer separately and inspect agreement and missed events. The developer-selected windows are for protocol testing. Recover the author key or collect additional independently grouped data before freezing splits. Keep pilot participants out of a future locked test set. No predicted category, confidence, filename token or speed was used as an independent target.

## Applying a verified mapping

Once a curator has confirmed the linkage, prepare a CSV with header `sha256,participant_id,partition,verified,evidence`. Use one row per recording hash, a stable anonymous participant code, one of `train`, `validation` or `test`, the value `true` and a source reference for the mapping. Assign every recording of the same person to the same partition. Keep the mapping file as provenance.

```powershell
python -m runform.ml.phase4e --split verified_mapping.csv data/processed/phase4e/partitioned.csv
```

This command checks the mapping for the accepted stride inventory and writes a new file. It does not authenticate the curator's evidence or generate labels. No real split has been created.

Verification on 22 December used `python -m pytest -rs` with 144 passing and one skipped optional Phase 2 XGBoost fixture. Synthetic split tests cover conflicting mappings, duplicate hashes, undocumented IDs, absent partitions and preservation of the input table. They provide no empirical accuracy evidence.
