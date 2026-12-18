# RunForm · Full dataset audit

16 December 2026 · [Phase III results](phase3_completion.md) · [Recording table](full_dataset_coverage.csv) · [Supplemental scores](supplemental_cohort_results.json)

## Provenance and unit of analysis

Ian Chester Tabumpama (2026), [Running Posture Analysis Dataset v1](https://data.mendeley.com/datasets/9cr3fjhrzy/1), [DOI 10.17632/9cr3fjhrzy.1](https://doi.org/10.17632/9cr3fjhrzy.1), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). RunForm transformed videos into pose trajectories, clip statistics, model comparisons and figures. The [original source audit](dataset_audit.md) describes the deposit and the missing labels. No verified posture targets or author-confirmed participant key were available.

Each observation is one recording. A filename prefix can associate several takes and could also merge or split people. The 21 group tokens merely constrain the split. The remaining 44 recordings lack this linkage. Participant overlap with **both development and historical test is possible**. No appearance matching, face analysis or individual identity inference was used. Recording UUIDs link back to a public deposit, so treat even pseudonymous results with care.

## Processing and exclusions

The download was reused. Source digests were checked against the inventory. The existing 49 caches were retained and 44 completed with up to four CPU workers. A subsequent one-worker run reported `93 cached, 0 queued` and `93 verified exports.` Each 29 s MOV contributed 870 frames at 30 Hz, totaling **80,910 frames and 2,670,030 landmark slots** including invalid observations. All 93 produced analysis exports. Processing success includes recordings for which the system abstained.

| Original assignment | Recordings | Provisional groups | Core eligible | Rejected | ≥1 cycle | Eligible without cycles | Phase comparison |
|---|---:|---:|---:|---:|---:|---:|---:|
| Development fold 0 | 9 | 4 | 9 | 0 | 6 | 3 | 1 |
| Development fold 1 | 10 | 4 | 10 | 0 | 6 | 4 | 2 |
| Development fold 2 | 9 | 4 | 7 | 2 | 2 | 5 | 0 |
| Development fold 3 | 9 | 4 | 9 | 0 | 5 | 4 | 0 |
| Historical test | 12 | 5 | 12 | 0 | 10 | 2 | 3 |
| Supplemental | 44 | Unknown | 37 | 7 | 28 | 9 | 0 |
| Total | 93 | 21 known tokens | 84 | 9 | 57 | 27 | 6 |

The original 47 eligible rows, core values, exclusions and fold assignments matched the historical data. The model was fitted to 35 development recordings only. All 84 eligible recordings were automatically identified as right-facing side views. The nine rejections had an unstable single-runner track, with 44–428 frames flagged for multiple people. The detector may flag a reflection or background figure. The exported coverage after suppression is zero for these clips. This describes usable evidence, not the number of people actually present.

Among eligible recordings the median usable torso fraction was 1.000 (minimum 0.960) and median fraction of observed valid landmarks was 0.843 (range 0.723–0.881). A torso observation requires support from at least three torso points. A high torso fraction alone cannot establish foot visibility or joint accuracy.

## Supplemental inference

The pinned forest returned 37/44 scores (84.1%). Median 0.488034, interquartile interval 0.456481–0.513295, range 0.409726–0.590535. With 37 complete pairs, first versus last half rank correlation was **0.450925**. Full versus seeded 10% masked signal correlation was **0.995970**. Both tests reused the original filtered trajectory. Removing isolated samples preserved ranks much better than comparing different times in a clip. Scores could vary with pace, framing, noise or movement changes. The experiment cannot separate these explanations. No supplemental sample entered training, calibration or model selection.

## Traceability

`phase3_cache` checks source identity, pose model digest, processing fingerprint, frame count and required files. `phase3_audit` checks the original manifest, IDs, consecutive indices, landmark ordering and coverage, feature provenance, cycle totals and historical values. The legacy manifest retains its original exclusion flags. Use the [new coverage file](full_dataset_coverage.csv) for current status. Its measurement list denotes available values before any further modeling gates. Empty group, exclusion and score fields denote unknown linkage, no exclusion and unavailable prediction respectively.

Full timestamps, tracks, reports and ZIPs remain in the ignored directory `data/processed/running_posture/cache/<recording_id>/9cr3fjhrzy/<recording_id>/`. Original filenames and video stay local. [Figure 1](figures/phase3_dataset.pdf) summarizes cohort flow and support.
