# Research reports

Reports are dated evidence snapshots. Later phases supersede readiness decisions without rewriting earlier results. Source videos, human annotations, restricted arrays and private previews remain local.

| Workflow | Status | Start here |
|---|---|---|
| Phase 3 | Released historical baseline | [Completion](phase3_completion.md) |
| Phase 4A | Reference acquisition implemented, independent alignment unresolved | [Training readiness](phase4_training_readiness.md), [cloud acquisition](phase4_cloud_acquisition.md), [Zenodo audit](phase4_zenodo_feasibility.md) |
| Phase 4B | Experimental side-view measurements | [Prototype](phase4b_side_view.md) |
| Phase 4C–4D | Blinded reviewer workflow ready, human returns pending | [Validation](phase4c_validation.md), [reviewer milestone](phase4d_milestone.md) |
| Phase 4E | Label recovery investigated, supervised training blocked | [Audit](phase4e_dataset_label_audit.md), [readiness](phase4e_training_readiness.md) |
| Phase 4F | Local robustness pilot completed, larger/hosted runs pending | [Executed and unexecuted experiments](phase4f_robustness.md) |
| gAIt | O-rating experiment prepared, untrained | [Experiment protocol](gait_overstriding_experiment.md) |
| AthletePose3D | Paused pending frame mapping, marker and corrected-camera clarification | Pilot source in src/runform/ml/athletepose.py and scripts/athletepose_pilot.py |

The local gAIt audit, inventory, group checks and compatibility JSON, and AthletePose3D feasibility report are intentionally ignored. They retain restricted derived records and author-question drafts. In an authorized workspace these remain at their existing reports paths. A fresh public checkout cannot reproduce private-data experiments without the separately supplied source data and local audits.

No Phase 4 result establishes running-form classification accuracy or runner-level conformal coverage. gAIt clip ratings are separate from independent angle-reference requirements for Q2E.

## Historical planning notes

The earlier index planned footstrike_results.md for classification metrics, tracking_results.md for identity tracking, and evaluation.md for system-level evaluation. These remain planning items, with no completion or accuracy claim. Figures continue to live under reports/figures/.
