# Research and verification commands

Run from the repository root after installing the project. Existing paths are retained for notebook payloads, imports and historical reproduction.

| Purpose | Command | Requirements |
|---|---|---|
| Standard offline analysis | `python -m runform.pose.video --help` | MediaPipe runtime |
| Experimental stride review | `python -m runform.pose.phase4b --help` | Local video and new output directory |
| Independent reviewer evaluation | `python scripts/phase4d.py --review R01-pilot.json --output data/processed/phase4d/R01-results.json` | Complete independent return and local pilot inputs |
| gAIt preparation only | `python -m scripts.gait_experiment_prepare --output data/processed/gait_author/new_preparation` | Authorized cached CSVs and ignored local audit tables |
| Controlled robustness pilot | `python -m scripts.phase4f --help` | Licensed local videos, existing detector |
| Paused AthletePose3D reproduction | `python -m scripts.athletepose_pilot --help` | Restricted local data or bounded public range access |
| Reviewer browser checks | `node scripts/check_phase4d.mjs` | Local reviewer folders, Chrome, existing Playwright installation |
| Results panel checks | `node scripts/check_stride_panel.mjs` | Local Phase 4D reports and frontend dependencies |

Acquisition, notebook builders and data-processing commands can write outputs or download data. Inspect their documented arguments before execution. Running a script without arguments is not universally a help operation. Historical Phase 2 and Phase 3 reproduction commands remain in the root README and original reports.
