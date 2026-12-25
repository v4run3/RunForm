# Conservative codebase organization

25 December 2026. Branch phase-4-q2e-gate-cp. No files were moved. Existing CLI commands, notebook paths, imports and historical reports retain their locations. No model was trained or dependency upgraded.

The initial inventory contained 86 changed/untracked eligible paths, with local and remote Phase 4 both at ef57d99. No AGENTS.md was found in the project or checked parent directories. A recoverable private ZIP of the initial changes and initial Git status are retained under data/processed/cleanup. The same folder holds before/after private-file metadata, weight hashes and verification outputs. This checkpoint was created before cleanup.

Completed Phase 4 work was checkpointed separately from organization changes. New report and script indexes distinguish active application code, experimental research, pending reviewer validation and paused AthletePose3D work. The docs index explains runtime dependencies in the existing ml package and why it was not moved wholesale. No duplicated helper was consolidated because no behavior-neutral consolidation was necessary for this bounded cleanup. Four Ruff import issues were corrected only after checkpointing the completed features.

## Verification

| Check | Before | After |
|---|---|---|
| Full Python suite | 159 passed, 1 skipped | 159 passed, 1 skipped |
| Ruff, src/tests/app and pose evaluation script | Four import issues | Passed |
| Frontend lint | Passed | Passed |
| Production build | Passed after sandbox subprocess approval | Passed, same CSS/JS output names and sizes |
| Python compilation | Baseline tests imported modules | src and scripts passed |
| Two 300-frame MediaPipe inputs | Saved Phase 4B reference outputs | Exact session and stride equality, seven and zero accepted strides |
| gAIt feature and stride fixture comparison | Local snapshot | Exact equality |
| Reviewer and panel Chrome checks | Existing workflow | Annotation, download, reload, resume and both panels passed |
| Uvicorn startup | Existing app | Isolated local startup and HTTP health passed |
| Optional YOLO loading | Existing lazy adapter | API import and adapter construction did not import Ultralytics |
| CLI help | Existing paths | video, phase4b, phase4d, phase4f, gAIt preparation and AthletePose3D passed |

The skipped test requires optional XGBoost, which is not installed. Hosted Colab, fresh dependency installation and real YOLO inference were not run. Local Chrome and Vite required approved subprocess execution after sandbox restrictions. No new accuracy experiment was performed.

All five discovered model artifacts retain their original SHA-256 checksums. The YOLO weight is c6fa93dd1ee4a2c18c900a45c1d864a1c6f7aba75d84f91648a30b7fb641d212. The two trained forest copies remain 50f5a5dc7fb6c162c02990d41530b43c2f6ea78fb3d024caf7de8955f4bf60fb. Both MediaPipe copies remain 59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a. YOLO adapter, configuration, requirements and weights were preserved. MediaPipe remains the application default.

## Publication boundary

Exact staged path lists and diffs were reviewed before commits. The three new Phase 4 notebooks contain no saved outputs. Git tracks no files beneath data/raw or data/processed except their .gitkeep placeholders. Existing public model assets are retained. Private datasets, overlays, caches, reviewer returns and restricted gAIt audit tables remain ignored and present locally. The AthletePose3D report and gAIt audit containing author-question drafts are local-only. Public indexes explain this boundary so missing private audit prerequisites are explicit on a fresh checkout.

Main and the dereferenced v3.0 release remain at ef57d99fc22e4033ca0d3f7baf9d358e364a4125. No force push, release, merge, reset or untracked-file cleanup was performed.

## Incremental history

- 9d11f60 protects private Phase 4 artifacts.
- baf5921 checkpoints Phase 4A acquisition and reference feasibility.
- b10a8c6 checkpoints stride review, frontend integration and independent annotation.
- 217fc97 checkpoints label-readiness and robustness work.
- 704a980 checkpoints the untrained gAIt ordinal experiment.
- 4f3348b checkpoints the paused AthletePose3D pilot code.
- 78c5d75 organizes navigation and documents optional YOLO.
- The commit containing this report fixes the four import issues and records final verification.
