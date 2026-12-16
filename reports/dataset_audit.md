# Running Posture Analysis Dataset, version 1

**Decision on 16 December 2026 — ineligible for supervised classification.** The public deposit provides usable video, but no verifiable posture targets or complete participant key. The accompanying paper's title supplies no observations. A separate, exploratory unsupervised study uses only recordings that can be grouped provisionally.

## Source, rights and access

Ian Chester Tabumpama (2026), [Running Posture Analysis Dataset, Mendeley Data, v1](https://data.mendeley.com/datasets/9cr3fjhrzy/1), published 8 July 2026, [DOI 10.17632/9cr3fjhrzy.1](https://doi.org/10.17632/9cr3fjhrzy.1). Both the public record and the downloaded version metadata specify [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The attribution applies here to the videos transformed into pose tracks, aggregate measurements, research scores and figures. No separate file-level exceptions appeared in the inventory. The licence does not establish consent for identifying participants or grant third-party rights. Raw footage, identifying filenames and frame-level derivatives stay local. No endorsement is implied.

Direct file and preview URLs returned HTTP 403 in this environment. The official [Download All archive](https://data.mendeley.com/public-api/zip/9cr3fjhrzy/download/1) succeeded anonymously. The retrieval module uses curl and checks the version, licence, inventory and file contents. The archive measured 1,221,859,887 bytes in this download. The expanded files totaled 1,269,809,792 bytes.

## Inspected evidence

| Check | Result |
| --- | --- |
| Archive | A single `Running Posture Analysis Dataset/` directory containing 93 MOV files. No separate folders, annotation files, codebooks, pose arrays, ZIP comments or participant table. |
| Integrity | Every entry matched the public file list. All 93 sizes and SHA-256 values verified. No duplicate file hashes, missing files or decode errors detected. |
| Inputs | Color H.264 treadmill footage, decodable to three-channel frames. These are compressed recordings. No supplied 2D or 3D sequences. |
| Full video decode | FFmpeg with error termination decoded 870 frames in each file, totaling 80,910. OpenCV reported 30 fps and 29 seconds per recording. |
| Other streams | 87 recordings had audio, six had video alone. No subtitle or data streams. Stream headers contained technical metadata. No audio transcription or exhaustive visual annotation review was performed. |
| Camera view | The deposit did not specify view for any recording. First-frame inspection showed apparent treadmill profiles in all 93. Automatic view decisions for the processed subset are reported below. These are estimates. |
| Labels and frequencies | No verified label vocabulary, class assignments or class frequencies. No frame, cycle or video annotation alignment is possible. Speed strings and trial counters are excluded as targets. Missing entries stay blank. |
| Participants | Zero author-verified participant IDs. The true number of distinct participants cannot be determined from these files. 49 recordings have repeated or interpretable prefixes corresponding to 21 provisional groups. The remaining 44 use `IMG_` counters and are excluded from the experiment. |
| Evaluation eligibility | Repeated speeds and numbered takes stay in one group. Different prefixes may refer to the same person. Neither participant independence nor population generalization can be established. |

## Local evidence and processing

Of 49 full MediaPipe exports, 47 had automatic right-facing side views and passed the study gates. Two returned an unknown view with insufficient single-runner evidence. The other 44 have no automatic view decision because grouping was unavailable. The derived CSV retains all 49 processed rows including both exclusions.

- `data/raw/running_posture/` holds the publisher metadata, file inventory, archive and UUID-named copies.
- `data/processed/running_posture/media_audit.json` stores decoded frame counts and container headers. `manifest.csv` joins the publisher UUID, source filename, SHA-256, fps, duration, view and processing status. `participant_id`, `label_source` and `verified_labels` remain empty. A separate hashed `filename_group` prevents treating every recording as a different runner.
- `data/processed/running_posture/cache/` holds per-recording MediaPipe measurements, frame/landmark tables and reports. `data/features/running_posture.csv` contains only derived data and linkage fields. Only six whitelisted measurements enter a model.

See the [reproduction protocol](../docs/running-posture-study.md) and [experiment report](ml_experiments.md). A supervised follow-up needs an independently sourced annotation protocol, aligned labels with missingness, and a verified participant crosswalk.
