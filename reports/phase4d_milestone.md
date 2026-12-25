# Phase 4D • Blind pilot and results panel

## Reviewer handoff

Give each reviewer only `data/processed/phase4d/pilot.zip` and a different pseudonymous code. The archive contains a standalone HTML page, [reviewer instructions](../docs/phase4d_reviewer.md) and 240 JPEGs. Reviewers should extract the entire folder, open index.html, annotate both clips on each anatomical side, save at 360/360 and return **one final JSON per reviewer**, for example `R01-pilot.json`. No CSV or video is needed. Keep raters separate and withhold analyst reports until returns are frozen.

Both windows cover frames 165–284 at 30 Hz. Frames 180–269 are scored, with 15 context frames at each end. This deliberately selected sample includes five accepted stride starts from A, rejected intervals from A and B, and no accepted strides from B. For example B's left interval at 205–208 failed the sweep check. A complete accepted stride is available within the window. Selection by detector behavior makes this a workflow pilot. It cannot estimate population accuracy. No independent returns exist yet.

## Analyst commands

Run at the repository root in the RunForm Python environment. The existing archive is ready to use. To rebuild it from the local Phase 4C reviewer frames run `python scripts/phase4d.py`. This also refreshes the full reviewer HTML with cursor restoration. If needed, regenerate the source frames first using `python scripts/phase4c_prepare.py` with the original videos and Phase 4B exports.

After freezing each review, keep each JSON separate and provide a new output filename.

```powershell
python scripts/phase4d.py --review R01-pilot.json --output data/processed/phase4d/R01-results.json
python scripts/phase4d.py --review R02-pilot.json --output data/processed/phase4d/R02-results.json
```

The pilot command rejects incomplete, out-of-window and wrong-protocol files. It reuses the [Phase 4C comparison rules](phase4c_validation.md) with ±100 ms one-to-one matching, restricting stride denominators to starts in the scored window. Unknown and unobservable decisions count toward completion and are excluded from metric denominators. Inspect label counts, boundary events, missing landmarks and rater disagreement before interpreting errors. An event just outside the scored window cannot match. No cross-rater adjudication is automated. New results never overwrite prior reviews.

## Existing video permissions and identifiers

The [inventory](phase4c_inventory.csv) has 171 files and 161 distinct SHA-256 values. Six hashes occur twice and two occur three times, yielding ten extra copies. Hash equality cannot detect re-encodes, crops or shared runners. Across unique hashes, joins to the Running Posture manifest and online clip source registry give 98 CC BY 4.0, one CC BY-SA 3.0 and 62 without an exact recorded licence match. These are source records. Check provenance and permissions for derivatives, personal uploads and reuse before sharing. Keep unsupported files out of public examples. No raw media was added to Git.

The [Running Posture Analysis Dataset v1](https://data.mendeley.com/datasets/9cr3fjhrzy/1) by Ian Chester Tabumpama lists CC BY 4.0. The reviewer README credits the creator and identifies extraction and changes. The record describes over 30 participants. The local 93 matched recordings have no verified participant mapping. The 21 provisional filename groups cannot establish independence. The earlier Pipelines P01 association remains provisional. Use hashes to group exact duplicates and defer participant-disjoint claims pending a verified mapping.

## Application and verification

New video analyses include stride_review in the saved and live result, derived from observed processed pixels. Open a new video result to inspect contact means, denominators, experimental observations, paired differences and expandable stride timings with exclusion reasons. The panel withholds unsupported values and gives an insufficient-evidence message when needed. Existing reports without this field retain their earlier layout. No form score or supervised model was added.

Both original 300-frame inputs were reprocessed. Their session summaries matched the saved Phase 4B values exactly, including seven and zero accepted strides. This verifies integration consistency only. Chrome 159 tested both the full and extracted pilot interfaces with a temporary software fixture, including a point, event, placement, download, reload and restored cursor and data. Chrome also rendered the React results component with the reprocessed reports and verified seven table rows and the abstention state. The browser panel test used direct component rendering, without a new authenticated upload. The reviewer ZIP passed integrity and exact file-list checks.

Run `python -m pytest -rs` (141 passed, one optional XGBoost test skipped), `npm.cmd --prefix frontend run build` and `npm.cmd --prefix frontend run lint` (both passed). Browser checks use the existing Phase 3 Playwright installation and local Chrome. Extract the ZIP to data/processed/phase4d/pilot and run `node scripts/check_phase4d.mjs`. The command `node scripts/check_stride_panel.mjs` uses the local reprocessed reports 011ce0.json and a0071a.json in data/processed/phase4d and a temporary loopback Vite server. No human accuracy metrics or training results have been generated.
