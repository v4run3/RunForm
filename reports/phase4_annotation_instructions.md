# Blinded real-video review

One independent reviewer can complete the entire assignment locally. Open `data/processed/running_posture/blind_review/index.html`. Use original images without overlays. Avoid reading prediction files and model results before finalizing the export.

1. Select each of the four recordings and all six highlighted target frames. Click the centre of each requested anatomical joint using the runner’s own right and left. Mark hidden or uncertain joints **Invisible**. There are 24 images and 192 joint decisions. The interface handles screen scaling and exports original pixel coordinates.
2. Review frames 300–449 of each clip. Mark visible initial contact and toe-off separately for each foot. Mark the window complete only if exhaustively observed. Count combined steps over the full 29 s where reliable. Leave uncertain counts blank.
3. Use **Save progress** to pause and reimport that file later. Use **Confirm review and export** after all joint decisions. Save the final JSON locally under `data/processed/phase4/review/review.json`. Keep the raw export private. Record reviewer, date and protocol separately.
4. From the RunForm root run the command below. It verifies recording, frame, timestamp, image dimensions and export completeness before scoring. Matched errors use RunForm minus reviewer in degrees.

```powershell
python scripts/phase4_review.py --review data/processed/phase4/review/review.json
```

The command writes the summary to reports/phase4_reference_validation.csv and detailed JSON and any agreement plot to data/processed/phase4/review/. Running it without an export checks all scheduled images and produces pending counts on a fresh Phase 4 workspace. All 24 images passed this check locally. The four recordings are development clips purposefully chosen for the pilot. Inter-reviewer agreement and independent participant testing require additional observations. [Frame list and detailed conventions](reference_validation.md)
