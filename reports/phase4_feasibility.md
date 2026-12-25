# Q2E-Gate-CP feasibility decision

**Defer real-video error modelling and conformal calibration.** The Pipelines protocol provides a plausible reference modality and repeated running observations from multiple people. File-level linkage, camera projection, synchronization and participant independence still need demonstration. No Pipelines clip was available for MediaPipe processing. The current evidence cannot support a measured error model, a quality threshold or a calibrated coverage claim.

| RunForm output | Optical centres required after projection into the decoded image |
|---|---|
| Knee internal angle | Ipsilateral hip, knee and ankle |
| Projected trunk–thigh internal angle (`hip_angle`) | Ipsilateral shoulder, hip and knee |
| Forward trunk lean | Shoulder and hip midpoints, image vertical and known facing direction. Match RunForm’s supported single-side convention where used. |
| Elbow internal angle | Ipsilateral shoulder, elbow and wrist |

All four are conditionally computable. A dataset-specific mapping from optical markers to these centres must be justified. First align each video presentation time to optical time using independently documented clock scale and offset. Reject gaps and extrapolation. Convert marker units to camera units, transform lab coordinates into the camera frame, apply the recorded intrinsics and distortion model, and account for any resizing or rectification. Verify projection visually against independently identifiable points. Compute both angles in the same decoded pixel plane with matching side, vertex and sign. RunForm already implements explicit clock, mapping and perspective projection in [reference.py](../src/runform/ml/reference.py). Its calibration reader expects a specific format and has not been verified against Pipelines.

**Real-video fallback executed.** Reprocessed the first existing blind-review recording using the CLI below. It decoded 870 frames, automatically selected a side view and returned estimates for all four metrics on all six scheduled frames. Frame indices and timestamps matched the blind template. The four-clip blind interface exists locally, with 24 frames scheduled and zero reviewed. The CSV reports means over the six selected frames. Zero matched pairs makes MAE and RMSE undefined. Empty error cells denote missing evidence. [Sample table](phase4_sample_comparison.csv) · [Review protocol](reference_validation.md)

```powershell
python -m runform.pose.video data/raw/running_posture/a0071a49-5725-40a3-aa71-ca0a0ef66423.mov --no-display --report data/processed/phase4/fallback.json --export data/processed/phase4/fallback.zip
```

**Participant-disjoint evaluation is plausible in design only.** The catalogue count would permit three nonempty participant sets. A manifest linking each running trial, repeat, view and derivative to a verified individual is still required. A split of filenames or frames cannot demonstrate participant independence. The existing blind sample uses provisional groups and supports a small agreement pilot only.
