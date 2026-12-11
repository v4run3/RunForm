# RunForm MediaPipe analysis methodology

## Repository audit and implementation sequence

Before this change, `src/runform/api.py` sent the account-backed upload and single-frame routes to the YOLO orchestrator. The separate MediaPipe upload used the same React uploader but bypassed SQLite history. The camera page recorded clips and used that same anonymous upload endpoint. YOLO model weights were lazy-loaded. Its pipeline and tracking, foot-strike and rule-based feedback modules remain available to offline research callers. Mock detectors and mock responses were present in tests. The new integration tests call the real MediaPipe path.

The existing pose module already converted normalized coordinates into image pixels for angles and had diagnostic filters, an overlay renderer and window-wise statistics. The Tasks fallback used IMAGE inference for videos, conflated presence and visibility, and timed frames with nominal FPS. Video summaries interpreted whole-clip trunk angles and instantaneous knee differences with fixed thresholds. The window analyzer described statistics over windows and had no initial-contact, toe-off or cycle model. The API ran CPU and file work inside asynchronous route handlers. The upload and camera pages repeated result rendering, and the history page assumed a foot-strike and injury-risk result.

The implementation first preserves the established authentication, media and history contracts. It then adds decoding and landmark quality, view-aware geometry, temporal estimation, and shared results and exports. Existing test coverage, new signal and API tests, and local video smoke checks are complementary.

## Architecture

```mermaid
flowchart TD
    A[Upload or completed camera recording] --> B[Validate and decode]
    B --> C[Assess quality and optionally enhance]
    C --> D[MediaPipe Tasks VIDEO inference]
    D --> E[Compact raw landmarks and presentation times]
    E --> F[Validate landmarks and assess camera view]
    F --> G[Interpolate bounded gaps and smooth contiguous trajectories]
    G --> H[View-compatible pixel measurements]
    H --> I[Estimate gait events and normalize supported cycles]
    I --> J[Statistics, coverage and descriptive observations]
    B --> K[Second decode of original frames]
    F --> K
    H --> K
    K --> L[Browser overlay MP4]
    J --> M[Report, plots and full measurement ZIP]
    L --> M
    N[Live browser preview] --> O[One frame in flight and causal filter]
    O --> P[Shared feature geometry and rolling coverage]
```

### Acquisition, timestamps and preprocessing

The software checks the filename extension, rejects empty or undecodable input, and verifies a video stream before processing. The web upload limit is 150 MiB. OpenCV decodes to end-of-stream with zero frame sampling. The standalone CLI has an explicit, reported research frame cap. Source rotation metadata is recorded when exposed by OpenCV. Pixel dimensions come from the decoded frame after the decoder's orientation handling. FFmpeg fallback decoding may transcode the input. A shortfall relative to the container frame count is reported.

Presentation timestamps from the decoder are rebased to zero. If a timestamp is missing or non-increasing, the fallback advances by one usable nominal frame interval and counts the affected frame. Decoder-reported rates above 1,000 fps are retained as diagnostics and excluded from the fallback because some files expose the container time base as the nominal frame rate. Timing is withheld by an input error if both sources fail. Duration includes one estimated final frame interval. Variable frame intervals remain in the trajectories. For variable-rate clips or unusable nominal metadata, the constant-rate overlay uses the analyzed frame count divided by the measured duration. The web player synchronizes the source and overlay for clips with regular decoder timestamps. Audio is omitted from the overlay. Both frame decodes release resources when they finish.

For each frame, grayscale mean, grayscale standard deviation and variance of the Laplacian are calculated on a copy with longest edge at most 480 pixels. These are exposure, contrast and sharpness indicators. Their default flags use 75 and 220 grayscale levels for low and high brightness, 35 for contrast, and 110 for Laplacian variance. They depend on scene content, resolution and noise. Pose coverage is assessed separately. Inference uses an aspect-preserving area resize to at most 960 pixels on the longest edge and converts BGR to RGB. Geometry and the overlay refer to original decoded dimensions.

Enhancement defaults to off. The automatic mode selects gamma/LUT brightening with mild luminance CLAHE for underexposure, or luminance CLAHE for low contrast. The user can choose gamma and CLAHE, CLAHE alone, bilateral denoising, and Gaussian unsharp masking explicitly. Sharpening changes the image contrast around edges and can amplify noise. Severe motion blur remains a source of uncertainty. Filter names applied to each frame and experiment settings are included in the export. Baseline and optional enhancement should be compared using reference error as well as coverage and visual diagnostics.

### Pose, tracking and camera view

MediaPipe Pose Landmarker Lite runs on CPU in sequential VIDEO mode, with one instance per clip and capacity for two detections. Library version, Tasks mode and the model file SHA-256 are recorded. Each of the 33 landmark rows carries normalized coordinates, pixel coordinates, visibility, presence when available, processed pixel positions and validity flags. Normalized z and the separate model world estimates are retained for research.

A landmark needs a finite in-bounds coordinate and visibility and available presence at or above the configured minimum of 0.5. Short out-and-back jumps are rejected using torso-relative limits with a timestamp term. Abrupt pelvis jumps are flagged as possible tracking breaks. When two people are detected, the frame is withheld. Frequent multi-person frames or repeated track discontinuities withhold clip-level measurements. Small or occluded people may be missed by the detector. Frames with at least three validated shoulder and hip landmarks count as valid pose frames. Individual measurements have their own landmark requirements.

The pelvis jump check compares the displacement of the same visible hip across consecutive frames. It averages the two displacement vectors when both hips are visible in both frames. This avoids treating a change in which hip is visible as runner motion. In a confirmed side view, facing direction can use a same-side shoulder-to-hip length to scale the nose-to-ear displacement when the bilateral torso is partly occluded.

In a front or rear view, if the clip establishes a consistent left/right ordering for both shoulders and hips, contradictory torso frames are excluded before smoothing. The ordering is inferred from the clip, so a horizontally mirrored video can still establish a consistent order. The report counts these exclusions separately from abrupt tracking jumps and multi-person frames.

The camera heuristic divides the average projected shoulder and hip widths by projected midline torso length. Narrow profiles vote side, intermediate ratios vote oblique, and broad frames vote front or rear from the projected left/right torso ordering. A default 70% agreement among classified frames and sufficient total evidence are required. Persistent shifts in broad torso ordering or between clear frontal and side segments flag a view change. Side-facing direction uses signed nose-to-ear displacement over usable frames. Selected view and facing overrides, evidence counts and automatic agreement are reported. Agreement is a heuristic. Mirroring, unusual proportions, arm/torso rotation and viewing geometry can alter it.

### Smoothing

Pixel coordinates are computed as `x = x_norm × width` and `y = y_norm × height`. Gaps bounded by valid observations spanning at most 75 ms can support a linear interpolation inside the filter. Frames with missing landmark observations still have missing measurements that require those landmarks. Gaps beyond that span stay missing. Timestamp discontinuities, multi-person detections and abrupt pelvis jumps split segments. Contiguous segments of at least ten frames are resampled to a uniform time grid, filtered with a second-order Butterworth low-pass in both directions, and mapped back to the original times. The default cutoff is 6 Hz and is capped at 40% of the local sample rate. Short segments retain their observed coordinates. The export keeps unfiltered and filtered projections for comparing peaks and timing.

Live preview samples at most eight images per second with one outstanding image. It uses a causal exponential update with `α = 1 − exp(−2π × 3 Hz × Δt)`, resets at gaps or invalid landmarks, and reports coverage over the previous two seconds. Live samples are useful for framing. Saving a recording submits its full decoded sequence for offline measurements and gait analysis.

## Measurement definitions

For a joint at **B**, let **u** = **A** − **B** and **v** = **C** − **B** in pixels. The internal angle in degrees is `acos(clamp((u · v) / (‖u‖ ‖v‖), −1, 1)) × 180 / π`. The joint vectors each need to exceed the default two-pixel floor. Clip-level statistics use finite measurements and include mean, median, minimum, maximum, population standard deviation, max minus min (range of motion) and peak absolute value where provided.

| Feature | Required landmarks | Calculation | View | Unit | Quality conditions and limitations |
| --- | --- | --- | --- | --- | --- |
| Left and right knee internal angle | Ipsilateral hip, knee, ankle | Dot-product internal angle | Side | deg | Three valid non-degenerate points. Foreshortening changes the projection. |
| Left and right knee flexion | Ipsilateral hip, knee, ankle | 180° minus internal angle | Side | deg | Same as knee internal angle. |
| Trunk–thigh angle and excursion | Ipsilateral shoulder, hip, knee | Internal angle and range | Side | deg | Projected segment convention. Anatomical hip flexion requires another reference. |
| Elbow angle and excursion | Ipsilateral shoulder, elbow, wrist | Internal angle and range | Any | deg | 2D projection. Compare the same camera geometry across recordings. |
| Forward trunk lean | Shoulders and hips, single valid pair fallback | `atan2(shoulder_x − hip_x, hip_y − shoulder_y)`, signed by facing | Side | deg | Camera image vertical. Positive toward facing direction. Camera roll biases it. |
| Lateral trunk lean | Both shoulders and hips | Midpoints and same image vertical, positive toward image right | Front or rear | deg | All four landmarks. Camera roll biases it. |
| Pelvic and shoulder tilt | Bilateral hips or shoulders | Line tilt from image horizontal, positive down toward image right | Front or rear | deg | Requires horizontal separation. Reflects camera geometry and the projected line. |
| Knee alignment | Ipsilateral hip, knee, ankle | Unsigned frontal projection of 180° minus angle | Front or rear | deg | Projection gives apparent bend magnitude. |
| Vertical hip displacement | Both hips and shoulders | `(median hip_y − hip_y) / median torso length` | Side | torso lengths | Stable framing and perspective are needed. Cycle peak-to-peak excursion uses accepted cycles. |
| Initial contact and toe-off | Both heels and foot indices, ipsilateral ankles and hips, torso | Bands near a local projected ground proxy and forward-to-back sweep | Side | s, frame | Visible feet, known direction, adequate cadence sampling and repeated alternating flight evidence. Experimental. |
| Step, stride, stance, swing and cadence | Accepted contact and toe-off events | Timestamp differences and 60 divided by mean step interval | Side | s, fraction, steps/min | Requires an accepted alternating sequence. All durations are estimates. |
| Foot position at contact | Ipsilateral ankle and hip | Facing-corrected horizontal ankle-to-hip distance at contact divided by torso length | Side | torso lengths | Projected reaches. Physical distance requires calibration. |
| Phase-matched knee comparison | Ipsilateral hip, knee, ankle and accepted contacts | Same-foot cycle normalization, mean curves, peak/range differences and waveform RMS | Side | deg | Requires two complete knee curves per side for comparison. |
| Arm-motion consistency | Elbow landmarks and accepted cycles | Statistics of per-cycle elbow-angle excursion | Side | deg | Elbow excursion proxy. Coverage and timing both limit support. |
| Physical length, speed and foot-strike type | Calibrated scene or independent contact evidence | Withheld | — | — | Needs a calibrated ground/camera reference or evidence resolving first contact by sole region. |

### Gait and phase matching

The experimental estimator uses the lower projected point of the heel and forefoot, comparing it with a rolling upper quantile of that side's image y trajectory. An episode must enter a near-ground band, sweep posteriorly relative to the hip, and then exit a wider band. Contact is assigned to the first core-band frame and toe-off to the first frame beyond the wider band. Thresholds belong to `GaitConfig`. They are software gates for this projection method. Kinematic event estimation is an established research approach, and force data provide an independent timing reference. The sources below describe methods with different inputs and their own validation data. [Comparison of running event methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC3266867/), [FootNet validation study](https://pmc.ncbi.nlm.nih.gov/articles/PMC8351929/).

The chain needs alternating contacts, time bounds, compatible timestamps, and directly observed evidence that both feet were clear of their projected ground bands. Observations must bound the interval and gaps must stay under the configured tolerance. Adjacent step intervals are checked for consistency. Running status requires enough such transitions to form a complete same-foot cycle. Sequences are split on invalid transitions. Step time spans alternate contacts. A cycle spans consecutive contacts of the same foot and is divided into stance and swing at the estimated toe-off. Cadence uses only accepted step intervals. Left-right step times are grouped by ending foot.

Knee curves are resampled to 101 equally spaced phase percentages only when the full cycle is supported. Curves are averaged by side. The phase-matched RMS is the square root of the mean squared difference across the sampled phases. Signed peak and range differences are left minus right. Measured knee flexion at contact and toe-off, and stance and swing statistics, are kept per cycle. Instantaneous left-right knee difference stays out of the active report. The gait estimator is deliberately selective about footage with occlusions, coarse temporal resolution, turns, panning, uncertain ground projection or little observed flight.

### Reliability and observations

Coverage is valid measurement frames divided by all analyzed frames. Five samples are required to publish an aggregate. At 80% or higher, labels indicate high coverage; other available measurements receive limited coverage. Unsupported views and missing evidence carry explicit reasons. Confidence, detection and coverage are diagnostics and do not quantify biomechanical accuracy. The active observations state values from high-coverage metrics, accepted gait estimates or within-runner comparisons. No reference ranges are applied.

The `posture_review` report field gives view-specific review cues for trunk lean when a measurement has high coverage and the valid samples span at least one second. The timestamp points to a valid sample closest to the clip median. Knee comparison guidance requires accepted phase-aligned cycles on both sides. When a cue cannot be supported, the report can suggest a better recording angle or framing. The cues ask the runner to verify a pattern in the footage and compare a repeat at the same pace.

## API and data provenance

| Method | Route | Contract |
| --- | --- | --- |
| POST | `/api/analyze-video` | Authenticated full clip analysis persisted in SQLite history |
| POST | `/api/pose-analysis` | Standalone compatibility analysis with UUID-based artifact URLs |
| GET | `/api/analysis-progress/{id}` | Stage and measured phase frame counters for a submitted UUID |
| WS | `/api/pose-preview` | JPEG frames in sequence, causal preview JSON |
| GET | `/api/analyses` | Account history |
| GET | `/api/analyses/{id}/video` | Overlay with account auth or an expiring playback URL |
| GET | `/api/analyses/{id}/report` | Account JSON report |
| GET | `/api/analyses/{id}/artifacts/{measurements,windows}` | Full ZIP or historical window CSV |

Multipart fields include `file`, optional `camera_view`, `facing_direction`, enhancement settings and `progress_id`. Account camera recordings set `source_type=camera`. Each report includes model, camera, quality and timing metadata, structured measurements and per-metric availability, bounded timeline plots and event/cycle previews, observations, warnings, configuration, elapsed time and artifact URLs. Older clients can use summary fields and window CSVs. The canonical results are the structured measurement and gait sections. Stage polling is in-memory in the server process. Two file-analysis workers and one live preview can run at once. Frames are streamed through decode and rendering, with compact trajectories retained in memory.

The measurements ZIP contains one `frames.csv` row per decoded frame, one `landmarks.csv` row per frame and landmark, untruncated `gait.json`, and `analysis.json`. CSV blanks and JSON nulls represent missing observations. Units are specified in the report and column names. The report inside the ZIP records elapsed time before its own encoding. The API report also includes total elapsed time. Chart downsampling is for display and the exports keep frame-level values.

## Evaluation protocol

1. Select clips that cover camera angles, occlusion, brightness, runner size, settings, camera stability, and frame rates. Include walking, standing and no-person negatives. Label view and motion independently.
2. For 2D angle error, have independent raters annotate the same anatomical landmarks in the decoded frame or provide comparable calibrated 2D projections. Use the conventions in the table and record frame IDs, units and where a landmark cannot be rated. Compare measured samples and report reference and measured coverage separately.
3. Annotate initial contact and toe-off from synchronized force data if available. High-frame-rate manual annotation can serve as a video reference with frame-resolution uncertainty. Report matched counts, unmatched estimates and missed events with the matching tolerance, and compare cadence over the same interval.
4. Run matched analyses with and without filtering or image enhancement. Compare coverage, error, actual peak preservation, timing and processing cost. Freeze the configuration before held-out evaluation.
5. Use `scripts/evaluate_pose_analysis.py` with the ZIP and optional `--reference-metrics` CSV containing `frame,metric,value,unit`, `--reference-events` CSV containing `timestamp,side,type`, and `--reference-cadence` in steps/min. Events are matched one-to-one by side and type within `--event-tolerance` seconds. The script reports MAE, RMSE, mean bias, coverage, event counts, cadence error where measurable, and runtime.

Mathematical and software correctness are covered by unit and integration tests. Real-video smoke tests verify end-to-end behavior and reproducibility. Annotated benchmark accuracy, injury outcomes and generalization to new capture settings require separate experiments.

MediaPipe implementation reference for the timestamped Tasks API. [Google AI Edge Pose Landmarker](https://developers.google.com/edge/api/mediapipe/python/mp/tasks/vision/PoseLandmarker).

### Local verification results

The recorded environment used Windows, an Intel Core i9-13900H, Python 3.11.5, OpenCV 5.0.0.93 and MediaPipe 1.0.1 with the CPU XNNPACK delegate. The smoke tests used local repository footage and omitted independent reference labels.

| Clip | Decoded frames | View used | Valid pose coverage | Example outcome |
| --- | ---: | --- | ---: | --- |
| `RUN_SIDE_03.mp4` | 240 | Automatic side | 100.0% | Mean knee flexion 62.72° left (85.4% metric coverage) and 45.13° right (76.7%). Mean forward trunk lean 6.40°. |
| `RUN_SIDE_05.mp4` | 497 | Side override | 98.8% | Mean left knee flexion 55.99°. |
| `RUN_FRONT_05.mp4` | 208 | Front override | 50.5% | Mean lateral lean 9.93°. Sagittal knee flexion withheld. |
| `RUN_REAR_03.mp4` | 224 | Rear override | 99.6% | Mean lateral lean 1.25°. Sagittal knee flexion withheld. |
| `RUN_COMBINED_01.mp4` | 318 | Changing view | — | Analysis withheld after detecting a view change. |

The 240-frame side clip took 13.89 seconds with H.264 overlay and ZIP generation, about 17.3 frames per second end to end. The overlay decoded as 240 H.264 frames and the ZIP contained 240 frame rows and 7,920 landmark rows. Two baseline runs of this clip returned the same left knee flexion and coverage. Automatic enhancement chose zero frames on the original. On a darkened copy, it processed 240 of 240 frames and left knee-flexion coverage changed from 87.9% to 89.6%. The changed frames and outputs support an A/B software comparison. Reference data are needed to measure accuracy.

In separate 96-frame derivative checks, masking the lower image area reduced left knee coverage to 18.8% while torso pose coverage stayed at 99.0%. Heavy Gaussian blur produced no valid pose. A fixed pose repeated across the clip produced supported projected angles and unavailable cadence. The sampled real clips did not meet the gait acceptance gates. Automated trajectory fixtures exercise positive gait events, known cadence, phase matching and failure cases. The browser-facing WebSocket was tested with decoded frames and the physical camera was outside these smoke tests.

### File inventory

| Change | Files |
| --- | --- |
| Added offline analysis modules | `src/runform/pose/acquisition.py`, `offline.py`, `signals.py`, `biomechanics.py`, `gait.py`, `reporting.py` under the same directory |
| Added live and web modules | `src/runform/pose/live.py`, `frontend/src/components/LivePosePreview.jsx`, `frontend/src/components/PoseAnalysisResults.jsx`, `frontend/src/utils/analysis.js` |
| Added evaluation, tests and documentation | `scripts/evaluate_pose_analysis.py`, `tests/test_mediapipe_pipeline.py`, `docs/mediapipe-pipeline.md`, `requirements-yolo.txt` |
| Updated backend and existing pose utilities | `src/runform/__init__.py`, `src/runform/api.py`, and `angles.py`, `detector.py`, `encoding.py`, `landmarks.py`, `metrics.py`, `service.py`, `temporal_analysis.py`, `video.py` under `src/runform/pose` |
| Updated existing web views and configuration | `frontend/src/App.jsx`, `frontend/src/App.css`, `frontend/vite.config.js`, and `AnalysisHistoryView.jsx`, `BiomechanicsGuideView.jsx`, `LandingPage.jsx`, `LiveCameraView.jsx`, `VideoUploadView.jsx` under `frontend/src/components` |
| Updated setup and documentation links | `pyproject.toml`, `requirements.txt`, `README.md`, `docs/README.md` |
