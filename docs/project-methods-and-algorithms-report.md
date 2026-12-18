# RunForm: Methods, Algorithms, Equations, and Research Rationale

**Purpose.** This report records what the current repository implements, the engineering reasons that appear to motivate those choices, their alternatives, and the main research limitations. It is a code-based methods inventory, not a claim that the system has been clinically validated or that one algorithm won a benchmark. Before using it in a thesis or paper, cite the primary literature, pin exact model/library versions, and validate the measurements on a labelled dataset.

## 1. System overview

RunForm has two distinct pose-analysis routes. They share the idea of estimating body landmarks from video, but their models, intended usage, and post-processing are not interchangeable.

| Route | Implementation | Strength / intended use | Main constraint |
|---|---|---|---|
| Multi-person running analysis | Ultralytics YOLOv8-Pose (`yolov8n-pose.pt` by default), custom IoU tracker, 1€ keypoint filters, 2D biomechanics and rule-based feedback | Detects multiple people in a frame and keeps separate track IDs; supports per-frame running-form metrics | 17 COCO landmarks; 2D image geometry; custom tracker is simple and may switch IDs in crowded scenes |
| Single-person temporal analysis | MediaPipe Pose / Pose Landmarker (`num_poses=1` for Tasks API), 33 landmarks | CPU-friendly single-person landmarks, temporal summaries, per-window quality/reliability output | One person; temporal statistics are currently time-window based rather than stride-phase based |

The frontend/API also offers image/video quality enhancement. Enhancement is preprocessing; it does not itself estimate pose or prove improved measurement accuracy. The source code for the end-to-end multi-person route is in [`pipeline.py`](../src/runform/pipeline.py), the YOLO wrapper in [`detector.py`](../src/runform/detection/detector.py), and the MediaPipe wrapper in [`pose/detector.py`](../src/runform/pose/detector.py).

## 2. Pose estimation

### 2.1 YOLOv8-Pose

The detector calls Ultralytics with a confidence threshold (default 0.5), inference image size (640), and an optional device. For each person it reads a bounding box, person confidence, and 17 COCO keypoints (nose, eyes, ears, shoulders, elbows, wrists, hips, knees, ankles). It returns a list, so multiple people can be represented in one frame. The project currently uses the nano pose checkpoint by default, which is an engineering choice favoring lower compute cost; the repository does not contain a project-specific comparison proving it is the best accuracy/speed point. Ultralytics describes its pose outputs as instance boxes plus keypoint coordinates/confidences. [Ultralytics pose task documentation](https://docs.ultralytics.com/tasks/pose/)

**Why this family fits this route:** the existing pipeline needs person instances and body joints for potentially more than one runner, and YOLO returns those together. Compared with a single-person tracker such as the configured MediaPipe Tasks route, this is a better fit for multiple simultaneous people. It is not necessarily more accurate or faster on every device; that needs an evaluation using the same videos, hardware, and scoring protocol.

**Alternatives:** a newer/specialized YOLO pose checkpoint may improve accuracy or speed on particular hardware, at the cost of new weights, version migration, and possible latency. OpenPose or HRNet-style top-down systems can offer alternative keypoint detail/accuracy but generally add compute and deployment complexity. MediaPipe is attractive for on-device single-person use and provides a richer 33-landmark topology, but the current Tasks configuration detects one person. A fair selection study should compare keypoint error, missed detections, identity switches, throughput, and memory on representative running footage.

### 2.2 MediaPipe Pose

The wrapper supports either the legacy `solutions.pose` backend or the newer Tasks API, depending on the installed MediaPipe package. The Tasks backend is configured with `num_poses=1`; it reads normalized landmarks, visibility/presence, and estimated z values. MediaPipe's BlazePose work was designed for real-time on-device pose tracking and predicts 33 body keypoints. [Bazarevsky et al., *BlazePose: On-device Real-time Body Pose tracking*](https://arxiv.org/abs/2006.10204)

The project calculates its reported angles from x/y image coordinates. The available z coordinate is not used for these angle calculations, so these are **2D projected angles**, not 3D joint angles. MediaPipe is a pragmatic single-person route because it is lightweight and supplies landmarks useful for whole-body analysis. A 3D pose model could represent out-of-plane motion better, but its estimated depth still requires validation and is not a substitute for calibrated motion capture.

## 3. Tracking and smoothing in the YOLO route

### 3.1 Person association

`RunnerTracker` computes intersection-over-union (IoU) between each detection box and each existing track box. It greedily assigns the highest-IoU pairs while IoU is at least 0.3. Unmatched detections create new IDs; unmatched tracks are retained for up to 30 missed frames. This is deliberately simple and inexpensive, but it uses box overlap only: it does not use appearance embeddings, pose similarity, or a globally optimal assignment.

**Alternatives:** Hungarian assignment can optimize the total matching score rather than making locally greedy matches, with modest extra bookkeeping. SORT adds motion prediction (Kalman filtering) to association; DeepSORT/ByteTrack-style approaches add appearance or more careful detection association and can reduce identity switches in crowded/occluded scenes. They also add complexity and tuning. A tracker comparison should report ID switches, track fragmentation, and runtime on multi-runner videos.

### 3.2 1€ filter

Each x and y keypoint coordinate is passed through a separate 1€ (One Euro) adaptive low-pass filter, configured at the video FPS with `mincutoff=1.2`, `beta=0.01`, and derivative cutoff 1.0. The derivative is smoothed; its magnitude raises the signal cutoff so the filter smooths jitter at low movement speeds but responds faster when movement is rapid. In simplified notation:

\[
\hat{d}_t=LPF_{f_d}\!\left(\frac{x_t-\hat{x}_{t-1}}{\Delta t}\right),\qquad
 f_c=f_{min}+\beta|\hat{d}_t|,\qquad
 \hat{x}_t=LPF_{f_c}(x_t).
\]

This is selected to balance jitter reduction and lag for moving landmarks. A fixed exponential moving average is simpler but has the same smoothing at slow and fast motion, so it either jitters or lags. A Kalman filter can incorporate a motion model and uncertainty, but requires a more elaborate state/noise model. The 1€ filter is not a biomechanical estimator and can still attenuate peaks; parameters should be tuned against unsmoothed reference trajectories. The algorithm is described by Casiez, Roussel, and Vogel (2012), [*1€ Filter: A Simple Speed-based Low-pass Filter for Noisy Input in HCI*](https://doi.org/10.1145/2207676.2208639).

## 4. Joint-angle and movement equations

For three 2D points A, B, C, with B the joint, the code builds vectors \(\vec{BA}=A-B\) and \(\vec{BC}=C-B\), then computes the included angle:

\[
\theta_B=\cos^{-1}\!\left(\frac{(A-B)\cdot(C-B)}{\|A-B\|\,\|C-B\|}\right)\frac{180}{\pi},\quad 0^\circ\leq\theta_B\leq180^\circ.
\]

The cosine is clamped to [−1, 1] for floating-point safety. In the MediaPipe path, degenerate segments return missing (`None`); in the YOLO `BiomechanicsCalculator`, a zero-length vector currently returns 0 degrees. This difference should be reconciled before treating the two paths as numerically equivalent.

| Metric | Points / formula | Interpretation and caveat |
|---|---|---|
| Knee angle | Hip–knee–ankle angle at knee | 2D included angle; extension is near 180°, flexion reduces it. It is not a 3D anatomical coordinate-system angle. |
| Hip angle | Shoulder–hip–knee angle at hip | Segment included angle; simplified proxy and sensitive to side-view projection. |
| Trunk lean | Midpoint shoulders S and hips H; \(\theta=\operatorname{atan2}(S_x-H_x, H_y-S_y)\,180/\pi\) | Upright is 0°. Positive means image-right lean, not inherently biomechanical forward lean: interpretation depends on runner direction and camera view. |
| Bilateral knee difference | \(D=\theta_L-\theta_R\); asymmetry \(|D|\) | Computed only when both sides are available. Image-plane comparisons can be invalid when the view is unsuitable. |
| Descriptive summary | Mean \(\bar{x}=\sum x_i/n\); population SD \(\sqrt{\sum(x_i-\bar{x})^2/n}\); ROM \(=\max(x)-\min(x)\) | Summaries of valid finite frame values; not stride-specific extrema unless frames are segmented into gait phases. |
| Pose coverage | Valid pose frames / total frames | Coverage/confidence proxy, not measurement accuracy. |

Code references: [`angles/calculator.py`](../src/runform/angles/calculator.py), [`pose/angles.py`](../src/runform/pose/angles.py), and [`features/extractor.py`](../src/runform/features/extractor.py). The temporal route includes guarded trunk-angle range-of-motion handling around the ±180° wrap and measurement plausibility checks; see [`pose/quality.py`](../src/runform/pose/quality.py) and [`pose/temporal_analysis.py`](../src/runform/pose/temporal_analysis.py).

## 5. Foot-strike estimation and feedback

The YOLO route labels a frame's side as heel, midfoot, forefoot, or unknown using the shank angle relative to vertical:

\[
\phi=\operatorname{atan2}(x_{ankle}-x_{knee},\;y_{ankle}-y_{knee})\frac{180}{\pi}.
\]

If the ankle is geometrically below the knee, angles greater than +8° are labelled heel strike; below −2° are forefoot; values between are midfoot. The code keeps a 15-frame history and computes a vertical displacement value, but that velocity value does **not** currently determine an initial-contact event; the method classifies each valid frame from geometry. Therefore the repository's “foot strike” output should not be described as validated touchdown detection. The thresholds are configurable heuristics and require comparison against force plates or expert annotations.

`RiskAdvisor` is a deterministic rule engine. It compares knee extension, trunk lean, left/right knee difference, and strike type with configured thresholds, adds flags/recommendations, and maps a small integer score into low/moderate/high categories. The project does not train an injury-prediction model and does not establish medical risk. Its feature extractor explicitly leaves cadence unavailable (`None`) pending validated gait-event detection.

**Why rules here:** thresholds are transparent, fast, and easy to inspect in an early prototype. A supervised model might capture nonlinear combinations, but requires representative labelled outcomes, leakage-safe subject-level splits, calibration, external validation, and careful clinical interpretation. Random Forest/gradient boosting could be tested on the current engineered tabular features; temporal CNN/LSTM/Transformer models could use sequences but require substantially more labelled videos. Until those labels and validation exist, replacing transparent rules with an unvalidated classifier would not establish better advice.

## 6. Temporal statistics and quality control

The MediaPipe path summarizes frame-level values for the full video and configurable fixed-duration windows (2 seconds by default). It computes means, population standard deviations, minima, maxima, range of motion, knee asymmetry, pose coverage, and reliability indicators. Optional centered moving-average smoothing is available; default window size 1 means no additional moving average. A detected pose can still have missing individual measurements when landmarks fail confidence or plausibility checks.

Quality controls reject or flag missing/degenerate and implausible measurements, retain raw values for inspection, and calculate a software reliability score from frame coverage, landmark visibility, valid measurements, and stability. A quality/reliability score measures internal consistency and availability; it is not ground-truth accuracy. Time windows are easy to implement and useful for trends, but do not isolate stance/swing or comparable gait-cycle phases. Gait-event segmentation could enable phase-specific peak angles and stride-level variability, provided event timing is validated.

The camera viewpoint metadata belongs to posture/form interpretation, not image enhancement. Side view is important for sagittal knee/hip and forward trunk interpretation; frontal/rear views are useful for different frontal-plane observations. These 2D measurements should not be fused as though they were one plane. Systematic reviews report that 2D running analysis can show useful reliability while validity versus 3D varies by metric and plane; caution is especially warranted for hip, pelvis, and trunk measures. See [Leporace et al. (2023)](https://doi.org/10.1016/j.jbiomech.2023.111747) and [Hensley et al. (2022)](https://doi.org/10.1016/j.ptsp.2022.08.001).

## 7. Video enhancement

Enhancement is an optional preprocessing stack in [`pose/enhancement.py`](../src/runform/pose/enhancement.py). It can apply selected filters sequentially with per-filter strengths:

| Filter | Implementation | Tradeoff |
|---|---|---|
| Auto | Gray-level Laplacian variance, mean brightness, and standard deviation classify blur/low light/low contrast; conditionally applies low-light lift or CLAHE and sharpening | Fast heuristics; thresholds may not generalize across content/cameras, and sharpening cannot recover information absent from a blurred frame |
| Unblur / sharpen | Unsharp mask: original plus a scaled high-frequency residual from Gaussian blur | Cheap and familiar; can amplify noise/ringing and is not true deconvolution |
| Contrast | CLAHE on LAB luminance | Local contrast enhancement with color channels retained; may amplify noise or create unnatural local contrast |
| Low-light boost | Gamma lookup-table transform plus mild CLAHE | Low-cost brightness/shadow lift; can clip highlights and increase noise |
| Denoise | Bilateral edge-preserving spatial filter | Reduces noise while retaining edges; may soften fine landmark detail and costs more than simple blur |

Filters can be stacked, for example low-light boost followed by sharpen. The order matters because each filter changes the input to the next. Neural enhancement or learned deblurring may improve difficult footage but adds model latency, dependencies, and possible hallucinated texture; a controlled pose-accuracy comparison is needed before claiming it helps biomechanics. Enhancement may improve visual appearance without improving landmark accuracy, so compare detector outputs against ground truth before citing that as a method benefit.

## 8. Why not other methods? Decision summary

| Current choice | Practical reason consistent with code | Stronger alternative when… | Cost / evidence needed |
|---|---|---|---|
| YOLOv8-Pose for multiple people | Returns per-person boxes and landmarks; supports multiple detections | Use a newer YOLO pose model if it improves your target-device benchmark; use top-down/high-resolution methods if keypoint precision is more important than throughput | Benchmark speed, AP/PCK, missed detections, and ID continuity on the same dataset |
| MediaPipe for one person | Lightweight single-person landmarks and real-time-oriented design | Use multi-person pose if several runners matter; calibrated 3D/multi-camera capture if out-of-plane kinematics matter | Device benchmark plus coordinate-level validation; 3D equipment raises setup cost |
| Greedy IoU + 1€ filter | Low-complexity association and adaptive smoothing | Kalman/Hungarian or appearance-aware tracking if crowded scenes cause identity switches; tune smoother if peaks are attenuated | Measure ID switches and angle waveform error against references |
| 2D dot-product angles | Simple, interpretable geometry from ordinary RGB footage | 3D anatomical angles when full 3D motion and calibration are available | Calibration, anatomical coordinate definitions, markers/reference system, and validation |
| Rule thresholds | Explainable and works without training labels | Supervised prediction if a sufficiently large, representative labelled cohort exists | Subject-wise validation, external test cohort, calibration, bias analysis, and clinical review |
| Fixed-duration windows | Simple longitudinal summaries without needing event labels | Gait-cycle segmentation for phase-specific outcomes | Validated event labels/force data and sensitivity analysis to event error |
| Classical image filters | Fast, inspectable, low dependency cost | Learned enhancement if objective quality and pose metrics improve | Runtime/quality/artifact analysis and no synthetic landmark shifts |

These are methodological tradeoffs, not claims that the alternatives are categorically better.

## 9. Important limitations and a thesis validation plan

1. **2D projection:** camera viewpoint, perspective, occlusion, and out-of-plane motion affect angles. No calibrated camera model is applied in the angle formulas.
2. **No evidence of clinical validity in this repository:** thresholds and reliability scoring are software checks, not medical validation. Do not phrase the UI's risk category as a diagnosis or individualized injury probability.
3. **Foot-strike event limitation:** current code classifies frames from shank orientation and does not robustly locate initial contact using the stored vertical displacement history.
4. **No trained injury model:** the exported features are candidate predictors only. Cadence is explicitly not computed.
5. **Backend differences:** YOLO and MediaPipe use different landmark definitions, confidence handling, and degenerate-angle behavior. Compare them explicitly rather than pooling their values by default.
6. **Preprocessing effects:** enhancement can alter pixel edges and potentially move detected landmarks; test every filter and stack against unprocessed footage.

For a defensible research study, collect or select running videos with synchronized reference measurements (e.g., calibrated 3D motion capture and/or force-plate events), predefine camera views and running speed, and split training/validation/test by participant. Report absolute error and bias with confidence intervals, limits of agreement, repeatability, detection coverage, and event timing error. Include ablations for detector, smoothing, enhancement, and camera view. Compare models on identical hardware and recordings. Define target outcomes before trying injury prediction; avoid using future injury labels that leak participant or session information across splits.

## 10. Repository map for further study

- Overall structure and execution: [`pipeline.py`](../src/runform/pipeline.py), [`api.py`](../src/runform/api.py)
- YOLO: [`detection/detector.py`](../src/runform/detection/detector.py)
- Tracking and 1€ filter: [`tracking/tracker.py`](../src/runform/tracking/tracker.py)
- Joint geometry: [`angles/calculator.py`](../src/runform/angles/calculator.py), [`pose/angles.py`](../src/runform/pose/angles.py)
- Foot-strike heuristics and feedback: [`footstrike/detector.py`](../src/runform/footstrike/detector.py), [`feedback/advisor.py`](../src/runform/feedback/advisor.py)
- Temporal metrics, features, and quality: [`pose/temporal_analysis.py`](../src/runform/pose/temporal_analysis.py), [`features/extractor.py`](../src/runform/features/extractor.py), [`pose/quality.py`](../src/runform/pose/quality.py)
- Enhancement: [`pose/enhancement.py`](../src/runform/pose/enhancement.py)
- Existing specifications: [`temporal-analysis.md`](temporal-analysis.md), [`pose-measurement-quality.md`](pose-measurement-quality.md), [`ml-feature-extraction.md`](ml-feature-extraction.md), [`ml-feature-specification.md`](ml-feature-specification.md)

## References

1. Bazarevsky, V. et al. (2020). *BlazePose: On-device Real-time Body Pose tracking*. arXiv:2006.10204. https://arxiv.org/abs/2006.10204
2. Casiez, G., Roussel, N., & Vogel, D. (2012). *1€ Filter: A Simple Speed-based Low-pass Filter for Noisy Input in Human-Computer Interaction*. CHI 2012. https://doi.org/10.1145/2207676.2208639
3. Hensley, C. P. et al. (2022). *Reliability and validity of 2-dimensional video analysis for a running task: A systematic review*. Physical Therapy in Sport, 57, 16–33. https://doi.org/10.1016/j.ptsp.2022.08.001
4. Leporace, G. et al. (2023). *Validity and reliability of two-dimensional video-based assessment to measure joint angles during running: A systematic review and meta-analysis*. Journal of Biomechanics, 157, 111747. https://doi.org/10.1016/j.jbiomech.2023.111747
5. Ultralytics. *Pose Estimation task documentation*. https://docs.ultralytics.com/tasks/pose/
