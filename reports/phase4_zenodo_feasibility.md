# Phase 4A: synchronized dual-system Zenodo feasibility audit

Audit date: 2026-12-20. Branch: `phase-4-q2e-gate-cp`. Dataset creator: Capital University of Physical Education and Sports.

**Decision: the published dataset does not currently support supervised RunForm Quality-to-Error training or an independent MediaPipe running-angle evaluation.** Its archives contain optical trajectories and exported YOLO keypoints, but no original RGB recordings. The supplied materials also do not establish smartphone-to-optical frame alignment, camera projection, or a validated marker-to-joint-centre mapping. These are separate blockers. No new model fitting, frontend changes, Git commits or pushes were performed. Existing Pipelines work and Phase 3 artifacts were preserved.

## Version, licence and public access

The requested [v2 record, 18399031](https://zenodo.org/records/18399031), has a newer [v3 record, 19720803](https://zenodo.org/records/19720803), DOI `10.5281/zenodo.19720803`. The official latest-version API returned v3 with version index 2 and `is_last=true`. The v3 record was created on 2026-04-24; its metadata retains publication date 2026-01-26. Both versions declare **CC BY 4.0**. Attribute the dataset creator, title, versioned DOI and licence, and identify any preprocessing when reusing data.

Public JSON and exact byte-range downloads succeeded without credentials. The browser research tool could not open the landing pages in this environment; the findings below come from successful direct official API responses and archive reads. API snapshots are retained locally under `data/processed/phase4/zenodo/`. Public access does not require the SharePoint authentication used by the separate Pipelines candidate.

Official endpoints used:

- [Requested version metadata](https://zenodo.org/api/records/18399031)
- [Latest-version resolution](https://zenodo.org/api/records/18399031/versions/latest)
- [Pinned v3 metadata and download links](https://zenodo.org/api/records/19720803)

| Archive | v2 bytes | v3 bytes | Contents verified |
|---|---:|---:|---|
| `01_participant_metadata.zip` | 10,315 | 10,315 | One participant spreadsheet |
| `02_marker_based_data.zip` / `02_markerbased_data.zip` | 654,188,118 | 654,187,990 | 99 TRC files; 121 entries including directories |
| `03_markerless_data.zip` | 485,784,173 | 485,784,479 | 294 CSV files; 358 entries including directories |
| `04_ code_and_model_data.zip` | 45,392 | 45,392 | Three Python scripts and one OpenSim model |

The small archives have identical published MD5 values across versions; existing local copies passed those checks and ZIP CRC validation. Both large archives have changed archive MD5 values. After removing the archive-root prefix and normalizing participant directory padding (`1` to `01`, etc.), **all 99 optical and all 294 markerless members have matching paths, uncompressed sizes and CRC32 across versions**. This supports a packaging/path change; it is not a cryptographic verification of every large-archive member. No new RGB or calibration files appear in v3. The complete central-directory listings and published checksums are in [inventory](phase4_zenodo_inventory.csv) and [machine-readable audit](phase4_zenodo_audit.json).

## Actual video, optical and participant contents

The record description states that seven OptiTrack cameras acquired anatomical markers at 120 Hz, two smartphones acquired motion at 30 Hz, and 21 male university physical-education students performed seven activities. It describes synchronized video and raw C3D data. **The inspected archive inventories do not substantiate the video/C3D delivery claim:** the optical archive contains only TRC files, and the markerless archive only CSV files. No image, video, C3D, separate calibration, synchronization manifest or README files are present in these four archives.

`yolov8_data_extraction.py` loads `yolov8n-pose.pt`, reads `.mov` files from an external local folder, and writes detections containing `frame, person, keypoint, x, y, confidence`. Its references to source movies are not downloadable movies. `markerless_data_clean.py` selects a primary person, smooths coordinates and interpolates short gaps; it can assign confidence 0.7 to interpolated points. Thus the supplied keypoints are processed model outputs, not independent optical reference annotations or raw RGB input to RunForm. They cannot supply image brightness, blur or contrast.

The participant spreadsheet has 21 populated IDs (1 through 21), with gender, age, height, weight and birth-date columns. Personal values were not copied into the audit. Both archives contain these participant directories; v3 uses zero padding for IDs below 10. Markerless files provide `front` and `side` views for all seven activity labels for all 21 IDs. Left/right anatomical side, phone identity, camera orientation and calibrated image dimensions are not established by those folder labels.

Only **13 participants have an optical `Walk_8km.trc`**: `02, 04, 05, 06, 07, 08, 11, 13, 14, 15, 16, 19, 21`. The other optical activities have incomplete coverage too. The corresponding 42 markerless `Walk_8km.csv` files cover 21 participants and two views. These filenames provide candidate associations; they do not verify synchronization. For the selected participant, the CSV action label is `慢跑` (jogging), and the cleaning code maps `walk8` to that activity. The filename suggests the protocol speed; treadmill speed was not independently measured.

## Selected jogging sample acquired and inspected

Only these two v3 motion members were downloaded, through the existing `runform.ml.datasets.ZenodoRanges` helper:

| Member | Uncompressed bytes | CRC32 (decimal) |
|---|---:|---:|
| `02_markerbased_data/13/Walk_8km.trc` | 15,922,648 | 980654874 |
| `03_markerless_data/13/side/Walk_8km.csv` | 5,641,669 | 2041817538 |

The selected-member range requests totalled 8,565,348 response-body bytes, including ZIP headers and directories; separate inventory requests are additional. No complete large archive or unrelated movement payload was downloaded. ZIP member CRCs and sizes passed. Local SHA-256 fingerprints are recorded in the audit JSON. Full large-archive MD5 verification was not possible without downloading the full archives.

Local files: `data/processed/phase4/zenodo/p13_Walk_8km.trc` and `p13_Walk_8km.csv`. These raw data remain ignored by Git.

The existing `runform.ml.reference.read_trc` parser successfully read the optical member:

- 14,596 samples, 39 markers, `DataRate=120`, `CameraRate=120`, units `m`.
- Explicit optical times span 0 to 121.625 seconds; median step is approximately 0.008333 seconds.
- Header also records `OrigDataRate=200`, `OrigDataStartFrame=0`, `OrigNumFrames=24326`. This indicates a different original sampling description; no documented resampling/synchronization procedure was found. Use the exported 120 Hz time column for this file, without inferring the source acquisition clock from it.
- No nonfinite coordinates or all-zero marker triplets were observed. This does not establish measurement accuracy or distinguish measured from interpolated samples. The supplied optical supplementary script performs linear interpolation and the inspected TRC has no per-sample measured/interpolated validity flags.

Markers are `LASI, RASI, LPSI, RPSI, C7, CLAV, T10, STRN, RBAK, LFHD, RFHD, LBHD, RBHD, LSHO, LELB, LUPA, LFRM, LFIN, LWRB, LWRA, RSHO, RELB, RUPA, RFRM, RFIN, RWRB, RWRA, LKNE, LTHI, LANK, LTIB, LTOE, LHEE, RKNE, RANK, RTIB, RTOE, RHEE, RTHI`. The supplied `2392_2024_model.osim` contains matching marker names and model definitions. These are surface-marker trajectories; there are no explicitly exported hip joint-centre trajectories in the selected TRC. Model definitions alone do not establish subject-specific scaling, joint-centre reconstruction or agreement with MediaPipe's anatomical point conventions. A complete placement/projection comparison protocol was not found.

The selected side-view CSV has **61,982 rows = 3,646 frames × 17 keypoints**, frame indices 0 through 3645, person index 0, subject ID 13 and view label `s`. Its columns are `frame, person, keypoint, x, y, confidence, subject_id, view_type, action_type, original_filename`. All numeric entries are finite. It contains no frame presentation timestamps, original image dimensions, camera matrix or optical frame association. Finite processed keypoints do not establish source-video detection coverage.

## Synchronization, geometry and valid angles

The description's word “synchronously” and nominal 120:30 rate ratio do not supply a time origin, offset, drift, dropped-frame accounting or trigger mapping. The extraction script increments a frame counter and exports no source timestamps. At the stated nominal 30 Hz, the CSV's last index would correspond to 121.5 seconds; that calculation is an assumption, not a measured presentation timestamp. Similar durations cannot establish zero offset or verify `optical_frame = 4 * video_frame`.

No smartphone intrinsics, distortion parameters, world-to-camera extrinsics, camera-to-trial mapping, pixel geometry or verified alternative 2D comparison protocol was found in the supplied materials. “Calibrated” in the description refers to the optical system and does not establish smartphone calibration. The OpenSim skeletal model does not provide smartphone projection. The TRC supplies XYZ coordinates and units but no verified camera relationship or laboratory-axis-to-image-axis definition for RunForm. No camera/timing elements were found in the model.

| RunForm measurement | Potential optical information | Current comparison status |
|---|---|---|
| Knee angle | Pelvic, thigh, knee and ankle surface markers | Hip/knee/ankle centre conventions, projection and timing unverified |
| Projected trunk-thigh/hip angle | Pelvic, shoulder/trunk and knee markers | Hip centre, segment definitions, projection and timing unverified |
| Trunk lean | Shoulder, spinal and pelvic markers | Image vertical, camera orientation and projection unverified |
| Elbow angle | Shoulder, elbow and paired wrist markers | Joint-centre conventions, projection and timing unverified |

Independent 3D marker-derived quantities could be studied as optical biomechanics with an appropriate protocol. They cannot be directly labelled as RunForm image-plane angle references. Neither substituting YOLO angles as ground truth nor fitting projection/alignment to the same MediaPipe predictions would establish the required independent reference.

**MediaPipe pilot: not executable because original RGB input is absent. MAE, RMSE and bias: undefined. Independently matched frames: 0. Detection coverage: not evaluated.** No reference or accuracy values were fabricated. The audit JSON uses null error values and an explicit blocked status. No blank/zero error should be interpreted as perfect accuracy.

## Participant splitting and conformal calibration

Directory IDs and spreadsheet IDs support candidate participant grouping. Normalize the zero padding and keep all views, activities and derivatives of a participant in one partition. Subject manifests would still need verification if videos are obtained. The present candidate pool for paired jogging is at most 13 participants, not 21 and not the number of frames; the number of validated video-reference pairs remains zero.

Even if all 13 jogging participants became valid, participant-disjoint training/calibration/testing would be small. For ordinary split conformal with one prespecified exchangeable score per calibration participant, the rank is `ceil((n_cal + 1) * (1 - alpha))`. A finite empirical cutoff needs at least 19 calibration participants at 95% coverage or 9 at 90%. Thus this jogging subset cannot support a nontrivial finite 95% participant-level split-conformal bound; 90% would leave only four participants for training and test together. An illustrative 3/9/1 split is mathematically possible but would provide weak training and test evidence, and is not a recommended finalized experiment. Additional frames or two camera views do not increase the independent participant count. These are feasibility calculations, not achieved coverage results. See the existing [training-readiness protocol](phase4_training_readiness.md) for the coverage target and exchangeability assumptions.

Do not assign synthetic, walking or unrelated fitness trials as interchangeable running calibration participants. More independently labelled running participants would be needed for a credible training/evaluation design. Grouped cross-validation could eventually describe error with uncertainty, but does not by itself certify participant-level conformal coverage.

## Completion and exact conditions for reconsideration

The requested feasibility investigation is complete. Acquisition worked, and the selected jogging optical/CSV pair was inspected. A video pilot and valid error experiment are blocked by the published dataset contents, not by a failed download. No further dataset-specific training or projection implementation was started.

Reconsider only after the depositor supplies original jogging RGB recordings, a verifiable participant/trial/camera manifest, video-to-optical timing information, camera calibration or a validated alternative measurement protocol, and marker/joint-centre reconstruction and validity documentation. These are requests for missing evidence; no depositor was contacted. Obtaining videos alone would not resolve the timing and geometry requirements. Continue to preserve the separate Pipelines investigation and existing blind-review workflow.

Verification performed:

- Complete v2/v3 large-archive central-directory inspection and normalized member size/CRC comparison.
- Published MD5 and ZIP CRC checks on the two small archives; size/CRC checks on the two selected v3 members; recorded SHA-256 fingerprints.
- Existing TRC parser plus structural checks on the downloaded CSV, metadata and model.
- Audit consistency assertions for inventory comparison, local sample fingerprints and small-archive integrity passed.
- `python -m pytest tests/test_phase3.py tests/test_cloud_paired.py tests/test_phase4_acquisition.py`: **13 passed**. These software regression tests do not establish dataset accuracy.

New deliverables are this report, `reports/phase4_zenodo_inventory.csv` and `reports/phase4_zenodo_audit.json`. Existing reports, notebooks, source code, models and results were not modified by this Zenodo audit.
