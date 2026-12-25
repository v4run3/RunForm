# Phase 4E • Label recovery and full-video audit

**Rechecked 22 December 2026.** We recovered no independently documented posture labels or verified anonymous participant mappings. The research team may hold unpublished annotations. The public dataset link still resolved to v1 and a repeat literature search did not identify the cited paper. Replaying Phase 4B on all 99 full-video exports reproduced the totals below. The Phase 4D reviewer ZIP retained its original SHA-256.

## Deposit and study

Ian Chester Tabumpama, [Running Posture Analysis Dataset v1](https://data.mendeley.com/datasets/9cr3fjhrzy/1), 8 July 2026, DOI 10.17632/9cr3fjhrzy.1, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). RunForm transformed original videos into pose trajectories, event estimates and feature summaries. The [unversioned public page](https://data.mendeley.com/datasets/9cr3fjhrzy) resolved to v1. The cached publisher dataset.json lists one available version with empty articles, institutions and related_links. A live API refresh returned 403. The [DataCite record](https://api.datacite.org/dois/10.17632/9cr3fjhrzy.1) linked only to its parent DOI.

The publisher describes over 30 participants and names “Comparative Evaluation of Skeleton-Based Graph Convolutional Networks for Multi-Label Distance Running Posture Analysis.” Exact-title and author searches, repository searches including GitHub and Zenodo, institutional searches, OpenAlex and Crossref did not locate a verifiable paper, supplement, annotation repository, public academic email or release beyond v1. OpenAlex returned the dataset for the distinctive title phrase. Crossref's leading results were unrelated. The paper's methods, class vocabulary, label provenance and annotation granularity remain unknown. A title about multi-label analysis cannot establish that the targets were independent human judgments.

The original 1,221,859,887-byte ZIP contained one root with 93 MOV members. Every member name matched files.json. All 93 archive payloads and extracted MOVs matched publisher SHA-256 values. No nested archive, README, spreadsheet, CSV, JSON, annotation file or participant crosswalk was present in the ZIP. Local dataset.json and files.json are API snapshots. The 93 local TXT files contain media probe output. Header checks found 93 video streams and 87 audio streams with technical metadata. Audio was not transcribed. Local inspection images, partial download blocks, processing manifests and analysis outputs carry no verified annotation provenance.

Filenames contain speed or recording tokens. The 49 prefix-bearing recordings give 21 provisional filename groups. Another 44 use IMG counters. None of the 93 local manifest rows has a populated participant_id, verified_labels or label_source. Recording UUIDs, hashes and provisional runner tokens cannot establish identity. No appearance-based matching was performed.

| Requested target | Independent evidence | Available observation |
|---|---|---|
| Overstriding | None recovered | Signed projected foot offset at estimated contact |
| Excessive trunk lean | None recovered | Projected lean in degrees |
| Knee flexion | No reference angle or category | Estimated contact and peak flexion |
| Arm movement | No independent category | Elbow angle and excursion when visible |
| Posture abnormalities and other categories | No verified codebook or assignments | No defensible class counts |

## Rights and deduplication

[Local inventory](phase4c_inventory.csv) has 171 paths and 161 unique hashes. Six hashes occur twice and two three times. Only 93 publisher-verified sources and six originals matched to data/online_clip_tests/sources.csv were processed once per hash. The latter include five CC BY 4.0 and one CC BY-SA 3.0 source. Refer to that registry for creator credits, URLs and licence terms. Their outputs are reported separately as controls, including walking and non-profile views. A source licence alone does not verify a label, consent scope or independent subject.

The [excluded register](phase4e_excluded.csv) records all 62 unmatched hashes, cross-referenced to inventory numbers. Rehashing confirmed 24 pose outputs, 11 crops or overlays, seven software-test or overlay files, two user overlays, 17 other local originals and one hash shared by a local file and user upload. Some appear derived from known clips, but filenames cannot prove the full chain of rights. No separate source permission was recovered for the local collection or upload. All 62 are excluded from extraction and training. Do not count a crop, overlay or duplicated recording as an independent observation.

## Phase 4B replay

The 93 complete existing MediaPipe exports each contain 870 frames. Their manifests matched source hash and recording UUID. Phase 4E reused exported observed coordinates, frame features, gait events and cycles, then reran Phase 4B validity, measurement and comparison logic. Six external videos were decoded and processed afresh. Original Phase 4D windows and files were preserved. Full-clip and short-window counts can differ due to coverage and time-dependent filtering.

| Source | Videos | Accepted / rejected | Pose-positive frames | Videos with unflagged events | Accepted strides |
|---|---:|---:|---:|---:|---:|
| Mendeley v1 | 93 | 57 / 36 | 80,868 / 80,910 (99.95%) | 57 / 93 (61.29%) | 628 / 635 |
| External controls | 6 | 0 / 6 | 2,574 / 2,947 (87.34%) | 0 / 6 | 0 candidates |
| Combined processing | 99 | 57 / 42 | 83,442 / 83,857 (99.51%) | 57 / 99 (57.58%) | 628 / 635 |

Acceptance requires at least one unflagged stride. Pose-positive means one or more detections, including ambiguous frames. Event availability counts videos with at least one unflagged event. The pipeline emitted 1,153 such initial contacts and 1,148 toe-offs. True event recall, false-positive rate and angular accuracy are undefined without independent labels.

Mendeley rejections comprised 25 failed alternating sequences with visible-flight requirements, nine excessive multiple-person detections and two with zero candidate stances. Seven candidate strides failed foot-neighborhood completeness checks. Four controls failed multi-person checks and two failed view/direction requirements. See [video results](phase4e_video_results.csv) for individual failure counts. Multiple checks can fail for one transition.

## Draft only • no message sent

No verified academic address was located. Use the [publisher contributor record](https://data.mendeley.com/datasets/9cr3fjhrzy/1) to verify any future contact route.

**Subject — Request for de-identified labels and recording linkage for DOI 10.17632/9cr3fjhrzy.1**

Dear Ian Chester Tabumpama,

I am developing RunForm for my M.Tech. thesis on observable running-form measurements and their reliability. Thank you for sharing your Running Posture Analysis Dataset. I found the video files and would like to understand how the recordings relate to the multi-label study mentioned in the deposit.

Could you share a paper or supplement link and, if permitted, the annotation codebook, class assignments, label units and file-to-label mapping? Recording UUIDs or filenames with frame ranges and time origins would help. I would also appreciate information on how the labels were obtained, any automated inputs, rater agreement and handling of unclear cases.

Could you provide a stable anonymous participant code for each recording, including repeated trials, and any official split assignments? I do not need names or identifying details. Please let me know what restrictions apply to research use, derived measurements and publication of aggregate results, and how you prefer the materials to be cited.

Thank you for considering my request.

Varun
