# External video feasibility

**Nine completed analyses, zero supported movement comparisons.** Six public videos and three transformations were submitted to the actual FastAPI upload pipeline with the preserved forest enabled. These are six source files with potential dependencies, including related treadmill views. No external accuracy or independent participant generalization can be inferred.

## Sources and procedure

The [source register](../data/online_clip_tests/sources.csv) gives attribution, licensing, retrieval URLs and SHA-256 for each original. The [test script](../scripts/phase3_external.py) checks bytes before analysis. Sources include Nesnad’s [Arakawa jogging video](https://commons.wikimedia.org/wiki/File:Jogging_-_near_arakawa_river_-_tokyo_japan_-_2022_may_3.webm) under CC BY 4.0, Evworo’s [Runners](https://commons.wikimedia.org/wiki/File:Runners.webm) under CC BY-SA 3.0, [Arellano and colleagues’ treadmill supplements](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0115637) and [Macleod and colleagues’ walking supplement](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0109959), both under CC BY 4.0. The 3 m/s side video supplied a 450 × 480 left-panel crop, its horizontal flip and a crop with the lower 140 rows blacked out. All three are derived tests. Source files and overlays stay local.

A FastAPI TestClient submitted real bytes to `/api/pose-analysis`. Each request decoded the video and generated the analysis and overlay. Every POST returned HTTP 200. Overlay retrieval succeeded and the movement assessment matched both the saved JSON and ZIP. Wall time includes the POST through response, excluding variant preparation and subsequent downloads. Peak RSS sampled the Python process every 0.2 s, including its existing allocations and excluding child processes. Concurrent work, decoder and machine load affect both measures.

## Measured results

| Source or transformation | Duration (s) | Usable torso / landmarks | Multi-person frames | Result | POST (s) | Peak MiB |
|---|---:|---:|---:|---|---:|---:|
| Arakawa outdoor jog | 11.51 | 0 / 0% | 46 | Track rejected | 43.05 | 407.6 |
| Outdoor runners | 22.52 | 0 / 0% | 423 | Track rejected | 67.11 | 456.8 |
| Treadmill 3 m/s side | 9.98 | 0 / 0% | 135 | Track rejected | 18.85 | 442.6 |
| Derived panel crop | 9.98 | 0 / 0% | 107 | Track rejected | 16.37 | 413.5 |
| Derived mirrored crop | 9.98 | 0 / 0% | 105 | Track rejected | 16.04 | 418.3 |
| Derived occluded crop | 9.98 | 0 / 0% | 136 | Track rejected | 16.49 | 389.4 |
| Treadmill 3 m/s rear | 10.04 | 91.0 / 71.3% | 2 | Auto oblique | 19.65 | 411.6 |
| Treadmill 9 m/s side | 9.84 | 0 / 0% | 292 | Track rejected | 18.59 | 420.3 |
| Walking on treadmill | 42.52 | 76.3 / 69.2% | 0 | Auto oblique | 47.03 | 413.8 |

The [machine-readable results](external_video_results.csv) give exact coverage, frame counts and first rejection reasons. All nine returned zero of six side-view model inputs, unknown facing direction and a missing score. Seven failed to establish a single-runner track. Their zero usable coverage reflects suppression after rejection. Multiple detections could reflect genuine people, composites, or detector error. The two oblique decisions allowed measurements only. The known rear video illustrates imperfect view interpretation. Rejection of walking does not establish activity recognition.

Most clips also fell outside 14–30 s. The clip named “left crop” refers to its panel location. Facing could not be verified by the pipeline. [Primary-source paired probes](camera_direction_validation.md) supplied explicit right and mirrored left observations, and a real primary-source upload exercised the positive path. The critical remaining external test is an independently sourced compatible right-facing single-runner profile at regular 30 Hz with continuous visibility. No threshold was relaxed to obtain a score.
