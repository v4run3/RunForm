# Camera direction and view compatibility

[Paired video results](robustness_results.csv) · [Probe implementation](../src/runform/ml/phase3_probes.py) · [Figure 4](figures/phase3_robustness.pdf)

## Decision

Keep the six-feature model restricted to **automatically detected right-facing side views**. All 84 eligible reference-source recordings faced right. A left-facing profile can still support descriptive measurements. The comparison returns an explicit direction reason and no score. Front, rear, oblique, unknown and incompatible overridden views cannot substitute for the training geometry. Camera view and facing direction are separate checks.

## Paired experiment

Select the lexicographically first eligible development UUID in each original fold. Each original first half and horizontal flip covered the same 435 frames at 30 Hz. FFmpeg flipped actual pixels before encoding with x264 CRF 0. Each video was independently decoded, tracked and filtered. The four variants retained their source group identifiers. The forest was already fitted to these source recordings, so this is an in-sample engineering check.

For mirrored detections project x back to 1 − x and retain y. Compare original right hip, knee and ankle with the same or opposite mirror labels on matching observed frames. Distances are medians of Euclidean differences in normalized image coordinates. They are dimensionless and depend on aspect ratio. Each comparison uses its own intersection of valid points. Correspondence counts are available in the CSV.

| Fold | Same labels | Opposite labels | Original → mirrored lean (°) | Right knee coverage before → after | Original mean right knee (°) | Mirror right / left knee (°) |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 0.1301 | 0.0127 | 13.50 → 12.80 | 100% → 79% | 140.65 | 145.79 / 145.73 |
| 1 | 0.0256 | 0.0194 | 16.08 → 20.92 | 97% → 16% | 142.35 | 142.75 / 141.41 |
| 2 | 0.0592 | 0.0150 | 18.90 → 18.21 | 100% → 77% | 131.13 | 140.14 / 130.09 |
| 3 | 0.0473 | 0.0188 | 22.57 → 22.54 | 99% → 71% | 128.56 | 142.53 / 132.81 |

The opposite label was closer in all four examples for each leg. Mirrored left knee coverage exceeded 93% in every example while mirrored right knee coverage fell below 80% in all four. This suggests changes in label assignment and visible-side support. Direction-normalized lean preserved its sign but varied in magnitude. These observations cannot establish true anatomical laterality or prove interchangeability. Occlusion, tracking errors and different subsets of valid frames can all affect means.

Four original halves scored (0.4252, 0.4575, 0.4289, 0.4815) and all four mirrors were classified as left-facing and withheld. **There is no supported paired score difference for mirroring.** A simple sign change, input swap or user override would bypass the evidence gap. No visible-side model was introduced. Such a model would require a separate schema, genuine recordings in both directions, independent side annotations and new grouped validation.
