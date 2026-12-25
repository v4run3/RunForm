# Phase 4A reference dataset audit

The versioned La Trobe deposit describes concurrent collection of video and marker-based optical motion capture at its sports biomechanics laboratory in May 2024. DataCite records 18 participants and a protocol with five running trials. This implies up to 90 planned participant–trial combinations. Actual completeness requires a file inventory. The description mentions participant codes 1 and 19 when describing another task, so sequential IDs 1–18 would be an unsafe assumption. DataCite identifies the licence as CC BY 4.0. [Versioned deposit](https://doi.org/10.26181/33383809.v2) · [DataCite JSON](https://api.datacite.org/dois/10.26181/33383809.v2) · [NLM catalogue](https://datasetcatalog.nlm.nih.gov/dataset?q=0003375467)

| Evidence sought | Observed during acquisition |
|---|---|
| Public metadata | DataCite returned HTTP 200 and 14,823 bytes. Local response in ignored path `data/processed/phase4/probe3`, SHA-256 `0b6b734251b8f7816ae4c727a07785427998b07f95346fcd6ea61b6974437134`. |
| Binary availability | Versioned and unversioned OPAL landing pages, alternate La Trobe Figshare page, Figshare article API, version API, file list and article archive endpoint returned HTTP 403 from this environment. Public binary access remains unverified. |
| Links and sizes | DataCite's contentUrl is null, formats empty, sizes field “0 Bytes”. This field cannot establish the underlying archive size or prove the deposit empty. The related DOI points to the same dataset. |
| Archive contents | No central directory, per-file URLs, sizes, checksums, trial names or member paths recovered. No primary data or unrelated movements downloaded. |
| Camera and clocks | Camera identifiers, views, resolutions, video and optical rates, frame presentation times, time origin, trigger offsets and dropped-frame indicators remain unknown. |
| Optical measurements | Independent optical acquisition is documented. Marker names, joint-centre derivation, units, trajectories and validity masks could not be inspected. |
| Calibration | Per-camera intrinsics, distortion or rectification model, lab-to-camera transforms, image cropping/rotation and camera-to-trial mapping remain unverified. |

Repeat acquisition via the [version API](https://api.figshare.com/v2/articles/33383809/versions/2) and [file inventory](https://api.figshare.com/v2/articles/33383809/files). Confirm the inventory is for v2 before selecting a running trial. A 403 describes the observed access path and leaves the scientific contents unresolved.

## Controlled fallback

Guillo and Niay’s SRKD catalogue lists 92,824 Unreal Engine runner images with 30 projected anatomical keypoints in COCO JSON, a single public 6.4 GB ZIP, MD5 `a9727555ca44267bcf4e3dac0a016306`, and CC BY-NC 4.0 terms. The native Dataverse metadata API returned 503 during this audit. Only the catalogue was inspected. A paired experiment could apply blur, compression and illumination changes to the same renders, measure angle error against the supplied projected keypoints, and report estimator availability at every severity. Review visibility flags and performer/motion provenance before defining splits. These measurements would characterize the rendering domain. [SRKD catalogue and usage terms](https://entrepot.recherche.data.gouv.fr/dataset.xhtml?persistentId=doi%3A10.57745%2FY2Y2QD)
