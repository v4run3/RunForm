# Cloud acquisition and paired validation

The official versioned deposit became accessible on this attempt. It exposes one external SharePoint link as a file with size zero. An anonymous GET of that link returned HTTP 200 and 388,939 bytes, without a login redirect. This confirms a web response. Authenticated Graph enumeration and binary transfer have not been executed against the tenant. Sharing URLs and responses containing them stay in the ignored working directory. Dataset attribution is Pipelines Open Dataset, La Trobe University, DOI 10.26181/33383809.v2, CC BY 4.0. [Official deposit](https://doi.org/10.26181/33383809.v2)

## Supported access

The Graph adapter accepts a drive ID, root folder item ID and authorized token. It recursively follows folders and pagination, lists names and sizes, and obtains a fresh temporary download URL for each selected item. That URL is consumed without forwarding the bearer credential. Exceptions report HTTP codes without printing URLs or tokens. Read-only list and download APIs document delegated Files.Read as their least permission. A permitted work/school identity must actually have access to the dataset. Tenant policy may require administrator approval. [Folder API](https://learn.microsoft.com/en-us/graph/api/driveitem-list-children?view=graph-rest-1.0) · [Download API](https://learn.microsoft.com/en-us/graph/api/driveitem-get-content?view=graph-rest-1.0)

For an app registration, an institutional administrator can provide a public-client application with delegated Files.Read and permitted interactive authentication. Obtain a Graph token through the organization's approved MSAL sign-in workflow and store it as RUNFORM_GRAPH_TOKEN in Colab Secrets. The current adapter consumes that token and stops on 401/403. On expiration, obtain a new token, recreate the client and resume. No credentials or tenant consent were available in this workspace. A persistent unattended service instead needs an administrator-approved application grant. Selected permissions can restrict the application to the dataset resource with an explicit read role. Their consent and resource assignment are separate requirements. [Device authorization](https://learn.microsoft.com/en-us/entra/identity-platform/v2-oauth2-device-code) · [Selected permissions](https://learn.microsoft.com/en-us/graph/permissions-selected-overview)

The sharing-link API currently documents Files.ReadWrite as the least delegated scope. This implementation uses supplied drive/folder IDs to avoid requesting that scope for enumeration. Ask the resource administrator to supply those IDs with authorized read access. Anonymous web access alone supplies neither an OAuth token nor API permission. [Sharing API](https://learn.microsoft.com/en-us/graph/api/shares-get?view=graph-rest-1.0)

A working fallback is one browser bulk download of selected running folders plus the modelled C3D folders to Drive. Set LOCAL_ROOTS to the ZIPs or folders. The local adapter enumerates nested ZIP paths and streams selected members to temporary storage without expanding other camera videos. Raw and Modelled duplicates are flagged as ambiguous. Supply only the intended reference directory or resolve ambiguity using the inventory. No per-file manual download is needed.

## Notebook configuration

Open notebooks/Phase4A_Cloud_Paired_Validation.ipynb in Colab and select CPU. Its eleven numbered sections run in order. It embeds the new modules, checks out public v3.0 in an isolated Colab folder, and installs dependencies. For local Jupyter, start in the repository with the research dependencies and ezc3d installed.

Set OUTPUT to a durable Drive folder. Set ACCESS to local and LOCAL_ROOTS to the bulk files, or choose graph with GRAPH_DRIVE_ID, GRAPH_FOLDER_ID and RUNFORM_GRAPH_TOKEN in Secrets. Run the dry-run cells to display inventory, candidate pairs, transfer bytes and peak temporary source bytes. Set DRY_RUN=False to execute the P01/RUN_01/A1 pilot. Default processing uses 20 equally spaced decoded frames. Every presentation timestamp is retained.

The local pilot requires 157,443,066 source bytes in temporary storage, plus decoding and compact outputs. The selected ZIP's A2 member remains compressed. A trial is complete only after compact CSV/JSON outputs have hashes and a completion marker. A repeated identical run verifies hashes and skips it. Configuration and inventory revisions enter the cache signature. Retrying a failed pair recomputes it. Failures record their type and the batch continues. Temporary downloads from successful verified pairs are removed. Failed temporary copies remain available in runtime storage for investigation. Durable Drive files and original input files are never cleanup targets. Use one runner per output directory.

Graph metadata retries 429 and transient server statuses with bounded backoff and Retry-After support. A failed file transfer is recorded and retried by rerunning the batch. Full batch requires RUN_FULL=True explicitly. Both small and full batch require an aligned successful pilot plus documented per-pair configuration. All modes default to camera A1. Participant and trial limits apply to small batch. This implementation is locally tested, with cloud execution and tenant API integration pending.

## Calibration interface

CONFIGS maps P01_RUN_01_A1 or another candidate key to the fields below. Use independently documented values, with verified=True only after a review of the mapping and projection.

- participant_id, trial_id, camera_id, width and height must identify the decoded image.
- intrinsic is a 3×3 pixel camera matrix. world_to_camera is a 4×4 rigid transform with a right-handed orthonormal rotation. distortion holds 4, 5, 8, 12 or 14 OpenCV coefficients. Use the calibration for the exact resized, cropped, rotated or rectified image.
- reference_units must match the C3D. reference_units_to_calibration_units specifies the conversion.
- reference_seconds_per_video_second and reference_time_at_video_zero_sec define optical_time = scale × video_time + offset in the reader's zero-based C3D clock. maximum_reference_alignment_sec bounds nearest-sample matching. Never infer the offset from the first C3D frame.
- joint_centers maps each RunForm anatomical landmark to documented optical labels, for example right_knee to RKJC only after confirming its definition.
- view and facing require verified side geometry and left/right direction.
- calibration_source, alignment_reference, marker_mapping_reference and coordinate_system record the evidence.

Video clock fallback prevents an aligned comparison. Missing optical joints remain missing. No ground-truth values are derived from MediaPipe.
