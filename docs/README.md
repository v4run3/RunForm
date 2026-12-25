# Docs

## Current implementation

- [Research report index and workflow status](../reports/README.md)
- [Research command index](../scripts/README.md)
- [Independent reviewer instructions](phase4d_reviewer.md)
- [Optional YOLO setup](optional-yolo.md)

Application entry points remain src/runform/api.py and frontend/. Runtime pose processing is in src/runform/pose/. Research acquisition and experiment modules remain in src/runform/ml/, with command wrappers in scripts/ and interactive workflows in notebooks/. The ml package also contains existing runtime model loaders, so it is not moved wholesale. Phase 4B is imported by the application and remains alongside runtime pose code.

Start with the [Phase III results and verification commands](../reports/phase3_completion.md). The [dataset audit](../reports/full_dataset_audit.md) and [blind annotation workflow](../reports/reference_validation.md) document the remaining research limits.

Written artifacts that feed directly into the thesis:

| File (planned) | Content | Phase |
|----------------|---------|-------|
| [`mediapipe-pipeline.md`](mediapipe-pipeline.md) | Active pipeline, API, feature definitions and evaluation protocol | Implementation |
| [`project-methods-and-algorithms-report.md`](project-methods-and-algorithms-report.md) | Implemented methods, equations, design tradeoffs, limitations, and thesis validation plan | 0 |
| `literature-review.md` | Annotated bibliography + model comparison | 1 |
| `project-log.md` | Fortnightly progress log + research decisions | 0 |
| synopsis drafts | Prescribed-format synopsis (Dec 2026) | — |
| thesis chapters | Ch 1–6 mapping per README workflow | 8 |

## Phase II research workflow

- [Running Posture Analysis Dataset and unsupervised protocol](running-posture-study.md)
- [Dataset eligibility](../reports/dataset_audit.md) and [measured results](../reports/ml_experiments.md)

- [Methods and Colab instructions](phase2-methodology.md)
- [Repository audit](phase2-repository-audit.md) and [dataset audit](phase2-dataset-audit.md)
- [Annotation guide](phase2-annotation-guide.md) and [experimental report](phase2-experimental-report.md)
