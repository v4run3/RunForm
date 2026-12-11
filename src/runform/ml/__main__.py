"""RunForm Phase II commands shared by local shells and Google Colab."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

from .batch import process_manifest, read_rows, write_json
from .datasets import acquire_public_demo, acquire_zenodo, acquire_zenodo_members, extract_members
from .figures import ablation_summary, describe_cache, model_figures, validation_figures
from .prepare import prepare_target
from .reference import (
    evaluate_export,
    manual_rear_lean,
    projected_reference,
    read_biocv_camera,
    read_c3d,
    read_trc,
)
from .train import fit_target, validate_protocol


def _json(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def parser():
    root = argparse.ArgumentParser(description=__doc__)
    sub = root.add_subparsers(dest="stage", required=True)
    acquire = sub.add_parser("acquire", help="Fetch the audited small Zenodo packages.")
    acquire.add_argument("output")
    acquire.add_argument("--file", action="append")
    acquire.add_argument("--max-bytes", type=int, default=2_000_000)
    demo = sub.add_parser("acquire-demo", help="Download the three licensed, unlabelled video pilot clips.")
    demo.add_argument("output")
    demo.add_argument("--registry", default="data/online_clip_tests/sources.csv")
    select = sub.add_parser("select", help="List or fetch exact members from the pinned Zenodo ZIP.")
    select.add_argument("root")
    select.add_argument("archive")
    select.add_argument("members", nargs="*")
    extract = sub.add_parser("unpack", help="Extract exact members from a verified local ZIP.")
    extract.add_argument("archive")
    extract.add_argument("output")
    extract.add_argument("members", nargs="+")
    batch = sub.add_parser("extract", help="Run the production MediaPipe service and cache pose and feature data.")
    batch.add_argument("manifest")
    batch.add_argument("cache")
    batch.add_argument("--model", default="data/models/pose_landmarker_lite.task")
    batch.add_argument("--enhancement", choices=("none", "auto"), default="none")
    batch.add_argument("--keep-going", action="store_true")
    reference = sub.add_parser("inspect-reference", help="Inspect markers, units, and clock without assuming alignment.")
    reference.add_argument("reference")
    review = sub.add_parser("validate", help="Evaluate an independently annotated video/interval.")
    review.add_argument("archive")
    review.add_argument("output")
    for name in ("metrics", "manual-rear-points", "events", "cycles", "projection", "alternate"):
        review.add_argument(f"--{name}")
    review.add_argument("--window", nargs=2, type=float)
    review.add_argument("--tolerance", type=float, default=.15)
    review.add_argument("--cadence", type=float)
    describe = sub.add_parser("describe", help="Export descriptive and exploratory plots from actual measurements.")
    describe.add_argument("index")
    describe.add_argument("output")
    describe.add_argument("--prepared")
    describe.add_argument("--annotations")
    prepare = sub.add_parser("prepare", help="Join approved labels to cached data and write exclusion reasons.")
    for name in ("index", "annotations", "config", "output"):
        prepare.add_argument(name)
    train = sub.add_parser("train", help="Tune models on grouped development folds, then evaluate the holdout.")
    train.add_argument("prepared")
    train.add_argument("output")
    plots = sub.add_parser("plots", help="Render figures from a completed research experiment.")
    plots.add_argument("folder")
    ablate = sub.add_parser("ablation", help="Summarize paired extraction runs from case-name to clips.csv JSON.")
    ablate.add_argument("cases")
    ablate.add_argument("output")
    return root


def _reference(path):
    return {".c3d": read_c3d, ".trc": read_trc}[Path(path).suffix.lower()](path)


def _project(archive, projection):
    import numpy as np

    from runform.pose.biomechanics import DEFINITIONS

    options = _json(projection)
    root = Path(projection).resolve().parent
    trajectory = _reference(root / options["reference_path"])
    camera = read_biocv_camera(root / options["calibration_path"])
    with ZipFile(archive) as export:
        report = json.loads(export.read("analysis.json"))
        metadata = report["video_metadata"]
        if (metadata["width"], metadata["height"]) != (camera["width"], camera["height"]):
            raise ValueError("Camera calibration dimensions do not match the decoded video.")
        import csv
        import io

        frame_reader = csv.DictReader(io.StringIO(export.read("frames.csv").decode()))
        t = [float(frame["timestamp_sec"]) for frame in frame_reader]
    signals = projected_reference(trajectory, camera, options, t, report["camera_view"]["value"],
                                  report["running_direction"]["value"])
    return [{"metric": key, "frame": int(frame), "value": float(series[frame]), "unit": DEFINITIONS[key].unit}
            for key in options["metrics"] for series in [signals[key]] for frame in np.flatnonzero(np.isfinite(series))]


def main():
    command = parser()
    args = command.parse_args()
    try:
        result = run(args)
    except (ValueError, KeyError, OSError, ImportError) as exc:
        command.exit(2, f"RunForm Phase II: {exc}\n")
    if result is not None:
        print(json.dumps(result, indent=2, default=str, allow_nan=False))


def run(args):
    stage = args.stage
    if stage == "acquire":
        return (acquire_zenodo(args.output, args.file, max_bytes=args.max_bytes) if args.file
                else acquire_zenodo(args.output, max_bytes=args.max_bytes))
    if stage == "acquire-demo":
        return acquire_public_demo(args.output, args.registry)
    if stage == "select":
        return acquire_zenodo_members(args.root, args.archive, args.members)
    if stage == "unpack":
        return extract_members(args.archive, args.output, args.members)
    if stage == "extract":
        return process_manifest(args.manifest, args.cache, model_path=args.model, enhancement=args.enhancement,
                                keep_going=args.keep_going)
    if stage == "inspect-reference":
        reference = _reference(args.reference)
        return {"markers": list(reference.markers), "samples": len(reference.times), "units": reference.units,
                "rate_hz": reference.rate_hz, "reference_start_sec": float(reference.times[0]),
                "reference_end_sec": float(reference.times[-1])}
    if stage == "validate":
        if sum(bool(item) for item in (args.projection, args.metrics, args.manual_rear_points)) > 1:
            raise ValueError("Choose one source of reference measurement values.")
        metrics = []
        if args.projection:
            metrics = _project(args.archive, args.projection)
        elif args.metrics:
            metrics = read_rows(args.metrics)
        elif args.manual_rear_points:
            metrics = manual_rear_lean(read_rows(args.manual_rear_points))
        result = evaluate_export(
            args.archive, metrics=metrics,
            events=read_rows(args.events) if args.events else (), event_window=args.window, tolerance=args.tolerance,
            reference_cycles=read_rows(args.cycles) if args.cycles else (), cadence=args.cadence,
            alternate=_json(args.alternate) if args.alternate else None)
        write_json(Path(args.output) / "reference_validation.json", result)
        validation_figures(result, args.output)
        return {key: value for key, value in result.items() if key != "reference_pairs"}
    if stage == "describe":
        return describe_cache(args.index, args.output, prepared=args.prepared, annotations=args.annotations)
    if stage == "prepare":
        config = _json(args.config)
        validate_protocol(config)
        accepted, excluded = prepare_target(args.index, args.annotations, config, args.output)
        return {"eligible": len(accepted), "excluded": len(excluded)}
    if stage == "train":
        return fit_target(args.prepared, args.output)
    if stage == "plots":
        model_figures(args.folder)
    if stage == "ablation":
        ablation_summary(_json(args.cases), args.output)


if __name__ == "__main__":
    main()
