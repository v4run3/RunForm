"""Resume the supplemental cohort without touching the historical cache."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

from .batch import read_rows
from .inference import sha256
from .posture_data import FEATURES, PROCESSED, inventory, verified
from .posture_extract import MODEL, cache_folder, extract_one, group_token
from .posture_features import validate_manifest


def cached(item, fingerprint, model_digest):
    folder = cache_folder(item["id"])
    try:
        stamp = json.loads((folder / "manifest.json").read_bytes())
        report = json.loads((folder / "report.json").read_bytes())
        return (
            stamp["video_sha256"] == item["content_details"]["sha256_hash"]
            and stamp["identity"]["video_id"] == item["id"]
            and stamp["identity"]["runner_id"] == group_token(item["filename"])
            and report["model_information"]["model_sha256"] == model_digest
            and report["ml_features"]["processing_fingerprint"] == fingerprint
            and report["video_metadata"]["decoded_frames"] == 870
            and all((folder / file).is_file() for file in
                    ("measurements.zip", "frames.parquet", "landmarks.parquet"))
        )
    except (FileNotFoundError, KeyError, ValueError):
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    args = parser.parse_args()
    files = inventory()
    validate_manifest(read_rows(PROCESSED / "manifest.csv"), files)
    fingerprint, = {row["processing_fingerprint"] for row in read_rows(FEATURES)}
    digest = sha256(MODEL)
    pending = []
    for item in files:
        if not verified(item):
            raise ValueError(f"Invalid source {item['id']}")
        if not cached(item, fingerprint, digest):
            if group_token(item["filename"]):
                raise ValueError("Repair the historical cache separately.")
            pending.append(item)
    print(len(files)-len(pending), "cached,", len(pending), "queued", flush=True)
    if args.workers == 1:
        for item in pending:
            extract_one(item)
    elif pending:
        with ProcessPoolExecutor(args.workers) as pool:
            list(pool.map(extract_one, pending))
    if not all(cached(i, fingerprint, digest) for i in files):
        raise ValueError("Incomplete or incompatible cache.")
    print(len(files), "verified exports.")


if __name__ == "__main__":
    main()
