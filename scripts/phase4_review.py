"""Check the blind assignment and summarize real-video agreement in Phase 4 outputs."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from runform.ml import phase3_reference as ref


def main(review=None):
    tasks = ref.selection()
    if len(tasks) != 4 or sum(len(t["frames"]) for t in tasks) != 24:
        raise ValueError("Unexpected assignment")
    template = pd.read_csv("reports/reference_frames.csv").set_index(["recording_id", "frame"])
    support = dict.fromkeys(ref.METRICS, 0)
    for task in tasks:
        rid = task["recording_id"]
        signals = pd.read_parquet(ref.cache_folder(rid) / "frames.parquet").set_index("frame")
        for frame in task["frames"]:
            image = cv2.imread(str(ref.LOCAL / rid / f"{frame}.jpg"))
            if image is None or image.shape[:2] != (task["height"], task["width"]):
                raise ValueError(f"Missing or invalid target {rid}/{frame}")
            if not np.isclose(template.loc[(rid, frame), "timestamp_sec"], signals.loc[frame, "timestamp_sec"]):
                raise ValueError("Frame time mismatch")
            for metric in support:
                support[metric] += int(pd.notna(signals.loc[frame, metric]))
    folder = Path("data/processed/phase4/review")
    folder.mkdir(parents=True, exist_ok=True)
    output = folder / "agreement.json"
    if not review and output.exists():
        raise ValueError("Existing evaluation present. Supply the completed review to refresh it.")
    coverage = {}
    if review:
        ref.evaluate(review, output=output, agreement_dir=folder)
        coverage = json.loads(output.read_bytes())["coverage"]
    rows = []
    for metric, count in support.items():
        c = coverage.get(metric, {})
        rows.append(dict(source="real_blind_review", metric=metric, scheduled=24, estimated=count,
                         reference=c.get("reference", 0), matched=c.get("matched", 0),
                         mae_deg=c.get("mae"), rmse_deg=c.get("rmse"), bias_deg=c.get("mean_bias"),
                         status="review_evaluated" if review else "awaiting_review"))
    pd.DataFrame(rows).to_csv("reports/phase4_reference_validation.csv", index=False)
    print("Verified 24 decoded target images, four recordings and matching timestamps.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review", type=Path)
    main(parser.parse_args().review)
