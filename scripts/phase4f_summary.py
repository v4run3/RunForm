"""Rebuild pilot tables including three-way common-frame comparisons."""
import json
import shutil
from pathlib import Path

import pandas as pd


def summarize(folder, destination):
    runs = pd.read_csv(folder / "runs.csv")
    rows = []
    for video in runs.video.unique():
        def frames(condition):
            record = json.loads((folder / f"{video}-{condition}.json").read_bytes())
            result = record["result"]
            data = pd.DataFrame(result["values"], dtype=float).set_index("timestamp_sec")
            if result["direction"] != "right" and result["direction"] != "left":
                data["forward_lean"] = float("nan")
            return data, result["direction"]

        clean, facing = frames("clean")
        for condition, enhancement in [("dark", "dark_boost"), ("blur", "blur_sharpen")]:
            a, direction_a = frames(condition)
            b, direction_b = frames(enhancement)
            if not (a.index.equals(clean.index) and b.index.equals(clean.index)):
                raise ValueError("Mismatched clocks")
            for metric in clean:
                valid = clean[metric].notna() & a[metric].notna() & b[metric].notna()
                if metric == "forward_lean" and not facing == direction_a == direction_b:
                    valid[:] = False
                rows.append(dict(video=video, condition=condition, metric=metric, n=int(valid.sum()),
                                 before=(clean[metric][valid]-a[metric][valid]).abs().mean(),
                                 after=(clean[metric][valid]-b[metric][valid]).abs().mean()))
    destination.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(rows).to_csv(destination/"phase4f_common_frames.csv", index=False)
    for name in ("runs", "consistency", "failures"):
        shutil.copyfile(folder/f"{name}.csv", destination/f"phase4f_{name}.csv")


if __name__ == "__main__":
    summarize(Path("data/processed/phase4f/pilot"), Path("reports"))
