"""Prepare private features and split proposals without training."""
import argparse
import pandas as pd
from runform.ml.gait_ordinal import prepare

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mapping", help="Author CSV with candidate_group, recording_id, participant_id, evidence")
    parser.add_argument("--output", default="data/processed/gait_author/ordinal_preparation")
    args = parser.parse_args()
    data = prepare("data/raw/gait_author", "reports/gait_inventory.csv", "reports/gait_groups.csv",
                   args.output, pd.read_csv(args.mapping, dtype=str) if args.mapping else None)
    print(f"Prepared {len(data)} original examples. No models fitted.")
