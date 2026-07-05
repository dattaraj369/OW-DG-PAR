#!/usr/bin/env python3
"""Compute per-attribute label frequencies from MSP60K CSV splits."""

import argparse
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs.attributes import ATTRIBUTES


def load_attr_columns(df):
    attr_cols = [c for c in df.columns if c.startswith("attr_")]
    if len(attr_cols) != len(ATTRIBUTES):
        raise ValueError(
            f"Expected {len(ATTRIBUTES)} attr columns, found {len(attr_cols)}"
        )
    return attr_cols


def compute_frequencies(root_dir, splits=("train", "test")):
    csv_path = os.path.join(root_dir, "msp60k_split.csv")
    df = pd.read_csv(csv_path)
    attr_cols = load_attr_columns(df)

    rows = []
    for split in splits:
        split_df = df[df["split"] == split]
        if len(split_df) == 0:
            print(f"Warning: no rows for split={split!r}")
            continue

        for k, (col, name) in enumerate(zip(attr_cols, ATTRIBUTES)):
            labels = split_df[col].values.astype("float32")
            pos = int(labels.sum())
            n = len(labels)
            neg = n - pos
            rows.append(
                {
                    "split": split,
                    "attr_idx": k,
                    "attr_name": name,
                    "pos_count": pos,
                    "neg_count": neg,
                    "total": n,
                    "pos_rate": pos / max(n, 1),
                }
            )

    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="MSP60K attribute frequency stats")
    parser.add_argument(
        "--dataset-path",
        default="../msp60k",
    )
    parser.add_argument(
        "--output",
        default="results/attribute_frequencies.csv",
    )
    args = parser.parse_args()

    freq_df = compute_frequencies(args.dataset_path)

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    freq_df.to_csv(args.output, index=False)

    print(f"Saved {len(freq_df)} rows to {args.output}")

    split_path = os.path.join(args.dataset_path, "class_split.json")
    if os.path.isfile(split_path):
        with open(split_path) as f:
            split_data = json.load(f)
        seen = set(split_data["train_classes"])
        train_seen = freq_df[
            (freq_df["split"] == "train") & (freq_df["attr_idx"].isin(seen))
        ]
        print("\nTrain seen attributes — lowest positive rate:")
        print(
            train_seen.nsmallest(10, "pos_rate")[
                ["attr_name", "pos_rate", "pos_count"]
            ].to_string(index=False)
        )


if __name__ == "__main__":
    main()
