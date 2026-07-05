#!/usr/bin/env python3
"""Build msp60k_split.csv by compiling individual .txt annotations in images/."""

import argparse
import glob
import json
import os
import random
import pandas as pd
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def parse_args():
    parser = argparse.ArgumentParser(description="Build msp60k_split.csv from .txt annotations")
    parser.add_argument(
        "--dataset-path",
        default="/home/sadia/dattaraj/msp60k",
        help="Path to the dataset directory containing 'images/' (default: /home/sadia/dattaraj/msp60k)",
    )
    parser.add_argument(
        "--split-ratio",
        type=float,
        default=0.8,
        help="Ratio of training samples (default: 0.8)",
    )
    parser.add_argument(
        "--split-method",
        choices=["random", "part"],
        default="random",
        help="Split method: 'random' or 'part'-based (default: 'random')",
    )
    parser.add_argument(
        "--test-parts",
        nargs="*",
        default=["part15", "part16", "part17"],
        help="Part prefixes to use as test split when split-method is 'part'",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility",
    )
    return parser.parse_args()

def main():
    args = parse_args()
    random.seed(args.seed)

    images_dir = os.path.join(args.dataset_path, "images")
    if not os.path.isdir(images_dir):
        print(f"Error: Images directory '{images_dir}' not found.")
        return

    # Find all .txt annotation files
    txt_files = glob.glob(os.path.join(images_dir, "*.txt"))
    if not txt_files:
        print(f"Error: No .txt files found in '{images_dir}'.")
        return

    print(f"Found {len(txt_files)} annotation files. Compiling labels...")

    rows = []
    for txt_path in tqdm(txt_files):
        filename = os.path.basename(txt_path)
        img_name = filename.replace(".txt", ".jpg")
        img_rel_path = f"images/{img_name}"
        img_abs_path = os.path.join(images_dir, img_name)

        # Check if the corresponding image file exists
        if not os.path.isfile(img_abs_path):
            img_name_png = filename.replace(".txt", ".png")
            img_abs_path_png = os.path.join(images_dir, img_name_png)
            if os.path.isfile(img_abs_path_png):
                img_rel_path = f"images/{img_name_png}"
            else:
                continue

        try:
            with open(txt_path, "r") as f:
                content = f.read().strip()
            
            if not content:
                continue
            
            parts = content.split(";")
            labels_str = parts[-1]
            labels = [int(x) for x in labels_str.split(",")]

            if len(labels) != 57:
                continue

            row = {
                "image_path": img_rel_path,
                "file_prefix": filename.split("_")[0], # e.g. part0, part10
            }
            for k, val in enumerate(labels):
                row[f"attr_{k}"] = val
            rows.append(row)
        except Exception as e:
            print(f"Error parsing {txt_path}: {e}")
            continue

    print(f"Successfully compiled {len(rows)} image annotations.")

    # Assign split
    if args.split_method == "random":
        print(f"Splitting randomly with ratio={args.split_ratio}...")
        random.shuffle(rows)
        split_idx = int(len(rows) * args.split_ratio)
        for i, row in enumerate(rows):
            row["split"] = "train" if i < split_idx else "test"
    else:
        print(f"Splitting by parts. Test parts: {args.test_parts}...")
        for row in rows:
            prefix = row["file_prefix"]
            if prefix in args.test_parts:
                row["split"] = "test"
            else:
                row["split"] = "train"

    # Convert to DataFrame
    df = pd.DataFrame(rows)
    # Remove file_prefix column before saving
    df = df.drop(columns=["file_prefix"])

    # Ensure columns order: image_path, split, attr_0, ..., attr_56
    columns_order = ["image_path", "split"] + [f"attr_{i}" for i in range(57)]
    df = df[columns_order]

    # Save CSV
    out_csv = os.path.join(args.dataset_path, "msp60k_split.csv")
    df.to_csv(out_csv, index=False)
    print(f"Saved {len(df)} rows to '{out_csv}'.")

    # Also save class_split.json to dataset folder
    class_split_dst = os.path.join(args.dataset_path, "class_split.json")
    class_split_src = os.path.join(ROOT, "configs", "class_split.json")
    if os.path.isfile(class_split_src):
        import shutil
        shutil.copy(class_split_src, class_split_dst)
        print(f"Copied class_split.json to '{class_split_dst}'.")

    # Delete any existing val_indices.json in the dataset folder to avoid index conflicts
    val_indices_file = os.path.join(args.dataset_path, "val_indices.json")
    if os.path.isfile(val_indices_file):
        os.remove(val_indices_file)
        print(f"Removed outdated validation indices file '{val_indices_file}'.")

if __name__ == "__main__":
    main()
