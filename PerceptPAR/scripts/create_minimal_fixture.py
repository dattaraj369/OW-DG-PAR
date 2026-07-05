#!/usr/bin/env python3
"""Create a tiny MSP60K-like fixture for local pipeline testing."""

import json
import os
import sys

import numpy as np
import pandas as pd
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from configs.attributes import ATTRIBUTES


def main():
    out_dir = os.path.join(ROOT, "data", "msp60k")
    img_dir = os.path.join(out_dir, "images")
    os.makedirs(img_dir, exist_ok=True)

    rng = np.random.default_rng(42)
    rows = []

    for split, n in [("train", 20), ("test", 10)]:
        for i in range(n):
            rel_path = f"images/{split}_{i:04d}.jpg"
            abs_path = os.path.join(out_dir, rel_path)
            if not os.path.isfile(abs_path):
                arr = rng.integers(0, 255, (224, 224, 3), dtype=np.uint8)
                Image.fromarray(arr).save(abs_path, quality=90)

            labels = (rng.random(len(ATTRIBUTES)) > 0.85).astype(int)
            row = {"image_path": rel_path, "split": split}
            for k, name in enumerate(ATTRIBUTES):
                row[f"attr_{k}"] = labels[k]
            rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "msp60k_split.csv"), index=False)

    split_src = os.path.join(ROOT, "configs", "class_split.json")
    split_dst = os.path.join(out_dir, "class_split.json")
    with open(split_src) as f:
        split_data = json.load(f)
    with open(split_dst, "w") as f:
        json.dump(split_data, f, indent=2)

    print(f"Created fixture at {out_dir}")
    print(f"  train={len(df[df.split=='train'])} test={len(df[df.split=='test'])}")


if __name__ == "__main__":
    main()
