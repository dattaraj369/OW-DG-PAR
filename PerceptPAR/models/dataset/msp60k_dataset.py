# models/dataset/msp60k_dataset.py

import os
import json
import pandas as pd
import torch
from torch.utils.data import Dataset
from PIL import Image


class MSP60kDataset(Dataset):
    def __init__(
        self,
        root_dir,
        split="train",              # "train" or "test"
        transform=None,
    ):
        self.root_dir = root_dir
        self.transform = transform
        self.split = split

        # ---------- Load CSV ----------
        csv_path = os.path.join(root_dir, "msp60k_split.csv")
        df = pd.read_csv(csv_path)

        # filter based on domain split (IMPORTANT)
        self.df = df[df["split"] == split].reset_index(drop=True)

        # ---------- Load class split ----------
        split_path = os.path.join(root_dir, "class_split.json")
        with open(split_path, "r") as f:
            class_split = json.load(f)

        self.train_classes = class_split["train_classes"]
        self.unseen_classes = class_split["unseen_classes"]

        self.num_attrs = len(self.train_classes) + len(self.unseen_classes)

        # ---------- Attribute columns ----------
        self.attr_cols = [col for col in df.columns if col.startswith("attr_")]

        assert len(self.attr_cols) == self.num_attrs, "Mismatch in attribute count"

        # ---------- Seen mask ----------
        self.seen_mask = torch.zeros(self.num_attrs)
        self.seen_mask[self.train_classes] = 1.0

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        # ---------- Load image ----------
        img_path = os.path.join(self.root_dir, row["image_path"])
        image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        # ---------- Load labels ----------
        labels = torch.tensor(row[self.attr_cols].values.astype("float32"))

        return {
            "image": image,
            "labels": labels,
            "seen_mask": self.seen_mask,
        }