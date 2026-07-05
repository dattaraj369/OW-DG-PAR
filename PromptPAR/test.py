import os
import json
import pandas as pd
import numpy as np
import torch

from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms as T

from clip import clip
from tools.function import get_pedestrian_metrics


device = "cuda" if torch.cuda.is_available() else "cpu"


ALL_ATTRIBUTES = [
    "Female",
    "Child", "Adult", "Elderly",
    "Fat", "Normal", "Thin",
    "Bald", "Long hair", "Black hair",
    "Hat", "Glasses", "Mask", "Helmet",
    "Scarf", "Gloves",
    "Front", "Back", "Side",
    "Short sleeves", "Long sleeves",
    "Shirt", "Jacket", "Suit",
    "Vest", "Cotton-padded coat",
    "Coat", "Graduation gown",
    "Chef uniform",
    "Trousers", "Shorts", "Jeans",
    "Long skirt", "Short skirt",
    "Dress",
    "Leather shoes", "Casual shoes",
    "Boots", "Sandals", "Other shoes",
    "Backpack", "Shoulder bag",
    "Handbag", "Plastic bag",
    "Paper bag", "Suitcase", "Others",
    "Making a phone call",
    "Smoking",
    "Hands behind back",
    "Arms crossed",
    "Walking",
    "Running",
    "Standing",
    "Riding a bicycle",
    "Riding an scooter",
    "Riding a skateboard"
]

PROMPTS = [
    f"a pedestrian with attribute {x.lower()}"
    for x in ALL_ATTRIBUTES
]


class MSP60KTestDataset(Dataset):

    def __init__(self, dataset_root):

        csv_file = os.path.join(dataset_root, "msp60k_split.csv")

        df = pd.read_csv(csv_file)

        df = df[df["split"] == "test"].reset_index(drop=True)

        self.root = dataset_root

        self.image_paths = df["image_path"].tolist()

        attr_cols = [f"attr_{i}" for i in range(57)]

        self.labels = df[attr_cols].values.astype(np.float32)

        self.transform = T.Compose([
            T.Resize((224, 224)),
            T.ToTensor(),
            T.Normalize(
                mean=[0.5, 0.5, 0.5],
                std=[0.5, 0.5, 0.5]
            )
        ])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):

        img_path = os.path.join(
            self.root,
            self.image_paths[idx]
        )

        image = Image.open(img_path).convert("RGB")

        image = self.transform(image)

        label = self.labels[idx]

        return image, label


def print_result(name, result):

    print(
        f"{name}: "
        f"mA={result.ma:.4f} "
        f"Acc={result.instance_acc:.4f} "
        f"Prec={result.instance_prec:.4f} "
        f"Recall={result.instance_recall:.4f} "
        f"F1={result.instance_f1:.4f}"
    )


def main():

    DATASET_ROOT = "/users/student/pg/pg23/vaibhav.rathore/dattaraj/msp60k"

    CKPT = "/users/student/pg/pg23/vaibhav.rathore/dattaraj/PromptPAR/logs/MSP60K/2026-06-15_20_55_19/best_model_new.pth"

    dataset = MSP60KTestDataset(DATASET_ROOT)

    loader = DataLoader(
        dataset,
        batch_size=32,
        shuffle=False,
        num_workers=4
    )

    with open(
        os.path.join(DATASET_ROOT, "class_split.json"),
        "r"
    ) as f:
        class_split = json.load(f)

    seen_idx = class_split["train_classes"]
    unseen_idx = class_split["unseen_classes"]

    checkpoint = torch.load(
        CKPT,
        map_location=device,
        weights_only=False
    )

    clip_model, _ = clip.load(
        "ViT-L/14",
        device=device,
        download_root="./clip_cache"
    )

    clip_model.load_state_dict(
        checkpoint["clip_model"],
        strict=False
    )

    clip_model.eval()

    text = clip.tokenize(PROMPTS).to(device)

    with torch.no_grad():
        text_features = clip_model.encode_text(text).float()

    gt_list = []
    pred_list = []

    with torch.no_grad():

        for imgs, labels in loader:

            imgs = imgs.to(device)

            gt_list.append(labels.numpy())

            image_tokens, all_class, _ = clip_model.visual(
                imgs.type(clip_model.dtype)
            )

            all_class = (all_class / all_class.norm(dim=-1, keepdim=True)).float()

            text_features = (
                text_features /
                text_features.norm(dim=-1, keepdim=True)
            ).float()

            logit_scale = clip_model.logit_scale.exp()

            scores = logit_scale * all_class[:, 0] @ text_features.t()

            scores = torch.sigmoid(scores)

            # print(scores.min().item())
            # print(scores.max().item())
            # print(scores.mean().item())

            # break

            pred_list.append(scores.cpu().numpy())

    gt = np.concatenate(gt_list, axis=0)

    preds = np.concatenate(pred_list, axis=0)

    print("\nPrediction statistics")
    print("min :", preds.min())
    print("max :", preds.max())
    print("mean:", preds.mean())

    for th in [0.93, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99]:
        positive_rate = (preds > th).mean()
        print(f"positive rate @ {th:.2f}: {positive_rate:.4f}")

    thresholds = [0.93, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99]

    for th in thresholds:

        overall = get_pedestrian_metrics(
            gt,
            preds,
            threshold=th
        )

        seen = get_pedestrian_metrics(
            gt[:, seen_idx],
            preds[:, seen_idx],
            threshold=th
        )

        unseen = get_pedestrian_metrics(
            gt[:, unseen_idx],
            preds[:, unseen_idx],
            threshold=th
        )

        print("\n" + "=" * 80)
        print(f"THRESHOLD = {th:.2f}")
        print("=" * 80)

        print(
            f"OVERALL | "
            f"mA={overall.ma:.4f} "
            f"Acc={overall.instance_acc:.4f} "
            f"Prec={overall.instance_prec:.4f} "
            f"Recall={overall.instance_recall:.4f} "
            f"F1={overall.instance_f1:.4f}"
        )

        print(
            f"SEEN    | "
            f"mA={seen.ma:.4f} "
            f"Acc={seen.instance_acc:.4f} "
            f"Prec={seen.instance_prec:.4f} "
            f"Recall={seen.instance_recall:.4f} "
            f"F1={seen.instance_f1:.4f}"
        )

        print(
            f"UNSEEN  | "
            f"mA={unseen.ma:.4f} "
            f"Acc={unseen.instance_acc:.4f} "
            f"Prec={unseen.instance_prec:.4f} "
            f"Recall={unseen.instance_recall:.4f} "
            f"F1={unseen.instance_f1:.4f}"
        )


if __name__ == "__main__":
    main()