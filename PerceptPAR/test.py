#!/usr/bin/env python3
"""
Evaluate PerceptPAR (shared_mlp) on the MSP60K test split.

Two evaluation modes are supported:

  1. Fixed threshold (τ=0.3 by default) — quick sanity check.
  2. Calibrated per-attribute thresholds loaded from a JSON file produced
     by train.py after fitting ThresholdCalibrator on the validation set.

Usage examples
--------------
# Default evaluation with calibrated thresholds:
python test.py --checkpoint checkpoints/shared_mlp_seed42.pth

# Specify thresholds file explicitly:
python test.py --checkpoint checkpoints/shared_mlp_seed42.pth \
               --thresholds  checkpoints/shared_mlp_seed42_thresholds.json

# Quick run with fixed threshold only (no calibration file required):
python test.py --checkpoint checkpoints/shared_mlp_seed42.pth --no-calibration
"""

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.backbone.clip_model import CLIPBackbone
from models.dataset.dataloader import get_dataloader
from models.interaction.cross_attention import CrossAttention
from models.simple_model import SimplePARModel
from utils.metrics import compute_metrics, macro_metrics_from_per_attr, compute_per_attribute_metrics
from utils.paths import resolve_dataset_path
from utils.threshold_calibrator import ThresholdCalibrator


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate PerceptPAR")
    parser.add_argument(
        "--checkpoint",
        default="checkpoints/shared_mlp_seed42.pth",
        help="Path to model checkpoint (.pth)",
    )
    parser.add_argument(
        "--thresholds",
        default=None,
        help="Path to calibrated thresholds JSON.  Defaults to "
             "<checkpoint_stem>_thresholds.json next to the checkpoint.",
    )
    parser.add_argument(
        "--dataset-path",
        default=None,
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--threshold", type=float, default=0.3,
                        help="Fixed threshold for the non-calibrated evaluation pass")
    parser.add_argument("--class-split", default="class_split.json",
                        help="Name of the class split JSON file")
    parser.add_argument("--no-sparse-attention", action="store_true",
                        help="Disable sparse attention and use standard dense cross-attention")
    parser.add_argument("--hybrid-lambda", type=float, default=0.5,
                        help="GCN hybrid_lambda (0.0=dynamic, 1.0=static)")
    parser.add_argument(
        "--no-calibration",
        action="store_true",
        help="Skip per-attribute calibrated evaluation",
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _print_metrics(name: str, m: dict) -> None:
    print(f"\n{name}")
    print(f"  mA        : {m['mA']:.4f}")
    print(f"  Precision : {m['precision']:.4f}")
    print(f"  Recall    : {m['recall']:.4f}")
    print(f"  F1        : {m['f1']:.4f}")
    print(f"  mAP       : {m['mAP']:.4f}")
    print(f"  AUROC     : {m['AUROC']:.4f}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    device = args.device

    dataset_path = "../msp60k"

    # ------------------------------------------------------------------
    # Class split
    # ------------------------------------------------------------------
    split_path = os.path.join(dataset_path, args.class_split)
    with open(split_path) as f:
        split_data = json.load(f)
    seen_classes   = split_data["train_classes"]
    unseen_classes = split_data["unseen_classes"]

    # ------------------------------------------------------------------
    # Data
    # ------------------------------------------------------------------
    test_loader = get_dataloader(
        root_dir=dataset_path,
        split="test",
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    # ------------------------------------------------------------------
    # Model
    # ------------------------------------------------------------------
    backbone    = CLIPBackbone(device=device).to(device)
    interaction = CrossAttention(dim=512, temperature=0.07, topk=20, use_sparse=not args.no_sparse_attention)
    model = SimplePARModel(
        interaction_module=interaction,
        attr_embeddings=backbone.attr_embeddings,
        hybrid_lambda=args.hybrid_lambda,
    ).to(device)

    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint)
    model.eval()
    print(f"Loaded checkpoint: {args.checkpoint}")

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------
    all_probs, all_labels, all_uncertainty = [], [], []

    with torch.no_grad():
        for i, batch in enumerate(test_loader):
            images = batch["image"].to(device)
            labels = batch["labels"].to(device)

            patches, _ = backbone.get_patch_features(images)
            patches = patches.float()

            alpha, uncertainty = model(patches)
            probs = alpha[..., 1] / alpha.sum(dim=-1)

            all_probs.append(probs.cpu())
            all_labels.append(labels.cpu())
            all_uncertainty.append(uncertainty.cpu())

            if i % 100 == 0:
                print(f"  batch {i}/{len(test_loader)}")

    all_probs       = torch.cat(all_probs, dim=0)
    all_labels      = torch.cat(all_labels, dim=0)
    all_uncertainty = torch.cat(all_uncertainty, dim=0)

    print(f"\nProbability statistics — min={all_probs.min():.4f}  "
          f"mean={all_probs.mean():.4f}  max={all_probs.max():.4f}")

    # ------------------------------------------------------------------
    # Fixed-threshold evaluation
    # ------------------------------------------------------------------
    print("\n==============================")
    print(f"FIXED THRESHOLD τ={args.threshold}")
    print("==============================")

    _print_metrics("Overall", compute_metrics(all_probs, all_labels,
                                               threshold=args.threshold, score_type="prob"))
    _print_metrics("Seen",    compute_metrics(all_probs[:, seen_classes],
                                               all_labels[:, seen_classes],
                                               threshold=args.threshold, score_type="prob"))
    _print_metrics("Unseen",  compute_metrics(all_probs[:, unseen_classes],
                                               all_labels[:, unseen_classes],
                                               threshold=args.threshold, score_type="prob"))

    # ------------------------------------------------------------------
    # Calibrated-threshold evaluation
    # ------------------------------------------------------------------
    if not args.no_calibration:
        # Resolve thresholds path: explicit arg > auto-derived from checkpoint stem
        thresh_path = args.thresholds
        if thresh_path is None:
            stem = os.path.splitext(args.checkpoint)[0]
            thresh_path = stem + "_thresholds.json"

        if not os.path.isfile(thresh_path):
            print(f"\n[WARNING] Calibrated thresholds not found at {thresh_path}.")
            print("  Run train.py to generate them, or pass --no-calibration.")
        else:
            calibrator = ThresholdCalibrator.load(thresh_path)
            print(f"\nLoaded thresholds from {thresh_path}")
            print(calibrator.summary())

            probs_np  = all_probs.numpy()
            labels_np = all_labels.numpy().astype(int)

            # Apply per-attribute thresholds
            preds_np = calibrator.predict(probs_np)
            preds    = torch.from_numpy(preds_np).float()
            labels_t = all_labels.float()

            print("\n==============================")
            print("CALIBRATED PER-ATTRIBUTE THRESHOLDS")
            print("==============================")
            print("(Classification metrics use calibrated thresholds, ranking metrics use raw probs)")

            # Compute classification metrics from calibrated binary predictions
            def compute_classification_metrics(preds, labels):
                preds_np = preds.numpy() if isinstance(preds, torch.Tensor) else preds
                labels_np = labels.numpy() if isinstance(labels, torch.Tensor) else labels
                
                tp = ((preds_np == 1) & (labels_np == 1)).sum()
                tn = ((preds_np == 0) & (labels_np == 0)).sum()
                fp = ((preds_np == 1) & (labels_np == 0)).sum()
                fn = ((preds_np == 0) & (labels_np == 1)).sum()
                
                precision = tp / (tp + fp + 1e-8)
                recall = tp / (tp + fn + 1e-8)
                f1 = 2 * precision * recall / (precision + recall + 1e-8)
                
                pos_acc = tp / (tp + fn + 1e-8)
                neg_acc = tn / (tn + fp + 1e-8)
                ma = (pos_acc + neg_acc) / 2
                
                return {"Precision": precision, "Recall": recall, "F1": f1, "mA": ma}
            
            # Compute ranking metrics from raw probabilities
            def compute_ranking_metrics(probs, labels):
                metrics = compute_metrics(probs, labels, threshold=0.5, score_type="prob")
                return {"mAP": metrics["mAP"], "AUROC": metrics["AUROC"]}
            
            # Overall
            print("\nOverall")
            class_metrics = compute_classification_metrics(preds, labels_t)
            rank_metrics = compute_ranking_metrics(all_probs, all_labels)
            print(f"  mA        : {class_metrics['mA']:.4f}")
            print(f"  Precision : {class_metrics['Precision']:.4f}")
            print(f"  Recall    : {class_metrics['Recall']:.4f}")
            print(f"  F1        : {class_metrics['F1']:.4f}")
            print(f"  mAP       : {rank_metrics['mAP']:.4f}")
            print(f"  AUROC     : {rank_metrics['AUROC']:.4f}")
            
            # Seen
            print("\nSeen")
            class_metrics = compute_classification_metrics(preds[:, seen_classes], labels_t[:, seen_classes])
            rank_metrics = compute_ranking_metrics(all_probs[:, seen_classes], all_labels[:, seen_classes])
            print(f"  mA        : {class_metrics['mA']:.4f}")
            print(f"  Precision : {class_metrics['Precision']:.4f}")
            print(f"  Recall    : {class_metrics['Recall']:.4f}")
            print(f"  F1        : {class_metrics['F1']:.4f}")
            print(f"  mAP       : {rank_metrics['mAP']:.4f}")
            print(f"  AUROC     : {rank_metrics['AUROC']:.4f}")
            
            # Unseen
            print("\nUnseen")
            class_metrics = compute_classification_metrics(preds[:, unseen_classes], labels_t[:, unseen_classes])
            rank_metrics = compute_ranking_metrics(all_probs[:, unseen_classes], all_labels[:, unseen_classes])
            print(f"  mA        : {class_metrics['mA']:.4f}")
            print(f"  Precision : {class_metrics['Precision']:.4f}")
            print(f"  Recall    : {class_metrics['Recall']:.4f}")
            print(f"  F1        : {class_metrics['F1']:.4f}")
            print(f"  mAP       : {rank_metrics['mAP']:.4f}")
            print(f"  AUROC     : {rank_metrics['AUROC']:.4f}")

            # Per-attribute detail using raw probs for mAP/AUROC,
            # but calibrated binary preds for F1/mA
            per_attr = compute_per_attribute_metrics(
                all_probs,
                all_labels,
                0.5,   # threshold already baked into preds
                score_type="prob",
            )
            seen_mask   = torch.zeros(all_probs.shape[1], dtype=torch.bool)
            unseen_mask = torch.zeros(all_probs.shape[1], dtype=torch.bool)
            for idx in seen_classes:
                seen_mask[idx] = True
            for idx in unseen_classes:
                unseen_mask[idx] = True

            m_seen   = macro_metrics_from_per_attr(per_attr, seen_mask)
            m_unseen = macro_metrics_from_per_attr(per_attr, unseen_mask)
            print(f"\n  Seen   mAP={m_seen['mAP']:.4f}  AUROC={m_seen['AUROC']:.4f}")
            print(f"  Unseen mAP={m_unseen['mAP']:.4f}  AUROC={m_unseen['AUROC']:.4f}")

    # ------------------------------------------------------------------
    # Uncertainty summary
    # ------------------------------------------------------------------
    seen_unc   = all_uncertainty[:, seen_classes].mean()
    unseen_unc = all_uncertainty[:, unseen_classes].mean()
    print(f"\nMean uncertainty — seen: {seen_unc:.4f}  unseen: {unseen_unc:.4f}")


if __name__ == "__main__":
    main()
