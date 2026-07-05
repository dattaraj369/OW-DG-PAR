#!/usr/bin/env python3
"""Train PerceptPAR (shared_mlp) with pos_weight loss and threshold calibration."""

import argparse
import json
import os
import random
import sys

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from configs.attributes import ATTRIBUTES
from models.backbone.clip_model import CLIPBackbone
from models.dataset.dataloader import get_dataloader
from models.interaction.cross_attention import CrossAttention
from models.simple_model import SimplePARModel
from utils.losses import EvidentialLoss
from utils.metrics import compute_metrics
from utils.paths import resolve_dataset_path
from utils.threshold_calibrator import ThresholdCalibrator
from utils.tsne_visualization import plot_tsne


# ---------------------------------------------------------------------------
# Config helpers
# ---------------------------------------------------------------------------

def load_config(experiment_name: str = "shared_mlp") -> dict:
    config_path = os.path.join(os.path.dirname(__file__), "configs", "experiments.yaml")
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    exp = dict(cfg["defaults"])
    if experiment_name in cfg.get("experiments", {}):
        exp.update(cfg["experiments"][experiment_name])
    return exp


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Validation split helpers
# ---------------------------------------------------------------------------

def build_val_indices(dataset_len: int, val_ratio: float, seed: int, save_path: str):
    if os.path.isfile(save_path):
        with open(save_path) as f:
            data = json.load(f)
        return data["train_indices"], data["val_indices"]

    rng = np.random.default_rng(seed)
    indices = rng.permutation(dataset_len)
    n_val = max(1, int(dataset_len * val_ratio))
    val_indices = sorted(indices[:n_val].tolist())
    train_indices = sorted(indices[n_val:].tolist())

    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    with open(save_path, "w") as f:
        json.dump({"train_indices": train_indices, "val_indices": val_indices}, f, indent=2)
    return train_indices, val_indices


def subset_loader(base_loader, indices, batch_size: int, shuffle: bool):
    from torch.utils.data import DataLoader, Subset
    subset = Subset(base_loader.dataset, indices)
    return DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=base_loader.num_workers,
        pin_memory=True,
    )


# ---------------------------------------------------------------------------
# pos_weight computation
# ---------------------------------------------------------------------------

def compute_pos_weight(loader, num_attributes: int, max_weight: float = 10.0) -> torch.Tensor:
    """
    Compute per-attribute positive-class weights from a dataloader.

    weight_k = (1 - pos_rate_k) / pos_rate_k, clamped to [1, max_weight].
    """
    pos_counts = torch.zeros(num_attributes)
    total = 0
    for batch in loader:
        labels = batch["labels"].float()      # [B, K]
        pos_counts += labels.sum(dim=0)
        total += labels.shape[0]

    pos_rate = pos_counts / (total + 1e-8)
    # Avoid division by zero for attributes with zero positives
    pos_rate = pos_rate.clamp(min=1e-4)
    weight = (1.0 - pos_rate) / pos_rate
    weight = weight.clamp(min=1.0, max=max_weight)
    return weight


# ---------------------------------------------------------------------------
# Evaluation (validation loop)
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate(backbone, model, loader, device, threshold: float, seen_classes=None, unseen_classes=None):
    model.eval()
    all_probs, all_labels, all_uncertainty = [], [], []

    for batch in loader:
        images = batch["image"].to(device)
        labels = batch["labels"].to(device)

        patches, _ = backbone.get_patch_features(images)
        patches = patches.float()

        alpha, uncertainty = model(patches)
        probs = alpha[..., 1] / alpha.sum(dim=-1)

        all_probs.append(probs.cpu())
        all_labels.append(labels.cpu())
        all_uncertainty.append(uncertainty.cpu())

    all_probs = torch.cat(all_probs, dim=0)
    all_labels = torch.cat(all_labels, dim=0)
    all_uncertainty = torch.cat(all_uncertainty, dim=0)

    metrics = compute_metrics(all_probs, all_labels, threshold, score_type="prob")
    
    # Add diagnostic statistics
    metrics['prob_min'] = all_probs.min().item()
    metrics['prob_mean'] = all_probs.mean().item()
    metrics['prob_max'] = all_probs.max().item()
    metrics['uncertainty_mean'] = all_uncertainty.mean().item()
    
    if seen_classes is not None and unseen_classes is not None:
        metrics['prob_mean_seen'] = all_probs[:, seen_classes].mean().item()
        metrics['prob_mean_unseen'] = all_probs[:, unseen_classes].mean().item()
        metrics['uncertainty_mean_seen'] = all_uncertainty[:, seen_classes].mean().item()
        metrics['uncertainty_mean_unseen'] = all_uncertainty[:, unseen_classes].mean().item()
    
    model.train()
    return metrics, all_probs, all_labels


# ---------------------------------------------------------------------------
# Calibration (run after training on val set)
# ---------------------------------------------------------------------------

def calibrate_and_save(
    backbone,
    model,
    val_loader,
    device: str,
    threshold: float,
    checkpoint_path: str,
    seen_classes: list[int],
    unseen_classes: list[int],
) -> str:
    """Run inference on val_loader, fit ThresholdCalibrator, save JSON."""
    print("\nRunning post-training threshold calibration on validation set...")
    _, val_probs, val_labels = evaluate(backbone, model, val_loader, device, threshold)

    calibrator = ThresholdCalibrator(
        num_attributes=val_probs.shape[1],
        attr_names=ATTRIBUTES,
    )
    # Fit only on seen classes using validation set
    calibrator.fit(val_probs.numpy(), val_labels.numpy())
    
    # Transfer thresholds to unseen classes
    attr_emb = backbone.attr_embeddings.cpu().numpy()
    calibrator.transfer_unseen_thresholds(seen_classes, unseen_classes, attr_emb)
    
    print(calibrator.summary())

    thresh_path = checkpoint_path.replace(".pth", "_thresholds.json")
    calibrator.save(thresh_path)
    print(f"Saved calibrated thresholds to {thresh_path}")
    return thresh_path


# ---------------------------------------------------------------------------
# Misc
# ---------------------------------------------------------------------------

def count_parameters(model) -> None:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {trainable:,} / {total:,}")


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="Train PerceptPAR (shared_mlp)")
    parser.add_argument("--experiment", default="shared_mlp")
    parser.add_argument("--dataset-path", default="../msp60k")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.0003)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint-dir", default=None)
    parser.add_argument("--checkpoint-name", default=None)
    parser.add_argument("--val-ratio", type=float, default=None)
    parser.add_argument("--no-tsne", action="store_true")
    parser.add_argument("--no-pos-weight", action="store_true",
                        help="Disable per-attribute positive-class weighting")
    parser.add_argument("--no-asymmetric-loss", action="store_true",
                        help="Disable asymmetric evidential loss (use standard MSE+var)")
    parser.add_argument("--no-sparse-attention", action="store_true",
                        help="Disable sparse attention and use standard dense cross-attention")
    parser.add_argument("--class-split", default="class_split.json",
                        help="Name of the class split JSON file")
    parser.add_argument("--hybrid-lambda", type=float, default=0.5,
                        help="GCN hybrid_lambda (0.0=dynamic, 1.0=static)")
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    cfg = load_config(args.experiment)

    dataset_path = resolve_dataset_path(args.dataset_path or cfg["dataset_path"])
    batch_size   = args.batch_size or cfg["batch_size"]
    num_workers  = cfg["num_workers"]
    epochs       = args.epochs or cfg["epochs"]
    lr           = args.lr or cfg["lr"]
    weight_decay = cfg["weight_decay"]
    seed         = args.seed if args.seed is not None else cfg["seed"]
    threshold    = cfg["threshold"]
    val_ratio    = args.val_ratio if args.val_ratio is not None else cfg["val_ratio"]
    max_pos_weight = float(cfg.get("max_pos_weight", 10.0))

    checkpoint_dir  = args.checkpoint_dir or cfg["checkpoint_dir"]
    checkpoint_name = args.checkpoint_name or cfg.get("checkpoint_name", "shared_mlp_seed42.pth")
    checkpoint_path = os.path.join(checkpoint_dir, checkpoint_name)

    set_seed(seed)
    device = args.device
    
    # Verify GPU availability and usage
    print(f"\n{'='*60}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"Device: {device}")
    if torch.cuda.is_available() and device.startswith('cuda'):
        print(f"CUDA device count: {torch.cuda.device_count()}")
        print(f"Current CUDA device: {torch.cuda.current_device()}")
        print(f"CUDA device name: {torch.cuda.get_device_name(device)}")
    print(f"{'='*60}\n")

    # ------------------------------------------------------------------
    # Class split
    # ------------------------------------------------------------------
    split_path = os.path.join(dataset_path, args.class_split)
    with open(split_path) as f:
        split_data = json.load(f)
    seen_classes   = split_data["train_classes"]
    unseen_classes = split_data["unseen_classes"]

    # ------------------------------------------------------------------
    # Data loaders
    # ------------------------------------------------------------------
    full_train_loader = get_dataloader(
        root_dir=dataset_path,
        split="train",
        batch_size=batch_size,
        num_workers=num_workers,
    )

    val_indices_path = os.path.join(dataset_path, "val_indices.json")
    train_indices, val_indices = build_val_indices(
        len(full_train_loader.dataset), val_ratio, seed, val_indices_path
    )

    train_loader = subset_loader(full_train_loader, train_indices, batch_size, shuffle=True)
    val_loader   = subset_loader(full_train_loader, val_indices,   batch_size, shuffle=False)

    print(f"\nExperiment     : {args.experiment}")
    print(f"Train samples  : {len(train_indices)}")
    print(f"Val samples    : {len(val_indices)}")
    print(f"Checkpoint     : {checkpoint_path}")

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

    count_parameters(model)
    
    # Verify model is on correct device
    print(f"Model device: {next(model.parameters()).device}")
    print(f"Backbone device: {next(backbone.parameters()).device}")

    # ------------------------------------------------------------------
    # Loss configuration
    # ------------------------------------------------------------------
    use_asymmetric_loss = not args.no_asymmetric_loss
    
    pos_weight = None
    if not use_asymmetric_loss and not args.no_pos_weight:
        print("Computing per-attribute positive-class weights...")
        pos_weight = compute_pos_weight(train_loader, num_attributes=len(ATTRIBUTES),
                                        max_weight=max_pos_weight).to(device)
        print(f"  pos_weight mean={pos_weight.mean():.2f}, max={pos_weight.max():.2f}")
    
    if use_asymmetric_loss:
        print("Using asymmetric evidential loss (gamma_pos=1.0, gamma_neg=4.0)")
    
    criterion = EvidentialLoss(pos_weight=pos_weight, use_asymmetric_loss=use_asymmetric_loss)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    os.makedirs(checkpoint_dir, exist_ok=True)
    best_val_map = -1.0
    model.train()

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------
    for epoch in range(epochs):
        print(f"\n===== Epoch {epoch + 1}/{epochs} =====")
        epoch_features = []

        for i, batch in enumerate(train_loader):
            images    = batch["image"].to(device)
            labels    = batch["labels"].to(device)
            seen_mask = batch["seen_mask"].to(device)

            with torch.no_grad():
                patches, _ = backbone.get_patch_features(images)
            patches = patches.float()

            alpha, _, H = model(patches, return_features=True)
            epoch_features.append(H.detach().mean(dim=0).cpu())
            
            seen_mask = seen_mask.squeeze(0).squeeze(0) # from [1, 1, 57] to [57] if needed, else ensure it's [K]
            if len(seen_mask.shape) > 1:
                seen_mask = seen_mask[0] # taking first element to make it [K]
            
            # Priority 1: Semantic Alignment Logits
            visual_feat = F.normalize(H, dim=-1)                         # [B, K, D]
            text_feat = F.normalize(backbone.attr_embeddings, dim=-1)    # [K, D]
            align_logits = (visual_feat * text_feat.unsqueeze(0)).sum(dim=-1) # [B, K]
            align_logits = align_logits / 0.07 # Temperature scaling
            
            # Priority 3: CLIP Pseudo-labels (patch-max for local attributes)
            with torch.no_grad():
                # Use max-pooled patch similarity for better local attribute detection
                patch_feat = F.normalize(patches, dim=-1)                    # [B, P, D]
                # clip_sim = patch_feat @ text_feat.T                          # [B, P, K]
                clip_sim = patch_feat @ text_feat.T.to(patch_feat.dtype)
                clip_logits = clip_sim.max(dim=1).values                     # [B, K] - best patch per attribute
                clip_probs = torch.sigmoid(clip_logits / 0.5)                # Softer temperature
            
            unseen_mask = 1.0 - seen_mask

            loss, data_term, kl_term, annealing, align_term, pseudo_term = criterion(
                alpha=alpha,
                targets=labels,
                seen_mask=seen_mask,
                epoch=epoch,
                max_epochs=epochs,
                align_logits=align_logits,
                clip_probs=clip_probs,
                unseen_mask=unseen_mask,
            )

            if torch.isnan(alpha).any() or torch.isnan(loss):
                print("NaN detected — stopping epoch early")
                break

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            if i % 200 == 0:
                # Compute weighted contributions for better diagnostics
                kl_contrib = annealing * criterion.kl_weight * kl_term.item()
                align_contrib = criterion.align_weight * align_term.item()
                pseudo_contrib = criterion.pseudo_weight * pseudo_term.item()
                
                # Compute diagnostic statistics
                S = alpha.sum(dim=-1)
                uncertainty = 2.0 / (S + 1e-8)
                adaptive_weight = (1.0 - uncertainty).clamp(0.0, 1.0)
                mean_adaptive_weight = (adaptive_weight * unseen_mask.unsqueeze(0)).sum() / (unseen_mask.sum() + 1e-8)
                
                clip_prob_unseen_mean = (clip_probs * unseen_mask.unsqueeze(0)).sum() / (unseen_mask.sum() + 1e-8)
                clip_prob_high_frac = ((clip_probs > 0.5) * unseen_mask.unsqueeze(0)).sum() / (unseen_mask.sum() + 1e-8)
                
                print(
                    f"Iter {i} | Loss: {loss.item():.4f} | "
                    f"Data: {data_term.item():.4f} | KL: {kl_term.item():.4f} (×{kl_contrib:.4f}) | "
                    f"Align: {align_term.item():.4f} (×{align_contrib:.4f}) | "
                    f"Pseudo: {pseudo_term.item():.4f} (×{pseudo_contrib:.4f})"
                )
                print(
                    f"  Adaptive weight: {mean_adaptive_weight.item():.3f} | "
                    f"CLIP pseudo (unseen): mean={clip_prob_unseen_mean.item():.3f} >0.5={clip_prob_high_frac.item():.2%}"
                )

        val_metrics, _, _ = evaluate(backbone, model, val_loader, device, threshold, seen_classes, unseen_classes)
        print(
            f"Val | F1: {val_metrics['f1']:.4f} | mA: {val_metrics['mA']:.4f} | "
            f"mAP: {val_metrics['mAP']:.4f} | AUROC: {val_metrics['AUROC']:.4f}"
        )
        print(
            f"  Probs: min={val_metrics['prob_min']:.3f} mean={val_metrics['prob_mean']:.3f} max={val_metrics['prob_max']:.3f} | "
            f"seen={val_metrics['prob_mean_seen']:.3f} unseen={val_metrics['prob_mean_unseen']:.3f}"
        )
        print(
            f"  Uncertainty: mean={val_metrics['uncertainty_mean']:.4f} | "
            f"seen={val_metrics['uncertainty_mean_seen']:.4f} unseen={val_metrics['uncertainty_mean_unseen']:.4f}"
        )

        if not args.no_tsne and (epoch + 1) % 5 == 0 and epoch_features:
            feature_tensor = torch.stack(epoch_features, dim=0).mean(dim=0)
            # tsne_dir = os.path.join("feature_tsne", f"shared_mlp_seed{seed}")
            tsne_dir = os.path.join("feature_tsne", f"dense_attention")
            plot_tsne(
                prototypes=feature_tensor,
                seen_classes=seen_classes,
                unseen_classes=unseen_classes,
                attr_names=ATTRIBUTES,
                epoch=epoch + 1,
                save_dir=tsne_dir,
            )

        if val_metrics["mAP"] > best_val_map:
            best_val_map = val_metrics["mAP"]
            torch.save(model.state_dict(), checkpoint_path)
            print(f"Saved best checkpoint (val mAP={best_val_map:.4f})")

    print(f"\nTraining complete. Best val mAP: {best_val_map:.4f}")
    print(f"Checkpoint: {checkpoint_path}")

    # ------------------------------------------------------------------
    # Post-training threshold calibration on validation set
    # ------------------------------------------------------------------
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    calibrate_and_save(backbone, model, val_loader, device, threshold, checkpoint_path, seen_classes, unseen_classes)


if __name__ == "__main__":
    main()
