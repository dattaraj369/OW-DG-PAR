#!/usr/bin/env python3
"""Per-attribute diagnostic analysis for PerceptPAR models."""

import argparse
import json
import os
import sys
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs.attribute_groups import get_attribute_metadata, get_mutually_exclusive_index_groups
from configs.attributes import ATTRIBUTES
from models.backbone.clip_model import CLIPBackbone
from models.dataset.dataloader import get_dataloader
from models.interaction.cross_attention import CrossAttention
from models.simple_model import SimplePARModel
from utils.paths import resolve_class_split_path, resolve_dataset_path
from utils.threshold_calibrator import ThresholdCalibrator
from utils.metrics import (
    compute_metrics,
    compute_per_attribute_metrics,
    fit_per_attribute_thresholds,
    macro_metrics_from_per_attr,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Per-attribute PAR analysis")
    parser.add_argument(
        "--dataset-path",
        default="../msp60k",
    )
    parser.add_argument(
        "--checkpoint",
        default="checkpoints/shared_mlp_seed42.pth",
    )
    parser.add_argument(
        "--thresholds",
        default=None,
        help="Path to calibrated thresholds JSON produced by train.py.  "
             "When provided, the report also includes a calibrated-F1 column.",
    )
    parser.add_argument(
        "--run-id",
        default=None,
        help="Output folder name under results/analysis/",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--threshold", type=float, default=0.3)
    parser.add_argument("--split", default="test", choices=["train", "test"])
    parser.add_argument(
        "--fit-thresholds-on",
        default="train",
        choices=["train", "test", "none"],
        help="Split used to fit per-attribute optimal thresholds",
    )
    parser.add_argument(
        "--class-split",
        default=None,
        help="Path to class_split.json (defaults to dataset or configs/class_split.json)",
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    return parser.parse_args()


def build_model(backbone, device):
    interaction = CrossAttention(dim=512, temperature=0.07, topk=20)
    model = SimplePARModel(
        interaction_module=interaction,
        attr_embeddings=backbone.attr_embeddings,
    ).to(device)
    return model


@torch.no_grad()
def run_inference(backbone, model, loader, device, collect_features=False):
    all_probs = []
    all_labels = []
    all_uncertainty = []
    all_features = []
    all_clip_cls = []
    all_clip_patchmax = []

    attr_emb = F.normalize(backbone.attr_embeddings.float(), dim=-1)

    for batch in loader:
        images = batch["image"].to(device)
        labels = batch["labels"]

        patches, cls = backbone.get_patch_features(images)
        patches = patches.float()

        if collect_features:
            alpha, uncertainty, H = model(patches, return_features=True)
            all_features.append(H.cpu())
        else:
            alpha, uncertainty = model(patches)

        probs = alpha[..., 1] / alpha.sum(dim=-1)

        # CLIP baselines
        cls_n = F.normalize(cls.float(), dim=-1)
        clip_cls_score = torch.matmul(cls_n, attr_emb.t())

        patch_n = F.normalize(patches, dim=-1)
        patch_sim = torch.matmul(patch_n, attr_emb.t())
        clip_patchmax_score = patch_sim.max(dim=1).values

        all_probs.append(probs.cpu())
        all_labels.append(labels)
        all_uncertainty.append(uncertainty.cpu())
        all_clip_cls.append(clip_cls_score.cpu())
        all_clip_patchmax.append(clip_patchmax_score.cpu())

    out = {
        "probs": torch.cat(all_probs, dim=0),
        "labels": torch.cat(all_labels, dim=0),
        "uncertainty": torch.cat(all_uncertainty, dim=0),
        "clip_cls": torch.cat(all_clip_cls, dim=0),
        "clip_patchmax": torch.cat(all_clip_patchmax, dim=0),
    }
    if collect_features:
        out["features"] = torch.cat(all_features, dim=0)
    return out


def failure_tag(fp, fn):
    if fp > 2 * fn and fp > 10:
        return "FP_dominant"
    if fn > 2 * fp and fn > 10:
        return "FN_dominant"
    return "balanced"


def compute_feature_diagnostics(features, labels):
    """features: [B, K, D], labels: [B, K]"""
    B, K, D = features.shape
    norms = features.norm(dim=-1).mean(dim=0).numpy()
    separability = np.zeros(K, dtype=np.float64)

    feat_np = F.normalize(features, dim=-1).numpy()
    labels_np = labels.numpy()

    for k in range(K):
        pos = feat_np[labels_np[:, k] == 1, k]
        neg = feat_np[labels_np[:, k] == 0, k]
        if len(pos) < 2 or len(neg) < 2:
            separability[k] = 0.0
            continue
        pos_centroid = pos.mean(axis=0)
        neg_centroid = neg.mean(axis=0)
        pos_centroid /= np.linalg.norm(pos_centroid) + 1e-8
        neg_centroid /= np.linalg.norm(neg_centroid) + 1e-8
        between = 1.0 - np.dot(pos_centroid, neg_centroid)
        within = (
            np.mean(1.0 - (pos @ pos_centroid))
            + np.mean(1.0 - (neg @ neg_centroid))
        ) / 2
        separability[k] = between / (within + 1e-8)

    return norms, separability


def count_exclusive_violations(preds, exclusive_groups):
    violations = []
    for group in exclusive_groups:
        if len(group) < 2:
            continue
        group_preds = preds[:, group]
        n_viol = int((group_preds.sum(axis=1) > 1).sum())
        violations.append({"group_indices": group, "violations": n_viol})
    violations.sort(key=lambda x: x["violations"], reverse=True)
    return violations[:10]


def build_report_table(
    probs,
    labels,
    uncertainty,
    clip_cls,
    clip_patchmax,
    meta,
    train_freq,
    test_freq,
    threshold,
    optimal_thresholds,
    features=None,
):
    K = len(ATTRIBUTES)
    per_attr = compute_per_attribute_metrics(
        probs, labels, threshold, score_type="prob"
    )
    per_attr_opt = compute_per_attribute_metrics(
        probs, labels, optimal_thresholds, score_type="prob"
    )
    clip_cls_metrics = compute_per_attribute_metrics(
        clip_cls, labels, threshold, score_type="prob"
    )
    clip_patch_metrics = compute_per_attribute_metrics(
        clip_patchmax, labels, threshold, score_type="prob"
    )

    norms, separability = None, None
    if features is not None:
        norms, separability = compute_feature_diagnostics(features, labels)

    rows = []
    for k in range(K):
        m = meta[k]
        train_row = train_freq[train_freq["attr_idx"] == k]
        test_row = test_freq[test_freq["attr_idx"] == k]

        row = {
            "attr_idx": k,
            "attr_name": m["name"],
            "group": m["group"],
            "split_type": m["split"],
            "train_pos_rate": float(train_row["pos_rate"].iloc[0]) if len(train_row) else np.nan,
            "test_pos_rate": float(test_row["pos_rate"].iloc[0]) if len(test_row) else np.nan,
            "pred_pos_rate": float(per_attr["pred_pos_rate"][k]),
            "f1": float(per_attr["f1"][k]),
            "f1_optimal": float(per_attr_opt["f1"][k]),
            "optimal_threshold": float(optimal_thresholds[k]),
            "mA": float(per_attr["mA"][k]),
            "precision": float(per_attr["precision"][k]),
            "recall": float(per_attr["recall"][k]),
            "mAP": float(per_attr["mAP"][k]),
            "AUROC": float(per_attr["AUROC"][k]),
            "tp": int(per_attr["tp"][k]),
            "tn": int(per_attr["tn"][k]),
            "fp": int(per_attr["fp"][k]),
            "fn": int(per_attr["fn"][k]),
            "mean_uncertainty": float(uncertainty[:, k].mean()),
            "failure_type": failure_tag(
                per_attr["fp"][k], per_attr["fn"][k]
            ),
            "clip_cls_mAP": float(clip_cls_metrics["mAP"][k]),
            "clip_cls_f1": float(clip_cls_metrics["f1"][k]),
            "clip_patchmax_mAP": float(clip_patch_metrics["mAP"][k]),
            "clip_patchmax_f1": float(clip_patch_metrics["f1"][k]),
        }
        if norms is not None:
            row["feature_norm"] = float(norms[k])
            row["feature_separability"] = float(separability[k])

        rows.append(row)

    return pd.DataFrame(rows)


def save_plots(report_df, output_dir, threshold):
    plots_dir = os.path.join(output_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    df = report_df.sort_values("f1", ascending=True)
    colors = df["split_type"].map({"seen": "steelblue", "unseen": "indianred"})

    # F1 bar chart
    fig, ax = plt.subplots(figsize=(14, 10))
    ax.barh(df["attr_name"], df["f1"], color=colors)
    ax.set_xlabel("F1")
    ax.set_title(f"Per-attribute F1 @ threshold={threshold}")
    ax.axvline(df["f1"].mean(), color="gray", linestyle="--", label="mean F1")
    ax.legend(handles=[
        plt.Line2D([0], [0], color="steelblue", lw=4, label="seen"),
        plt.Line2D([0], [0], color="indianred", lw=4, label="unseen"),
    ])
    fig.tight_layout()
    fig.savefig(os.path.join(plots_dir, "f1_per_attribute.png"), dpi=150)
    plt.close(fig)

    # pos rate vs F1
    fig, ax = plt.subplots(figsize=(8, 6))
    for split_type, color in [("seen", "steelblue"), ("unseen", "indianred")]:
        sub = report_df[report_df["split_type"] == split_type]
        ax.scatter(sub["test_pos_rate"], sub["f1"], c=color, label=split_type, alpha=0.7)
    ax.set_xlabel("Test positive rate")
    ax.set_ylabel("F1")
    ax.set_title("Test positive rate vs F1")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(plots_dir, "pos_rate_vs_f1.png"), dpi=150)
    plt.close(fig)

    # optimal threshold vs train pos rate
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(report_df["train_pos_rate"], report_df["optimal_threshold"], alpha=0.7)
    ax.set_xlabel("Train positive rate")
    ax.set_ylabel("Optimal threshold")
    ax.set_title("Calibration: optimal τ vs train frequency")
    fig.tight_layout()
    fig.savefig(os.path.join(plots_dir, "opt_threshold_vs_train_rate.png"), dpi=150)
    plt.close(fig)

    # mAP vs AUROC
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(report_df["mAP"], report_df["AUROC"], c=colors, alpha=0.7)
    ax.set_xlabel("mAP")
    ax.set_ylabel("AUROC")
    ax.set_title("Ranking quality: mAP vs AUROC")
    fig.tight_layout()
    fig.savefig(os.path.join(plots_dir, "map_vs_auroc.png"), dpi=150)
    plt.close(fig)

    # F1 by group boxplot
    fig, ax = plt.subplots(figsize=(12, 6))
    groups = sorted(report_df["group"].unique())
    data = [report_df[report_df["group"] == g]["f1"].values for g in groups]
    ax.boxplot(data, tick_labels=groups)
    ax.set_ylabel("F1")
    ax.set_title("F1 distribution by attribute group")
    plt.xticks(rotation=45, ha="right")
    fig.tight_layout()
    fig.savefig(os.path.join(plots_dir, "f1_by_group.png"), dpi=150)
    plt.close(fig)

    # Uncertainty histogram
    fig, ax = plt.subplots(figsize=(8, 6))
    seen_unc = report_df[report_df["split_type"] == "seen"]["mean_uncertainty"]
    unseen_unc = report_df[report_df["split_type"] == "unseen"]["mean_uncertainty"]
    ax.hist(seen_unc, bins=15, alpha=0.6, label="seen", color="steelblue")
    ax.hist(unseen_unc, bins=15, alpha=0.6, label="unseen", color="indianred")
    ax.set_xlabel("Mean uncertainty")
    ax.set_ylabel("Count (attributes)")
    ax.set_title("Per-attribute mean uncertainty")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(plots_dir, "uncertainty_hist.png"), dpi=150)
    plt.close(fig)

    # CLIP vs trained mAP
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(report_df["clip_patchmax_mAP"], report_df["mAP"], alpha=0.7)
    lims = [0, max(report_df["mAP"].max(), report_df["clip_patchmax_mAP"].max()) + 0.05]
    ax.plot(lims, lims, "k--", alpha=0.3)
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("CLIP patch-max mAP")
    ax.set_ylabel("Trained model mAP")
    ax.set_title("Trained vs CLIP baseline (patch-max)")
    fig.tight_layout()
    fig.savefig(os.path.join(plots_dir, "trained_vs_clip_map.png"), dpi=150)
    plt.close(fig)


def print_summary(report_df, seen_classes, unseen_classes, threshold):
    per_attr = {
        "f1": report_df["f1"].values,
        "mA": report_df["mA"].values,
        "mAP": report_df["mAP"].values,
    }

    def macro(indices):
        idx = list(indices)
        return {
            "f1": float(report_df.iloc[idx]["f1"].mean()),
            "mA": float(report_df.iloc[idx]["mA"].mean()),
            "f1_opt": float(report_df.iloc[idx]["f1_optimal"].mean()),
        }

    overall = macro(range(len(report_df)))
    seen = macro(seen_classes)
    unseen = macro(unseen_classes)

    print("\n==============================")
    print("MACRO SUMMARY")
    print("==============================")
    print(f"Threshold: {threshold}")
    for name, m in [("Overall", overall), ("Seen", seen), ("Unseen", unseen)]:
        print(
            f"{name:8s} | F1={m['f1']:.4f} | mA={m['mA']:.4f} | "
            f"F1@optimal={m['f1_opt']:.4f}"
        )

    print("\nWorst 10 attributes by F1:")
    print(
        report_df.nsmallest(10, "f1")[
            ["attr_name", "split_type", "f1", "mAP", "failure_type", "pred_pos_rate", "test_pos_rate"]
        ].to_string(index=False)
    )

    print("\nLargest F1 gain with per-attribute thresholds:")
    report_df = report_df.copy()
    report_df["f1_gain"] = report_df["f1_optimal"] - report_df["f1"]
    print(
        report_df.nlargest(10, "f1_gain")[
            ["attr_name", "f1", "f1_optimal", "optimal_threshold", "failure_type"]
        ].to_string(index=False)
    )


def main():
    args = parse_args()
    args.dataset_path = resolve_dataset_path(args.dataset_path)

    run_id = args.run_id or os.path.splitext(os.path.basename(args.checkpoint))[0]
    output_dir = os.path.join("results", "analysis", run_id)
    os.makedirs(output_dir, exist_ok=True)

    split_path = resolve_class_split_path(args.dataset_path, args.class_split)
    if not os.path.isfile(split_path):
        raise FileNotFoundError(
            f"class_split.json not found at {split_path}. "
            "Set --class-split or PERCEPTPAR_CLASS_SPLIT, or place file under configs/class_split.json"
        )
    with open(split_path) as f:
        split_data = json.load(f)
    seen_classes = split_data["train_classes"]
    unseen_classes = split_data["unseen_classes"]
    meta = get_attribute_metadata(seen_classes, unseen_classes)

    freq_path = "results/attribute_frequencies.csv"
    csv_dataset = os.path.join(args.dataset_path, "msp60k_split.csv")
    if not os.path.isfile(freq_path) and os.path.isfile(csv_dataset):
        from scripts.dataset_stats import compute_frequencies
        freq_df = compute_frequencies(args.dataset_path)
        os.makedirs("results", exist_ok=True)
        freq_df.to_csv(freq_path, index=False)
    elif os.path.isfile(freq_path):
        freq_df = pd.read_csv(freq_path)
    else:
        raise FileNotFoundError(
            f"Dataset CSV not found at {csv_dataset} and no cached {freq_path}"
        )

    train_freq = freq_df[freq_df["split"] == "train"]
    test_freq = freq_df[freq_df["split"] == "test"]

    device = args.device
    backbone = CLIPBackbone(device=device).to(device)
    model = build_model(backbone, device)

    if os.path.isfile(args.checkpoint):
        model.load_state_dict(
            torch.load(args.checkpoint, map_location=device, weights_only=True)
        )
        print(f"Loaded checkpoint: {args.checkpoint}")
    else:
        print(f"Warning: checkpoint not found at {args.checkpoint}, using random weights")

    model.eval()

    eval_loader = get_dataloader(
        root_dir=args.dataset_path,
        split=args.split,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    print(f"Running inference on split={args.split} ({len(eval_loader.dataset)} samples)...")
    eval_out = run_inference(
        backbone, model, eval_loader, device, collect_features=True
    )

    optimal_thresholds = np.full(len(ATTRIBUTES), args.threshold)
    if args.fit_thresholds_on != "none":
        fit_loader = get_dataloader(
            root_dir=args.dataset_path,
            split=args.fit_thresholds_on,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
        )
        print(f"Fitting per-attribute thresholds on split={args.fit_thresholds_on}...")
        fit_out = run_inference(backbone, model, fit_loader, device, collect_features=False)
        optimal_thresholds, _ = fit_per_attribute_thresholds(
            fit_out["probs"], fit_out["labels"], metric="f1", score_type="prob"
        )

    report_df = build_report_table(
        eval_out["probs"],
        eval_out["labels"],
        eval_out["uncertainty"],
        eval_out["clip_cls"],
        eval_out["clip_patchmax"],
        meta,
        train_freq,
        test_freq,
        args.threshold,
        optimal_thresholds,
        features=eval_out.get("features"),
    )

    csv_path = os.path.join(output_dir, "per_attribute_metrics.csv")
    report_df.to_csv(csv_path, index=False)

    clip_df = report_df[
        [
            "attr_idx", "attr_name", "split_type",
            "clip_cls_mAP", "clip_cls_f1",
            "clip_patchmax_mAP", "clip_patchmax_f1",
            "mAP", "f1",
        ]
    ].copy()
    clip_df["mAP_delta_vs_clip"] = clip_df["mAP"] - clip_df["clip_patchmax_mAP"]
    clip_df.to_csv(os.path.join(output_dir, "clip_baseline.csv"), index=False)

    per_attr_fixed = compute_per_attribute_metrics(
        eval_out["probs"], eval_out["labels"], args.threshold, score_type="prob"
    )
    per_attr_opt = compute_per_attribute_metrics(
        eval_out["probs"], eval_out["labels"], optimal_thresholds, score_type="prob"
    )

    exclusive_violations = count_exclusive_violations(
        per_attr_fixed["preds"],
        get_mutually_exclusive_index_groups(),
    )
    with open(os.path.join(output_dir, "exclusive_violations.json"), "w") as f:
        json.dump(exclusive_violations, f, indent=2)

    summary = {
        "run_id": run_id,
        "checkpoint": args.checkpoint,
        "classifier_type": "shared_mlp",
        "eval_split": args.split,
        "threshold": args.threshold,
        "fit_thresholds_on": args.fit_thresholds_on,
        "timestamp": datetime.now().isoformat(),
        "overall_f1": float(report_df["f1"].mean()),
        "overall_mA": float(report_df["mA"].mean()),
        "overall_f1_optimal": float(report_df["f1_optimal"].mean()),
        "seen_f1": float(report_df[report_df["split_type"] == "seen"]["f1"].mean()),
        "unseen_f1": float(report_df[report_df["split_type"] == "unseen"]["f1"].mean()),
        "seen_f1_optimal": float(
            report_df[report_df["split_type"] == "seen"]["f1_optimal"].mean()
        ),
        "unseen_f1_optimal": float(
            report_df[report_df["split_type"] == "unseen"]["f1_optimal"].mean()
        ),
        "compute_metrics_fixed": compute_metrics(
            eval_out["probs"], eval_out["labels"], args.threshold, score_type="prob"
        ),
        "compute_metrics_optimal": macro_metrics_from_per_attr(per_attr_opt),
    }
    with open(os.path.join(output_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    # ------------------------------------------------------------------
    # Optional: calibrated-threshold reporting
    # ------------------------------------------------------------------
    thresh_file = args.thresholds
    if thresh_file is None:
        # Auto-detect: look for <checkpoint_stem>_thresholds.json
        stem = os.path.splitext(args.checkpoint)[0]
        auto = stem + "_thresholds.json"
        if os.path.isfile(auto):
            thresh_file = auto

    if thresh_file and os.path.isfile(thresh_file):
        calibrator = ThresholdCalibrator.load(thresh_file)
        print(f"\nApplying calibrated thresholds from {thresh_file}")
        print(calibrator.summary())

        cal_thresholds = calibrator.thresholds   # [K] ndarray
        per_attr_cal = compute_per_attribute_metrics(
            eval_out["probs"], eval_out["labels"], cal_thresholds, score_type="prob"
        )
        report_df["f1_calibrated"] = per_attr_cal["f1"]
        report_df["calibrated_threshold"] = cal_thresholds

        cal_overall = float(report_df["f1_calibrated"].mean())
        cal_seen    = float(report_df[report_df["split_type"] == "seen"]["f1_calibrated"].mean())
        cal_unseen  = float(report_df[report_df["split_type"] == "unseen"]["f1_calibrated"].mean())
        print(f"\nCalibrated F1 — Overall={cal_overall:.4f}  Seen={cal_seen:.4f}  Unseen={cal_unseen:.4f}")

        summary["calibrated_f1_overall"]  = cal_overall
        summary["calibrated_f1_seen"]     = cal_seen
        summary["calibrated_f1_unseen"]   = cal_unseen
        summary["calibrated_thresholds_file"] = thresh_file

        # Overwrite summary JSON with calibrated metrics
        with open(os.path.join(output_dir, "summary.json"), "w") as f:
            json.dump(summary, f, indent=2)
        # Overwrite CSV with calibrated columns
        report_df.to_csv(csv_path, index=False)

    save_plots(report_df, output_dir, args.threshold)
    print_summary(report_df, seen_classes, unseen_classes, args.threshold)

    print(f"\nSaved analysis to {output_dir}")
    print(f"  - {csv_path}")
    print(f"  - {os.path.join(output_dir, 'plots/')}")


if __name__ == "__main__":
    main()
