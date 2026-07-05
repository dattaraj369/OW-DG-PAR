#!/usr/bin/env python3
"""Visualize where the model attends for a given attribute.

Three complementary methods on a single figure:
  1. CLIP similarity:  cosine(text_embed, each_patch_embed)  — no learned projections
  2. Cross-attention:  the model's actual Q/K/V attention weights (Block 1 or 2)
  3. GradCAM:          gradient of prediction w.r.t. patch features — what *matters*

Usage:
    python scripts/visualize_attention.py \
        --checkpoint checkpoints/shared_mlp_seed42.pth \
        --image ../msp60k/images/part9_030_00110_007.jpg \
        --attribute Backpack \
        --output figures/attention_backpack.png
"""

import argparse
import os
import sys
import types
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision import transforms

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs.attributes import ATTRIBUTES
from models.backbone.clip_model import CLIPBackbone
from models.interaction.cross_attention import CrossAttention
from models.simple_model import SimplePARModel


CLIP_MEAN = [0.48145466, 0.4578275, 0.40821073]
CLIP_STD = [0.26862954, 0.26130258, 0.27577711]
IMAGE_SIZE = 224


def parse_args():
    p = argparse.ArgumentParser(description="Attribute attention visualizer.")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--image", required=True, help="Input pedestrian image.")
    p.add_argument("--attribute", default="Backpack")
    p.add_argument("--output", default="figures/attention_vis.png")
    p.add_argument("--topk", type=int, default=20)
    p.add_argument("--temperature", type=float, default=0.07)
    p.add_argument("--hybrid-lambda", type=float, default=0.5)
    p.add_argument("--block", type=int, default=0, choices=[0, 1],
                   help="Which cross-attention block to capture (0=first, 1=second).")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def build_transform():
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=CLIP_MEAN, std=CLIP_STD),
    ])


# ────────────────────────────────────────────────────────────────────
# Method 1: CLIP zero-shot similarity (no learned projections)
# ────────────────────────────────────────────────────────────────────

def clip_similarity_map(backbone, image_tensor, attr_idx):
    """Cosine similarity between CLIP text embedding and each visual patch."""
    with torch.no_grad():
        patches, _ = backbone.get_patch_features(image_tensor)  # [1, 196, D]
        text_emb = backbone.attr_embeddings[attr_idx]            # [D]

    patches_n = F.normalize(patches[0].float(), dim=-1)      # [196, D]
    text_n = F.normalize(text_emb.float().unsqueeze(0), dim=-1)  # [1, D]
    sim = (patches_n @ text_n.T).squeeze(-1)             # [196]
    return sim.cpu().numpy()


# ────────────────────────────────────────────────────────────────────
# Method 2: Model cross-attention weights
# ────────────────────────────────────────────────────────────────────

def cross_attention_map(backbone, model, image_tensor, attr_idx, use_sparse, block=0):
    """Capture the actual attention weights from the model's cross-attention."""
    interaction = model.interaction
    orig_sparse = interaction.use_sparse
    interaction.use_sparse = use_sparse
    captured = []

    def hook(self, queries, patches):
        q = self.q_proj(queries)
        k = self.k_proj(patches)
        v = self.v_proj(patches)
        scores = torch.matmul(q, k.transpose(1, 2)) / self.temperature

        if self.use_sparse:
            topk_vals, topk_idx = torch.topk(
                scores, k=min(self.topk, patches.shape[1]), dim=-1
            )
            sparse_scores = torch.full_like(scores, -1e9)
            sparse_scores.scatter_(-1, topk_idx, topk_vals)
            attention = F.softmax(sparse_scores, dim=-1)
        else:
            attention = F.softmax(scores, dim=-1)

        captured.append(attention.detach().cpu())
        return torch.matmul(attention, v)

    original_fn = interaction.sparse_attention
    interaction.sparse_attention = types.MethodType(hook, interaction)
    try:
        with torch.no_grad():
            patches, _ = backbone.get_patch_features(image_tensor)
            _ = model(patches.float())
    finally:
        interaction.sparse_attention = original_fn
        interaction.use_sparse = orig_sparse

    if not captured:
        raise RuntimeError("No attention captured.")

    attn = captured[block][0, attr_idx]  # [196]
    return attn.numpy()


# ────────────────────────────────────────────────────────────────────
# Method 3: GradCAM — gradient-weighted importance
# ────────────────────────────────────────────────────────────────────

def gradcam_map(backbone, model, image_tensor, attr_idx):
    """GradCAM: gradient of the predicted alpha w.r.t. patch features.

    This tells you which patches actually *influence the prediction*,
    not just which patches the attention mechanism looks at.
    """
    model.eval()
    # Zero existing grads
    model.zero_grad()

    # Get patches and detach so we can reattach with grad tracking
    patches, _ = backbone.get_patch_features(image_tensor)  # [1, 196, D]
    patches = patches.float().detach().requires_grad_(True)

    alpha, uncertainty = model(patches)  # alpha: [1, K, 2]
    # Backprop from the "positive" evidence for this attribute
    target = alpha[0, attr_idx, 0]  # positive class evidence
    target.backward()

    grads = patches.grad[0]     # [196, D]
    feats = patches.detach()[0]  # [196, D]

    # Standard GradCAM: per-patch importance = ReLU(sum_d(grad_d * feat_d))
    # This is the dot product of gradient and feature for each patch
    cam = (grads * feats).sum(dim=-1)  # [196]
    cam = cam.cpu().numpy()
    cam = np.maximum(cam, 0)  # ReLU — only positive contributions

    # If all values are near zero (vanishing gradients through the model),
    # fall back to gradient magnitude as a proxy
    if cam.max() < 1e-8:
        cam_fallback = grads.norm(dim=-1).cpu().numpy()  # L2 norm per patch
        if cam_fallback.max() > 1e-8:
            cam = cam_fallback

    return cam


# ────────────────────────────────────────────────────────────────────
# Visualization helpers
# ────────────────────────────────────────────────────────────────────

def vec_to_heatmap(vec, percentile=98, gamma=0.5):
    """Convert [N] vector to [H, W] normalised heatmap."""
    n = vec.shape[0]
    grid = int(np.sqrt(n))
    assert grid * grid == n, f"Non-square patch grid: {n}"

    heat = torch.tensor(vec, dtype=torch.float32).view(1, 1, grid, grid)
    heat = F.interpolate(heat, size=(IMAGE_SIZE, IMAGE_SIZE),
                         mode="bicubic", align_corners=False)
    heat = heat.squeeze().numpy()

    lo = heat.min()
    hi = np.percentile(heat, percentile)
    if hi <= lo:
        hi = heat.max()
    heat = np.clip(heat, lo, hi)
    heat = (heat - lo) / (hi - lo + 1e-8)
    heat = np.power(heat, gamma)
    return heat


def overlay(rgb_pil, heat, alpha=0.5, cmap="inferno"):
    """Blend heatmap with original image."""
    img = np.asarray(rgb_pil.resize((IMAGE_SIZE, IMAGE_SIZE)), np.float32) / 255.0
    cmap_fn = plt.colormaps.get_cmap(cmap)
    heat_rgb = cmap_fn(heat)[..., :3]

    # Dim non-attended areas, brighten attended
    focus = heat[..., None]
    darkened = img * (0.25 + 0.75 * focus)
    blended = (1.0 - alpha) * darkened + alpha * heat_rgb
    return np.clip(blended, 0.0, 1.0)


# ────────────────────────────────────────────────────────────────────
# Main
# ────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    device = args.device

    if args.attribute not in ATTRIBUTES:
        raise ValueError(
            f"Unknown attribute '{args.attribute}'.\n"
            f"Available: {ATTRIBUTES}"
        )
    attr_idx = ATTRIBUTES.index(args.attribute)

    # ── Load image ──
    pil = Image.open(args.image).convert("RGB")
    transform = build_transform()
    img_t = transform(pil).unsqueeze(0).to(device)

    # ── Build model ──
    backbone = CLIPBackbone(device=device).to(device)
    interaction = CrossAttention(
        dim=512, temperature=args.temperature,
        topk=args.topk, use_sparse=True,
    )
    model = SimplePARModel(
        interaction_module=interaction,
        attr_embeddings=backbone.attr_embeddings,
        hybrid_lambda=args.hybrid_lambda,
    ).to(device)

    ckpt = torch.load(args.checkpoint, map_location=device)
    sd = ckpt
    if isinstance(ckpt, dict):
        for k in ["model_state_dict", "state_dict", "model"]:
            if k in ckpt:
                sd = ckpt[k]
                break
    model.load_state_dict(sd)
    model.eval()

    # ── Compute attention maps ──
    print(f"Computing attention for attribute: {args.attribute} (idx={attr_idx})")

    clip_sim = clip_similarity_map(backbone, img_t, attr_idx)
    cross_attn_sparse = cross_attention_map(
        backbone, model, img_t, attr_idx, use_sparse=True, block=args.block
    )
    cross_attn_dense = cross_attention_map(
        backbone, model, img_t, attr_idx, use_sparse=False, block=args.block
    )
    gradcam = gradcam_map(backbone, model, img_t, attr_idx)

    # Print raw stats for debugging
    for name, vec in [("CLIP sim", clip_sim), ("Cross-attn sparse", cross_attn_sparse),
                      ("Cross-attn dense", cross_attn_dense), ("GradCAM", gradcam)]:
        print(f"  {name:22s}: min={vec.min():.4f}  max={vec.max():.4f}  "
              f"mean={vec.mean():.4f}  std={vec.std():.4f}  "
              f"top5={np.sort(vec)[-5:]}")

    # ── Build heatmaps ──
    clip_heat = vec_to_heatmap(clip_sim, percentile=98, gamma=0.5)
    sparse_heat = vec_to_heatmap(cross_attn_sparse, percentile=95, gamma=0.5)
    dense_heat = vec_to_heatmap(cross_attn_dense, percentile=95, gamma=0.5)
    grad_heat = vec_to_heatmap(gradcam, percentile=95, gamma=0.5)

    # ── Plot ──
    fig, axs = plt.subplots(1, 5, figsize=(22, 5), constrained_layout=True)

    panels = [
        (0, pil, None, "Original Image"),
        (1, pil, clip_heat, "CLIP Similarity\n(zero-shot, no QKV)"),
        (2, pil, dense_heat, f"Dense Cross-Attn\n(Block {args.block+1})"),
        (3, pil, sparse_heat, f"Sparse Cross-Attn\n(Block {args.block+1}, k={args.topk})"),
        (4, pil, grad_heat, "GradCAM\n(gradient attribution)"),
    ]

    for idx, img, heat, title in panels:
        ax = axs[idx]
        if heat is None:
            ax.imshow(np.asarray(img.resize((IMAGE_SIZE, IMAGE_SIZE))))
        else:
            ax.imshow(overlay(img, heat, alpha=0.55))
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(
        f"Attention Visualisation — Attribute: {args.attribute}",
        fontsize=14, fontweight="bold",
    )

    # Colorbar
    sm = plt.cm.ScalarMappable(cmap="inferno", norm=plt.Normalize(0, 1))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axs.ravel().tolist(), fraction=0.015, pad=0.01)
    cbar.set_label("Attention Intensity", rotation=90)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}")

    # Also save as PDF if output is PNG
    if out.suffix == ".png":
        pdf = out.with_suffix(".pdf")
        fig2, axs2 = plt.subplots(1, 5, figsize=(22, 5), constrained_layout=True)
        for idx, img, heat, title in panels:
            ax = axs2[idx]
            if heat is None:
                ax.imshow(np.asarray(img.resize((IMAGE_SIZE, IMAGE_SIZE))))
            else:
                ax.imshow(overlay(img, heat, alpha=0.55))
            ax.set_title(title, fontsize=11, fontweight="bold")
            ax.set_xticks([])
            ax.set_yticks([])
        fig2.suptitle(f"Attention Visualisation — Attribute: {args.attribute}",
                      fontsize=14, fontweight="bold")
        sm2 = plt.cm.ScalarMappable(cmap="inferno", norm=plt.Normalize(0, 1))
        sm2.set_array([])
        fig2.colorbar(sm2, ax=axs2.ravel().tolist(), fraction=0.015, pad=0.01).set_label(
            "Attention Intensity", rotation=90
        )
        fig2.savefig(pdf, dpi=300, bbox_inches="tight")
        plt.close(fig2)
        print(f"Saved: {pdf}")


if __name__ == "__main__":
    main()
