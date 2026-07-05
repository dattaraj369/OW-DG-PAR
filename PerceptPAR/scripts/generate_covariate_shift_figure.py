#!/usr/bin/env python3
"""Generate a covariate-shift contrast figure for backpack attention."""

import argparse
import os
import sys
import types
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.cm as cm
import matplotlib.pyplot as plt
from matplotlib import patches as mpatches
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
    parser = argparse.ArgumentParser(
        description="Generate source/target dense-vs-sparse attention figure."
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Path to trained model checkpoint (.pth).",
    )
    parser.add_argument(
        "--source-image",
        required=True,
        help="Source-domain pedestrian image path (clean/sunny).",
    )
    parser.add_argument(
        "--target-image",
        default=None,
        help="Target-domain image path (snowy/cluttered). Required unless --synthetic.",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Create target-domain image by synthetic covariate shift on source image.",
    )
    parser.add_argument(
        "--attribute",
        default="Backpack",
        help="Attribute name to visualize (default: Backpack).",
    )
    parser.add_argument(
        "--output",
        default="figures/covariate_shift_contrast.pdf",
        help="Output figure path (.pdf or .png). A PNG copy is always also saved.",
    )
    parser.add_argument("--topk", type=int, default=20, help="Top-k sparse attention.")
    parser.add_argument("--temperature", type=float, default=0.07, help="Attention temperature.")
    parser.add_argument(
        "--hybrid-lambda",
        type=float,
        default=0.5,
        help="GCN hybrid lambda used by SimplePARModel.",
    )
    parser.add_argument(
        "--overlay-alpha",
        type=float,
        default=0.55,
        help="Heatmap blend factor in [0, 1].",
    )
    parser.add_argument(
        "--attn-percentile",
        type=float,
        default=99.0,
        help=(
            "Percentile used to clip the raw attention vector before normalizing. "
            "Values above this percentile are clamped, preventing a single dominant "
            "patch from compressing the rest of the map to near-zero. "
            "99 = mild, 90 = aggressive re-scaling, 100 = original min-max."
        ),
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=0.5,
        help=(
            "Power-law (gamma) exponent applied after normalization: heat = heat^gamma. "
            "Values < 1 brighten mid-range attention regions (e.g. 0.4 is very aggressive, "
            "0.7 is mild). Use 1.0 to disable."
        ),
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device for inference.",
    )
    return parser.parse_args()


def build_transform():
    return transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=CLIP_MEAN, std=CLIP_STD),
        ]
    )


def load_rgb_image(path):
    return Image.open(path).convert("RGB")


def synthesize_target_domain(pil_image, rng_seed=42):
    """Add darkness, noise and snow-like clutter for covariate shift."""
    rng = np.random.default_rng(rng_seed)

    arr = np.asarray(pil_image.resize((IMAGE_SIZE, IMAGE_SIZE)), dtype=np.float32) / 255.0
    h, w, _ = arr.shape

    # Dim overall scene to emulate harsh weather/lighting shift.
    arr = np.clip(arr * 0.62, 0.0, 1.0)

    # Add low-level gaussian sensor noise.
    noise = rng.normal(loc=0.0, scale=0.08, size=arr.shape).astype(np.float32)
    arr = np.clip(arr + noise, 0.0, 1.0)

    # Add sparse bright snow streaks/patches.
    snow_mask = rng.random((h, w)) < 0.075
    snow = np.zeros((h, w), dtype=np.float32)
    snow[snow_mask] = rng.uniform(0.75, 1.0, size=snow_mask.sum()).astype(np.float32)
    snow = np.clip(snow + 0.35 * np.roll(snow, shift=1, axis=0), 0.0, 1.0)
    arr = np.clip(arr + snow[..., None], 0.0, 1.0)

    return Image.fromarray((arr * 255).astype(np.uint8), mode="RGB")


def checkpoint_state_dict(ckpt_obj):
    if isinstance(ckpt_obj, dict):
        for key in ["model_state_dict", "state_dict", "model"]:
            if key in ckpt_obj and isinstance(ckpt_obj[key], dict):
                return ckpt_obj[key]
    return ckpt_obj


def extract_attention_map(backbone, model, image_tensor, attr_idx, use_sparse):
    """
    Run one forward pass and return final-block attention map [N] for one attribute.
    No permanent model changes: sparse_attention is restored immediately.
    """
    interaction = model.interaction
    interaction.use_sparse = use_sparse
    captured = []

    def patched_sparse_attention(self, queries, patches):
        q = self.q_proj(queries)  # [B, K, D]
        k = self.k_proj(patches)  # [B, N, D]
        v = self.v_proj(patches)  # [B, N, D]

        scores = torch.matmul(q, k.transpose(1, 2)) / self.temperature  # [B, K, N]

        if self.use_sparse:
            topk_vals, topk_idx = torch.topk(scores, k=min(self.topk, patches.shape[1]), dim=-1)
            sparse_scores = torch.full_like(scores, -1e9)
            sparse_scores.scatter_(-1, topk_idx, topk_vals)
            attention = F.softmax(sparse_scores, dim=-1)
        else:
            attention = F.softmax(scores, dim=-1)

        captured.append(attention.detach().cpu())
        return torch.matmul(attention, v)

    original_fn = interaction.sparse_attention
    interaction.sparse_attention = types.MethodType(patched_sparse_attention, interaction)
    try:
        with torch.no_grad():
            patches, _ = backbone.get_patch_features(image_tensor)
            _ = model(patches.float())
    finally:
        interaction.sparse_attention = original_fn

    if not captured:
        raise RuntimeError("No attention maps were captured from sparse_attention().")

    attn = captured[-1][0, attr_idx]  # final block, first image in batch
    return attn.numpy()


def attention_to_heatmap(attn_vec, percentile=99.0, gamma=0.5):
    """Convert a flat attention vector [N] to a normalised [H, W] heatmap.

    Args:
        attn_vec:   Raw attention weights, shape [N].
        percentile: Clip values above this percentile before normalising.
                    Prevents a single dominant patch from squashing the rest
                    of the map to near-black. 99 = mild, 90 = aggressive.
                    Use 100 to fall back to plain min-max.
        gamma:      Power-law exponent applied after [0,1] normalisation.
                    Values < 1 brighten mid-range regions so secondary
                    attention patches become clearly visible.
                    Use 1.0 to disable.
    """
    n = attn_vec.shape[0]
    grid = int(np.sqrt(n))
    if grid * grid != n:
        raise ValueError(f"Patch count {n} is not a square grid.")

    heat = torch.tensor(attn_vec, dtype=torch.float32).view(1, 1, grid, grid)
    heat = F.interpolate(heat, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bicubic", align_corners=False)
    heat = heat.squeeze().numpy()

    # --- Percentile clipping: stop 1-2 dominant patches from crushing the rest ---
    lo = heat.min()
    hi = np.percentile(heat, percentile)  # e.g. 99th percentile as the "max"
    if hi <= lo:  # degenerate: fall back to true max
        hi = heat.max()
    heat = np.clip(heat, lo, hi)
    heat = (heat - lo) / (hi - lo + 1e-8)   # [0, 1]

    # --- Gamma / power-law: lift mid-range values into visible territory ---
    heat = np.power(heat, gamma)             # gamma < 1 → brighter mid-tones

    return heat                              # [H, W] in [0, 1]


def heat_overlay(rgb_pil, heat, alpha):
    img = np.asarray(rgb_pil.resize((IMAGE_SIZE, IMAGE_SIZE)), dtype=np.float32) / 255.0
    heat_rgb = plt.colormaps.get_cmap("inferno")(heat)[..., :3]

    # Keep low-attention regions dim to emphasize sparse top-k support.
    focus = heat[..., None]
    darkened = img * (0.20 + 0.80 * focus)
    overlay = (1.0 - alpha) * darkened + alpha * heat_rgb
    return np.clip(overlay, 0.0, 1.0)


def union_bbox_from_attention(attn_vec):
    """Bounding box around top-k active patches for sparse-attention panel."""
    n = attn_vec.shape[0]
    grid = int(np.sqrt(n))
    patch = IMAGE_SIZE // grid

    active = np.where(attn_vec > 1e-6)[0]
    if active.size == 0:
        return None

    rows = active // grid
    cols = active % grid

    x0 = int(cols.min() * patch)
    y0 = int(rows.min() * patch)
    x1 = int((cols.max() + 1) * patch)
    y1 = int((rows.max() + 1) * patch)
    return x0, y0, x1 - x0, y1 - y0


def generate_figure(
    source_pil,
    target_pil,
    source_dense,
    source_sparse,
    target_dense,
    target_sparse,
    output_path,
    attr_name,
    topk,
    overlay_alpha,
    percentile=99.0,
    gamma=0.5,
):
    fig, axs = plt.subplots(2, 2, figsize=(11, 10), constrained_layout=True)

    panels = [
        (0, 0, source_pil, source_dense, "Standard Dense Attention"),
        (0, 1, source_pil, source_sparse["heat"], "Attribute-Guided Sparse Attention (Ours)"),
        (1, 0, target_pil, target_dense, "Standard Dense Attention"),
        (1, 1, target_pil, target_sparse["heat"], "Attribute-Guided Sparse Attention (Ours)"),
    ]

    for r, c, img, heat, title in panels:
        ax = axs[r, c]
        vis = heat_overlay(img, heat, alpha=overlay_alpha)
        ax.imshow(vis)
        ax.set_xticks([])
        ax.set_yticks([])
        if r == 0:
            ax.set_title(title, fontsize=12, pad=10, fontweight="bold")

    # Sparse-panel annotations to emphasize top-k truncation.
    for (r, c, raw_attn) in [(0, 1, source_sparse["raw"]), (1, 1, target_sparse["raw"])]:
        ax = axs[r, c]
        bbox = union_bbox_from_attention(raw_attn)
        if bbox is not None:
            x, y, w, h = bbox
            rect = mpatches.Rectangle(
                (x, y),
                w,
                h,
                linewidth=2.0,
                edgecolor="cyan",
                facecolor="none",
                linestyle="--",
            )
            ax.add_patch(rect)
        ax.text(
            0.02,
            0.90,  # Shifted down slightly from 0.98 for cleaner title breathing room
            f"top-k mask: k={topk} / N=196",
            transform=ax.transAxes,
            fontsize=9,
            color="white",
            va="top",
            ha="left",
            bbox={"facecolor": "black", "alpha": 0.45, "pad": 3, "edgecolor": "none"},
        )

    fig.text(0.02, 0.75, "Source Domain", rotation=90, va="center", fontsize=12, fontweight="bold")
    fig.text(0.02, 0.29, "Target Domain (Covariate Shift)", rotation=90, va="center", fontsize=12, fontweight="bold")
    fig.suptitle(
        f"Covariate Shift Contrast — Attribute: {attr_name}  "
        f"[clip@p{percentile:.0f}, γ={gamma}]",
        fontsize=13, fontweight="bold",
    )

    sm = plt.cm.ScalarMappable(cmap="inferno", norm=plt.Normalize(vmin=0.0, vmax=1.0))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axs.ravel().tolist(), fraction=0.02, pad=0.01)
    cbar.set_label("Attention Intensity", rotation=90)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=350, bbox_inches="tight")

    png_path = output_path.with_suffix(".png")
    fig.savefig(png_path, dpi=350, bbox_inches="tight")
    plt.close(fig)

    return output_path, png_path


def main():
    args = parse_args()
    device = args.device

    if args.attribute not in ATTRIBUTES:
        raise ValueError(f"Unknown attribute '{args.attribute}'.")
    attr_idx = ATTRIBUTES.index(args.attribute)

    if not args.synthetic and not args.target_image:
        raise ValueError("Provide --target-image or use --synthetic.")

    source_pil = load_rgb_image(args.source_image)
    target_pil = synthesize_target_domain(source_pil) if args.synthetic else load_rgb_image(args.target_image)
    transform = build_transform()

    source_t = transform(source_pil).unsqueeze(0).to(device)
    target_t = transform(target_pil).unsqueeze(0).to(device)

    backbone = CLIPBackbone(device=device).to(device)
    interaction = CrossAttention(
        dim=512,
        temperature=args.temperature,
        topk=args.topk,
        use_sparse=True,
    )
    model = SimplePARModel(
        interaction_module=interaction,
        attr_embeddings=backbone.attr_embeddings,
        hybrid_lambda=args.hybrid_lambda,
    ).to(device)

    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint_state_dict(ckpt))
    model.eval()

    source_dense_raw = extract_attention_map(backbone, model, source_t, attr_idx, use_sparse=False)
    source_sparse_raw = extract_attention_map(backbone, model, source_t, attr_idx, use_sparse=True)
    target_dense_raw = extract_attention_map(backbone, model, target_t, attr_idx, use_sparse=False)
    target_sparse_raw = extract_attention_map(backbone, model, target_t, attr_idx, use_sparse=True)

    p = args.attn_percentile
    g = args.gamma
    source_dense = attention_to_heatmap(source_dense_raw, percentile=p, gamma=g)
    target_dense = attention_to_heatmap(target_dense_raw, percentile=p, gamma=g)
    source_sparse_heat = attention_to_heatmap(source_sparse_raw, percentile=p, gamma=g)
    target_sparse_heat = attention_to_heatmap(target_sparse_raw, percentile=p, gamma=g)

    output_path = Path(args.output)
    pdf_out, png_out = generate_figure(
        source_pil=source_pil,
        target_pil=target_pil,
        source_dense=source_dense,
        source_sparse={"heat": source_sparse_heat, "raw": source_sparse_raw},
        target_dense=target_dense,
        target_sparse={"heat": target_sparse_heat, "raw": target_sparse_raw},
        output_path=output_path,
        attr_name=args.attribute,
        topk=args.topk,
        overlay_alpha=args.overlay_alpha,
        percentile=p,
        gamma=g,
    )

    print(f"Saved figure: {pdf_out}")
    print(f"Saved figure: {png_out}")


if __name__ == "__main__":
    main()
