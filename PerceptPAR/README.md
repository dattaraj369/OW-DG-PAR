# PerceptPAR - Phase 2

Pedestrian Attribute Recognition (PAR) with Generalized Zero-Shot Learning (GZSL).

The model uses a frozen CLIP ViT-B/16 backbone, sparse cross-attention between
image patches and attribute text embeddings, a semantic GCN for attribute
relationship reasoning, and a shared evidential MLP head for uncertainty-aware
classification. **Phase 2** includes semantic alignment losses, CLIP pseudo-labeling,
temperature scaling, and label smoothing to address GZSL failures and improve
unseen attribute performance. Inference uses per-attribute calibrated thresholds
with semantic similarity transfer for unseen attributes.

---

## Project Structure

```
PerceptPAR/
├── train.py                       # Training entry point
├── test.py                        # Evaluation entry point
├── configs/
│   ├── attributes.py              # 57 attribute names + text prompts
│   ├── attribute_groups.py        # Semantic groupings and mutual exclusions
│   └── experiments.yaml           # Training hyperparameters
├── models/
│   ├── simple_model.py            # SimplePARModel (shared_mlp architecture)
│   ├── backbone/clip_model.py     # Frozen CLIP backbone
│   ├── interaction/cross_attention.py
│   ├── gcn/gcn_layer.py           # Semantic GCN
│   └── dataset/dataloader.py
├── utils/
│   ├── losses.py                  # EvidentialLoss with pos_weight, semantic alignment, pseudo-labels, and label smoothing
│   ├── metrics.py                 # F1, mAP, AUROC, per-attribute metrics
│   ├── threshold_calibrator.py    # Per-attribute threshold calibration with TemperatureScaler and unseen transfer
│   ├── paths.py                   # Dataset path resolution
│   └── tsne_visualization.py
├── scripts/
│   ├── run_ablation.py            # Train + calibrate + analyse in one go
│   ├── analyze_attributes.py      # Per-attribute diagnostic report
│   ├── dataset_stats.py           # Compute per-attribute class frequencies
│   └── smoke_test_pipeline.py     # Fast local sanity check
└── checkpoints/
    ├── shared_mlp_seed42.pth              # Trained model weights
    └── shared_mlp_seed42_thresholds.json  # Per-attribute calibrated thresholds
```

---

## Environment Setup

```bash
cd PerceptPAR
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The CLIP ViT-B/16 weights (`ViT-B-16.pt`) must be in the project root, or set
the environment variable:

```bash
export CLIP_MODEL_PATH=/path/to/ViT-B-16.pt
```

The MSP60K dataset root must contain:
- `train/` and `test/` image folders
- `msp60k_split.csv` (image paths + binary labels)
- `class_split.json` (seen / unseen attribute index lists)

Point to the dataset with the `--dataset-path` flag or set:

```bash
export MSP60K_PATH=/path/to/msp60k
```

---

## Quick Sanity Check (no dataset required)

```bash
python scripts/smoke_test_pipeline.py
```

This verifies model forward pass, ThresholdCalibrator, and metric functions
using random tensors and the existing checkpoint if present.

---

## Training

Train the `shared_mlp` model with Phase 2 improvements including semantic alignment,
CLIP pseudo-labeling, temperature scaling, and label smoothing:

```bash
python train.py \
    --dataset-path /path/to/msp60k \
    --device cuda:0
```

**What happens automatically:**
1. Computes per-attribute `pos_weight` from the training split (rare attributes
   get up to 10× upweighting).
2. **Phase 2 Training Features:**
   - Semantic alignment loss: pulls visual features toward CLIP text embeddings
   - CLIP pseudo-labeling: uses CLIP zero-shot predictions as soft labels for unseen attributes
   - Temperature scaling: learnable per-attribute temperature parameters in the model
   - Label smoothing: reduces overconfidence on seen attributes (default 0.1)
3. Trains for 30 epochs, saving the best checkpoint by validation mAP to
   `checkpoints/shared_mlp_seed42.pth`.
4. After training, runs `ThresholdCalibrator.fit()` on the validation split and
   transfers thresholds to unseen attributes using CLIP embedding similarity.
   Saves calibrated thresholds to `checkpoints/shared_mlp_seed42_thresholds.json`.

### Common flags

| Flag | Default | Description |
|------|---------|-------------|
| `--dataset-path` | `../msp60k` | Path to MSP60K root |
| `--device` | `cuda` | Device (`cuda`, `cuda:0`, `cuda:1`, `cpu`) |
| `--epochs` | `30` | Number of training epochs |
| `--batch-size` | `128` | Batch size |
| `--lr` | `1e-4` | Learning rate |
| `--seed` | `42` | Random seed |
| `--checkpoint-dir` | `checkpoints` | Directory to save `.pth` files |
| `--checkpoint-name` | `shared_mlp_seed42.pth` | Checkpoint filename |
| `--val-ratio` | `0.1` | Fraction of training data held out for validation |
| `--no-pos-weight` | off | Disable positive-class weighting |
| `--no-tsne` | off | Skip t-SNE visualisations every 5 epochs |

### Phase 2 Training Logs

The training logs now include additional loss components:

```
Iter 0 | Loss: 0.0048 | Data: 0.6134 | KL: 0.1170 | Align: 0.0234 | Pseudo: 0.0156 | Anneal: 0.000
```

- **Data**: Evidential data loss (main classification loss)
- **KL**: KL divergence regularization term
- **Align**: Semantic alignment loss (visual-text contrastive)
- **Pseudo**: CLIP pseudo-label regularization loss
- **Anneal**: KL annealing coefficient

### Run on a specific GPU in the background

```bash
nohup python train.py \
    --dataset-path /path/to/msp60k \
    --device cuda:1 \
    > train.log 2>&1 &
```

---

## Testing / Inference

Evaluate the trained model on the test split. **Phase 2** calibrated per-attribute
thresholds with unseen similarity transfer are loaded automatically from the JSON file next to the checkpoint.

```bash
python test.py \
    --checkpoint checkpoints/shared_mlp_seed42.pth \
    --dataset-path /path/to/msp60k \
    --device cuda:0
```

The script prints two evaluation blocks:

1. **Fixed threshold τ=0.3** — quick reference baseline.
2. **Calibrated per-attribute thresholds** — the primary result, using
   `shared_mlp_seed42_thresholds.json` with Phase 2 unseen threshold transfer.

### Common flags

| Flag | Default | Description |
|------|---------|-------------|
| `--checkpoint` | `checkpoints/shared_mlp_seed42.pth` | Model weights |
| `--thresholds` | auto-detected | Path to `_thresholds.json`. Defaults to `<checkpoint_stem>_thresholds.json` |
| `--dataset-path` | env / `../msp60k` | Path to MSP60K root |
| `--device` | `cuda` | Device |
| `--batch-size` | `64` | Inference batch size |
| `--no-calibration` | off | Skip calibrated evaluation (only print fixed-threshold results) |

### Test with fixed threshold only (no calibration file needed)

```bash
python test.py \
    --checkpoint checkpoints/shared_mlp_seed42.pth \
    --dataset-path /path/to/msp60k \
    --no-calibration
```

### Specify a custom thresholds file

```bash
python test.py \
    --checkpoint checkpoints/shared_mlp_seed42.pth \
    --thresholds checkpoints/shared_mlp_seed42_thresholds.json \
    --dataset-path /path/to/msp60k
```

---

## Per-Attribute Analysis

Generates detailed per-attribute CSV reports, diagnostic plots, and CLIP
baseline comparisons:

```bash
python scripts/analyze_attributes.py \
    --checkpoint checkpoints/shared_mlp_seed42.pth \
    --dataset-path /path/to/msp60k \
    --device cuda:0
```

Outputs are saved to `results/analysis/shared_mlp_seed42/`:

| File | Contents |
|------|----------|
| `per_attribute_metrics.csv` | F1, mAP, AUROC, threshold, failure type per attribute |
| `summary.json` | Overall, seen, unseen macro metrics |
| `clip_baseline.csv` | Trained model vs CLIP zero-shot mAP per attribute |
| `exclusive_violations.json` | Mutually exclusive attribute prediction errors |
| `plots/f1_per_attribute.png` | F1 bar chart (seen=blue, unseen=red) |
| `plots/pos_rate_vs_f1.png` | Class frequency vs F1 scatter |
| `plots/opt_threshold_vs_train_rate.png` | Calibration: τ vs train frequency |
| `plots/map_vs_auroc.png` | Ranking quality per attribute |
| `plots/f1_by_group.png` | F1 distribution by attribute group (boxplot) |
| `plots/trained_vs_clip_map.png` | Trained mAP vs CLIP patch-max mAP |

---

## Full Pipeline (Train + Calibrate + Analyse)

```bash
python scripts/run_ablation.py \
    --dataset-path /path/to/msp60k \
    --device cuda:0
```

This runs training, post-training calibration, and per-attribute analysis in
sequence, then appends a summary row to `results/runs.csv`.

To skip re-training and only re-run analysis on an existing checkpoint:

```bash
python scripts/run_ablation.py \
    --dataset-path /path/to/msp60k \
    --skip-train \
    --device cuda:0
```

---

## Results Summary

### Phase 1 Results (Baseline)
| Model | mAP | F1@0.3 | F1@calibrated τ | Seen F1 | Unseen F1 | Params |
|-------|-----|--------|-----------------|---------|-----------|--------|
| per_attr_mlp (old baseline) | 0.332 | 0.353 | 0.362 | 0.466 | 0.236 | 21.8M |
| shared_mlp (no pos_weight) | 0.402 | 0.292 | 0.302 | 0.369 | 0.212 | 5.3M |
| shared_mlp + pos_weight + calibration | 0.379 | 0.263 | 0.337 | 0.590 | 0.093 | 5.3M |

### Phase 2 Results (With GZSL Improvements)
**Target Performance** (after Phase 2 improvements):

| Metric | Phase 1 | Phase 2 Target |
|--------|---------|----------------|
| Overall F1 (calibrated) | 0.337 | **0.45+** |
| Seen F1 | 0.590 | **0.60+** |
| **Unseen F1** | **0.093** | **0.25+** |
| Unseen mAP | 0.224 | **0.35+** |
| Attributes with F1=0 | 14 | **<5** |

### Key Improvements in Phase 2:
1. **Semantic Alignment Loss**: Pulls visual features toward CLIP text embeddings for better generalization
2. **CLIP Pseudo-Labeling**: Provides supervision signal for unseen attributes during training
3. **Temperature Scaling**: Learnable per-attribute calibration to fix extreme probability outputs
4. **Label Smoothing**: Reduces overconfidence on seen attributes (0.1 smoothing)
5. **Unseen Threshold Transfer**: Uses CLIP embedding similarity to estimate thresholds for unseen attributes

### Key Findings:
- **Phase 1 Issue**: Massive seen/unseen gap (F1: 0.59 vs 0.09) indicated GZSL failure
- **Root Cause**: Model was losing CLIP's inherent zero-shot capability rather than enhancing it
- **Phase 2 Solution**: Multi-pronged approach addressing semantic alignment, unseen supervision, and calibration transfer
