#!/usr/bin/env python3
"""Local validation when MSP60K is unavailable."""

import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from configs.attributes import ATTRIBUTES
from models.interaction.cross_attention import CrossAttention
from models.simple_model import SimplePARModel
from utils.metrics import (
    compute_metrics,
    compute_per_attribute_metrics,
    fit_per_attribute_thresholds,
)
from utils.threshold_calibrator import ThresholdCalibrator


def test_model_forward():
    K = len(ATTRIBUTES)
    D = 512
    B, N = 4, 196
    attr_emb = torch.randn(K, D)
    patches  = torch.randn(B, N, D)

    interaction = CrossAttention(dim=D, temperature=0.07, topk=20)
    model = SimplePARModel(
        interaction_module=interaction,
        attr_embeddings=attr_emb,
    )
    alpha, uncertainty, H = model(patches, return_features=True)
    assert alpha.shape == (B, K, 2), f"alpha shape {alpha.shape}"
    assert uncertainty.shape == (B, K), f"uncertainty shape {uncertainty.shape}"
    assert H.shape == (B, K, D), f"H shape {H.shape}"
    print("  OK forward: shared_mlp")


def test_checkpoint_load():
    ckpt_path = os.path.join(ROOT, "checkpoints", "shared_mlp_seed42.pth")
    if not os.path.isfile(ckpt_path):
        print(f"  SKIP checkpoint load ({ckpt_path} missing)")
        return

    K = len(ATTRIBUTES)
    D = 512
    interaction = CrossAttention(dim=D, temperature=0.07, topk=20)
    model = SimplePARModel(
        interaction_module=interaction,
        attr_embeddings=torch.randn(K, D),
    )
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    patches = torch.randn(2, 196, D)
    alpha, _ = model(patches)
    assert alpha.shape == (2, K, 2)
    print(f"  OK checkpoint load: {os.path.basename(ckpt_path)}")


def test_metrics():
    scores = torch.rand(200, len(ATTRIBUTES))
    labels = (torch.rand(200, len(ATTRIBUTES)) > 0.7).float()

    m_prob  = compute_metrics(scores, labels, 0.3, score_type="prob")
    m_logit = compute_metrics(
        torch.logit(scores.clamp(1e-4, 1 - 1e-4)), labels, 0.3, score_type="logit"
    )

    per = compute_per_attribute_metrics(scores, labels, 0.3, score_type="prob")
    thresholds, _ = fit_per_attribute_thresholds(scores, labels, metric="f1", score_type="prob")

    assert per["f1"].shape == (len(ATTRIBUTES),)
    assert thresholds.shape == (len(ATTRIBUTES),)
    assert 0 <= m_prob["f1"] <= 1
    print("  OK metrics (prob vs logit paths)")


def test_threshold_calibrator(tmp_dir="/tmp"):
    K = len(ATTRIBUTES)
    probs  = np.random.rand(500, K).astype(np.float32)
    labels = (np.random.rand(500, K) > 0.7).astype(int)

    cal = ThresholdCalibrator(num_attributes=K, attr_names=ATTRIBUTES)
    cal.fit(probs, labels)
    preds = cal.predict(probs)
    assert preds.shape == (500, K)
    assert preds.dtype == int

    path = os.path.join(tmp_dir, "test_thresholds.json")
    cal.save(path)
    cal2 = ThresholdCalibrator.load(path)
    assert np.allclose(cal.thresholds, cal2.thresholds)
    print(f"  OK ThresholdCalibrator (fit / predict / save / load)")
    print(f"     {cal.summary()}")


def main():
    print("Smoke testing PerceptPAR pipeline...")
    test_metrics()
    test_model_forward()
    test_checkpoint_load()
    test_threshold_calibrator()
    print("\nAll smoke tests passed.")


if __name__ == "__main__":
    main()
