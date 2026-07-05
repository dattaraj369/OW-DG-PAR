"""
Automated per-attribute threshold calibration for PerceptPAR.

After training the shared_mlp model, EDL probabilities are systematically
lower than 0.3 for many attributes (especially rare ones).  This module
fits an optimal F1-maximising threshold per attribute on a held-out
validation set and serialises those thresholds to JSON so that test.py
and analyze_attributes.py can load and apply them without retraining.

Usage
-----
Fitting (called automatically at end of train.py):

    calibrator = ThresholdCalibrator(num_attributes=57)
    calibrator.fit(val_probs, val_labels)          # np.ndarray [N, K]
    calibrator.save("checkpoints/thresholds_shared_mlp_seed42.json")

Inference (called in test.py):

    calibrator = ThresholdCalibrator.load("checkpoints/thresholds_shared_mlp_seed42.json")
    binary_preds = calibrator.predict(test_probs)  # np.ndarray [N, K] int
"""

from __future__ import annotations

import json
import os
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score


class TemperatureScaler(nn.Module):
    """Learnable per-attribute temperature scaling for probability outputs."""
    def __init__(self, num_attributes: int):
        super().__init__()
        self.temperature = nn.Parameter(torch.ones(num_attributes))
    
    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        # Prevent temperature from getting too close to 0
        return logits / self.temperature.clamp(min=0.1)


class ThresholdCalibrator:
    """Per-attribute threshold calibration via F1-maximising grid search."""

    DEFAULT_SEARCH_RANGE: Tuple[float, float] = (0.05, 0.95)
    DEFAULT_STEP: float = 0.05

    def __init__(self, num_attributes: int, attr_names: Optional[list] = None):
        self.num_attributes = num_attributes
        self.attr_names = attr_names
        self.thresholds = np.full(num_attributes, 0.5)
        self.best_scores: Optional[np.ndarray] = None

    # ------------------------------------------------------------------
    # Fitting & Transfer
    # ------------------------------------------------------------------

    def fit(
        self,
        probs: np.ndarray,
        labels: np.ndarray,
        metric: str = "f1",
        search_range: Tuple[float, float] = DEFAULT_SEARCH_RANGE,
        step: float = DEFAULT_STEP,
    ) -> "ThresholdCalibrator":
        """
        Fit one threshold per attribute by maximising `metric` on the
        provided (probs, labels) split.

        Parameters
        ----------
        probs   : float ndarray of shape [N, K], probabilities in [0, 1]
        labels  : int   ndarray of shape [N, K], binary ground-truth
        metric  : currently only "f1" is supported
        search_range : (lo, hi) inclusive range for τ grid
        step    : grid resolution
        """
        if metric != "f1":
            raise NotImplementedError("Only metric='f1' is currently supported.")

        K = probs.shape[1]
        best_scores = np.zeros(K)
        taus = np.arange(search_range[0], search_range[1] + step * 0.5, step)

        for k in range(K):
            best_tau, best_f1 = 0.5, 0.0
            for tau in taus:
                preds = (probs[:, k] > tau).astype(int)
                score = f1_score(labels[:, k], preds, zero_division=0)
                if score > best_f1:
                    best_f1 = score
                    best_tau = tau
            self.thresholds[k] = float(best_tau)
            best_scores[k] = float(best_f1)

        self.best_scores = best_scores
        return self

    def transfer_unseen_thresholds(
        self,
        seen_indices: list[int],
        unseen_indices: list[int],
        attr_embeddings: np.ndarray,
        temperature: float = 0.1,
    ) -> "ThresholdCalibrator":
        """
        Estimate unseen thresholds from semantically similar seen attributes
        using CLIP embedding cosine similarity.
        """
        seen_emb = attr_embeddings[seen_indices]    # [S, D]
        unseen_emb = attr_embeddings[unseen_indices]  # [U, D]
        
        # Normalize embeddings
        seen_norm = seen_emb / (np.linalg.norm(seen_emb, axis=1, keepdims=True) + 1e-8)
        unseen_norm = unseen_emb / (np.linalg.norm(unseen_emb, axis=1, keepdims=True) + 1e-8)
        
        # Cosine similarity: [U, S]
        sim = unseen_norm @ seen_norm.T
        
        # Softmax over seen attributes to get weights
        # Subtract max for numerical stability
        sim_scaled = sim / temperature
        sim_scaled -= sim_scaled.max(axis=1, keepdims=True)
        exp_sim = np.exp(sim_scaled)
        weights = exp_sim / exp_sim.sum(axis=1, keepdims=True)  # [U, S]
        
        # Weighted average of seen thresholds
        seen_thresholds = self.thresholds[seen_indices]  # [S]
        unseen_thresholds = weights @ seen_thresholds    # [U]
        
        # Assign transferred thresholds
        for i, unseen_idx in enumerate(unseen_indices):
            self.thresholds[unseen_idx] = unseen_thresholds[i]
            
        return self

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def predict(self, probs: np.ndarray) -> np.ndarray:
        """
        Apply per-attribute thresholds to produce binary predictions.

        Parameters
        ----------
        probs : float ndarray [N, K]

        Returns
        -------
        preds : int ndarray [N, K]
        """
        return (probs > self.thresholds).astype(int)

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        """Persist thresholds (and optional metadata) to a JSON file."""
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        payload: dict = {
            "num_attributes": self.num_attributes,
            "thresholds": self.thresholds.tolist(),
        }
        if self.attr_names is not None:
            payload["attr_names"] = self.attr_names
        if self.best_scores is not None:
            payload["best_f1_scores"] = self.best_scores.tolist()
        with open(path, "w") as f:
            json.dump(payload, f, indent=2)

    @classmethod
    def load(cls, path: str) -> "ThresholdCalibrator":
        """Load a previously saved ThresholdCalibrator from JSON."""
        with open(path) as f:
            payload = json.load(f)
        obj = cls(
            num_attributes=payload["num_attributes"],
            attr_names=payload.get("attr_names"),
        )
        obj.thresholds = np.array(payload["thresholds"])
        if "best_f1_scores" in payload:
            obj.best_scores = np.array(payload["best_f1_scores"])
        return obj

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    def summary(self) -> str:
        """Return a human-readable summary of the fitted thresholds."""
        lines = [f"ThresholdCalibrator ({self.num_attributes} attributes)"]
        taus = self.thresholds
        lines.append(f"  τ min / mean / max : {taus.min():.3f} / {taus.mean():.3f} / {taus.max():.3f}")
        if self.best_scores is not None:
            s = self.best_scores
            lines.append(f"  F1 min / mean / max: {s.min():.3f} / {s.mean():.3f} / {s.max():.3f}")
            lines.append(f"  Attributes with F1=0: {(s == 0).sum()}")
        dist = {
            "τ<0.1": int((taus < 0.1).sum()),
            "0.1≤τ<0.3": int(((taus >= 0.1) & (taus < 0.3)).sum()),
            "0.3≤τ<0.5": int(((taus >= 0.3) & (taus < 0.5)).sum()),
            "τ≥0.5": int((taus >= 0.5).sum()),
        }
        lines.append("  Threshold distribution: " + ", ".join(f"{k}:{v}" for k, v in dist.items()))
        return "\n".join(lines)
