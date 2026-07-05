import torch
import torch.nn as nn
import torch.nn.functional as F

from models.gcn.gcn_layer import SemanticGCN


def _build_evidence_mlp(in_dim, hidden=(256, 128)):
    layers = []
    prev = in_dim
    for h in hidden:
        layers.extend([
            nn.Linear(prev, h),
            nn.GELU(),
            nn.Dropout(0.1),
        ])
        prev = h
    layers.append(nn.Linear(prev, 2))
    return nn.Sequential(*layers)


class SimplePARModel(nn.Module):
    """
    Shared-MLP evidential PAR model.

    A single 3-layer MLP is shared across all K attributes.  This yields
    better feature-level generalisation (higher mAP, smaller seen/unseen gap)
    than per-attribute heads.  Calibration is handled externally by
    ThresholdCalibrator rather than baking per-attribute biases into the
    architecture.
    """

    def __init__(
        self,
        interaction_module,
        attr_embeddings,
        hybrid_lambda=0.5,
    ):
        super().__init__()

        self.register_buffer("attr_embeddings", attr_embeddings.float())

        D = attr_embeddings.shape[1]
        fusion_dim = 2 * D

        self.interaction = interaction_module
        self.refine = nn.Linear(D, D)

        self.gcn = SemanticGCN(
            attr_embeddings=self.attr_embeddings,
            num_layers=2,
            temperature=0.07,
            topk=3,
            hybrid_lambda=hybrid_lambda,
        )

        self.evidence_head = _build_evidence_mlp(fusion_dim)

    def forward(self, patches, return_features=False):
        attr_queries = F.normalize(self.attr_embeddings, dim=-1)

        Z = self.interaction(patches, attr_queries)
        Z = self.refine(Z)
        H = self.gcn(Z)

        A = self.attr_embeddings.unsqueeze(0).expand(H.size(0), -1, -1)
        semantic_feature = H * A

        fusion = torch.cat([H, semantic_feature], dim=-1)

        logits = self.evidence_head(fusion)
        evidence = F.softplus(logits)
        alpha = evidence + 1.0
        uncertainty = 2.0 / alpha.sum(dim=-1)

        if return_features:
            return alpha, uncertainty, H

        return alpha, uncertainty
