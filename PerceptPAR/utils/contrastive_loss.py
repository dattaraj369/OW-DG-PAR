import torch
import torch.nn as nn
import torch.nn.functional as F


class AttributeContrastiveLoss(nn.Module):

    def __init__(
        self,
        temperature=0.1
    ):
        super().__init__()

        self.temperature = temperature

    def forward(
        self,
        features,
        labels
    ):
        """
        features: [B, K, D]
        labels:   [B, K]
        """

        B, K, D = features.shape

        # normalize
        features = F.normalize(
            features,
            dim=-1
        )

        total_loss = 0.0
        valid_attributes = 0

        # -----------------------------------------
        # Attribute-wise contrastive learning
        # -----------------------------------------
        for k in range(K):

            # [B, D]
            feat_k = features[:, k, :]

            # [B]
            label_k = labels[:, k]

            # skip if only one class present
            if (
                label_k.sum() == 0
                or
                label_k.sum() == B
            ):
                continue

            # similarity matrix
            sim = torch.matmul(
                feat_k,
                feat_k.T
            )

            sim = sim / self.temperature

            # numerical stabilization
            sim = sim - sim.max(
                dim=-1,
                keepdim=True
            )[0]

            exp_sim = torch.exp(sim)

            # positive mask
            pos_mask = (
                label_k.unsqueeze(0)
                ==
                label_k.unsqueeze(1)
            ).float()

            # remove self-pairs
            identity = torch.eye(
                B,
                device=features.device
            )

            pos_mask = pos_mask - identity

            # denominator
            denom = exp_sim.sum(dim=-1) + 1e-8

            # numerator
            numerator = (
                exp_sim * pos_mask
            ).sum(dim=-1)

            # avoid zero positives
            valid_mask = (
                pos_mask.sum(dim=-1) > 0
            ).float()

            loss_k = -torch.log(
                (numerator + 1e-8)
                /
                denom
            )

            loss_k = (
                loss_k * valid_mask
            ).sum()

            loss_k = loss_k / (
                valid_mask.sum() + 1e-8
            )

            total_loss += loss_k
            valid_attributes += 1

        if valid_attributes == 0:
            return torch.tensor(
                0.0,
                device=features.device
            )

        total_loss = total_loss / valid_attributes

        return total_loss