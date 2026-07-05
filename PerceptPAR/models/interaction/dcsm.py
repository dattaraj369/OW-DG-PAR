import torch
import torch.nn as nn
import torch.nn.functional as F


class DCSM(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, patches, attr_embeddings):
        """
        patches: [B, N, D]
        attr_embeddings: [K, D]

        returns:
            Z: [B, K, D]
        """

        B, N, D = patches.shape
        K = attr_embeddings.shape[0]

        # -------- Normalize (CLIP-style) --------
        patches = F.normalize(patches, dim=-1)        # [B, N, D]
        attrs = F.normalize(attr_embeddings, dim=-1)  # [K, D]

        # -------- Expand attributes --------
        attrs = attrs.unsqueeze(0).expand(B, K, D)    # [B, K, D]

        # -------- Dense similarity map --------
        # S = A F^T → [B, K, N]
        S = torch.matmul(attrs, patches.transpose(1, 2))  # [B, K, N]

        # -------- Aggregate without softmax --------
        Z = torch.matmul(S, patches)  # [B, K, D]

        return Z