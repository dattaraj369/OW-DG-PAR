# import torch
# import torch.nn as nn
# import torch.nn.functional as F


# class CrossAttention(nn.Module):

#     def __init__(self, dim=512, temperature=0.07, topk=20):
#         super().__init__()

#         self.temperature = temperature
#         self.topk = topk

#         self.ffn1 = nn.Sequential(
#             nn.Linear(dim, 4 * dim),
#             nn.GELU(),
#             nn.Linear(4 * dim, dim)
#         )

#         self.ffn2 = nn.Sequential(
#             nn.Linear(dim, 4 * dim),
#             nn.GELU(),
#             nn.Linear(4 * dim, dim)
#         )

#         self.norm1 = nn.LayerNorm(dim)
#         self.norm2 = nn.LayerNorm(dim)
#         self.norm3 = nn.LayerNorm(dim)
#         self.norm4 = nn.LayerNorm(dim)
#         ## Added by Vaibhav for LEARNABLE CROSS-ATTENTION
#         self.q_proj = nn.Linear(dim, dim, bias=False)
#         self.k_proj = nn.Linear(dim, dim, bias=False)
#         self.v_proj = nn.Linear(dim, dim, bias=False)

#     def sparse_attention(self, queries, patches):

#         scores = torch.matmul(
#             queries,
#             patches.transpose(1, 2)
#         )

#         scores = scores / self.temperature

#         topk_vals, topk_idx = torch.topk(
#             scores,
#             k=min(self.topk, patches.shape[1]),
#             dim=-1
#         )

#         sparse_scores = torch.full_like(
#             scores,
#             -1e9
#         )

#         sparse_scores.scatter_(
#             -1,
#             topk_idx,
#             topk_vals
#         )

#         attention = F.softmax(
#             sparse_scores,
#             dim=-1
#         )

#         Z = torch.matmul(
#             attention,
#             patches
#         )

#         return Z

#     def forward(self, patches, attrs):

#         B, N, D = patches.shape
#         K = attrs.shape[0]

#         patches = F.normalize(patches, dim=-1)
#         attrs = F.normalize(attrs, dim=-1)

#         attrs = attrs.unsqueeze(0).expand(B, K, D)

#         # ---------------- Block 1 ----------------

#         Z = self.sparse_attention(attrs, patches)

#         attrs = self.norm1(attrs + Z)

#         ffn_out = self.ffn1(attrs)

#         attrs = self.norm2(attrs + ffn_out)

#         # ---------------- Block 2 ----------------

#         Z = self.sparse_attention(attrs, patches)

#         attrs = self.norm3(attrs + Z)

#         ffn_out = self.ffn2(attrs)

#         attrs = self.norm4(attrs + ffn_out)

#         return attrs


## Vaibhav's Try 

import torch
import torch.nn as nn
import torch.nn.functional as F

class CrossAttention(nn.Module):
    def __init__(self, dim=512, temperature=0.07, topk=20, use_sparse=True):
        super().__init__()
        self.temperature = temperature
        self.topk = topk
        self.use_sparse = use_sparse

        self.ffn1 = nn.Sequential(
            nn.Linear(dim, 4 * dim),
            nn.GELU(),
            nn.Linear(4 * dim, dim)
        )
        self.ffn2 = nn.Sequential(
            nn.Linear(dim, 4 * dim),
            nn.GELU(),
            nn.Linear(4 * dim, dim)
        )

        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.norm3 = nn.LayerNorm(dim)
        self.norm4 = nn.LayerNorm(dim)

        # Learnable Projections
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)

    def sparse_attention(self, queries, patches):
        # 1. Project to Q, K, V alignment spaces
        q = self.q_proj(queries)  # [B, K, D]
        k = self.k_proj(patches)  # [B, N, D]
        v = self.v_proj(patches)  # [B, N, D]

        # 2. Compute attention raw energy scores
        scores = torch.matmul(q, k.transpose(1, 2)) # [B, K, N]
        scores = scores / self.temperature

        if self.use_sparse:
            # 3. Isolate top-k active visual regions
            topk_vals, topk_idx = torch.topk(
                scores,
                k=min(self.topk, patches.shape[1]),
                dim=-1
            )
    
            # 4. Enforce sparsity mask over background noise
            sparse_scores = torch.full_like(scores, -1e9)
            sparse_scores.scatter_(-1, topk_idx, topk_vals)
    
            # 5. Convert to normalized probability mapping
            attention = F.softmax(sparse_scores, dim=-1)
        else:
            attention = F.softmax(scores, dim=-1)

        # 6. Contract over learnable values space
        Z = torch.matmul(attention, v)  # [B, K, D]
        return Z

    def forward(self, patches, attrs):
        B, N, D = patches.shape
        K = attrs.shape[0]

        patches = F.normalize(patches, dim=-1)
        attrs = F.normalize(attrs, dim=-1)
        attrs = attrs.unsqueeze(0).expand(B, K, D)

        # Block 1
        Z = self.sparse_attention(attrs, patches)
        attrs = self.norm1(attrs + Z)
        attrs = self.norm2(attrs + self.ffn1(attrs))

        # Block 2
        Z = self.sparse_attention(attrs, patches)
        attrs = self.norm3(attrs + Z)
        attrs = self.norm4(attrs + self.ffn2(attrs))

        return attrs