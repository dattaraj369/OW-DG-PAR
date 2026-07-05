# import torch
# import torch.nn as nn
# import torch.nn.functional as F


# class GCNLayer(nn.Module):
#     def __init__(self, dim):
#         super().__init__()

#         self.linear = nn.Linear(dim, dim)
#         self.norm = nn.LayerNorm(dim)

#     def forward(self, H, A):
#         """
#         H: [B, K, D]
#         A: [K, K]
#         """

#         # message passing
#         H_msg = torch.matmul(A, H)

#         # transform
#         H_new = self.linear(H_msg)

#         # residual + norm
#         H = self.norm(H + H_new)

#         return F.relu(H)


# class SemanticGCN(nn.Module):
#     def __init__(
#         self,
#         attr_embeddings,
#         num_layers=6,
#         temperature=0.07,
#         topk=10
#     ):
#         super().__init__()

#         D = attr_embeddings.shape[1]

#         self.layers = nn.ModuleList([
#             GCNLayer(D) for _ in range(num_layers)
#         ])

#         # --------------------------------------------------
#         # Build semantic adjacency from CLIP text embeddings
#         # --------------------------------------------------

#         with torch.no_grad():

#             A = F.normalize(attr_embeddings.float(), dim=-1)

#             # cosine similarity
#             G = torch.matmul(A, A.t())  # [K, K]

#             # temperature sharpening
#             G = G / temperature

#             # keep only top-k neighbors
#             if topk is not None:

#                 vals, idx = torch.topk(G, k=topk, dim=-1)

#                 mask = torch.zeros_like(G)
#                 mask.scatter_(1, idx, 1.0)

#                 G = G * mask

#             # normalize
#             G = F.softmax(G, dim=-1)

#         # fixed semantic graph
#         self.register_buffer("A", G)

#     def forward(self, H):
#         """
#         H: [B, K, D]
#         """

#         for layer in self.layers:
#             H = layer(H, self.A)

#         return H


# ##EARLIER GCN(WITHOUT SEMANTICS)
# # import torch
# # import torch.nn as nn
# # import torch.nn.functional as F


# # class GCNLayer(nn.Module):
# #     def __init__(self, dim, dropout=0.1):
# #         super().__init__()
# #         self.linear = nn.Linear(dim, dim)
# #         self.norm = nn.LayerNorm(dim)
# #         self.dropout = nn.Dropout(dropout)

# #     def forward(self, H, A):
# #         H_msg = torch.matmul(A, H)          # message passing
# #         H_msg = self.linear(H_msg)          # transform
# #         H_msg = self.dropout(H_msg)
# #         return self.norm(H_msg)


# # class AttributeGCN(nn.Module):
# #     def __init__(self, dim, num_layers=3, dropout=0.1):
# #         super().__init__()

# #         self.layers = nn.ModuleList([
# #             GCNLayer(dim, dropout) for _ in range(num_layers)
# #         ])

# #     def forward(self, Z):
# #         """
# #         Z: [B, K, D]
# #         """

# #         # -------- adjacency --------
# #         A = torch.matmul(Z, Z.transpose(1, 2)) / (Z.shape[-1] ** 0.5)
# #         A = F.softmax(A, dim=-1)

# #         H = Z

# #         for layer in self.layers:
# #             H_new = layer(H, A)
# #             H = F.relu(H + H_new)   # residual

# #         return H

## Vaibhav's Try

import torch
import torch.nn as nn
import torch.nn.functional as F

class GCNLayer(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.linear = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, H, A):
        """
        H: [B, K, D]
        A: [B, K, K] or [K, K] - Supports both batched and static adjacency
        """
        # Message passing handles both batched [B,K,K] x [B,K,D] or static [K,K] x [B,K,D]
        H_msg = torch.matmul(A, H)

        # Transform
        H_new = self.linear(H_msg)

        # Residual + Norm
        H = self.norm(H + H_new)

        return F.relu(H)


class SemanticGCN(nn.Module):
    def __init__(
        self,
        attr_embeddings,
        num_layers=3,        # Reduced from 6 to 3 to prevent over-smoothing in deep GCNs
        temperature=0.07,
        topk=10,
        hybrid_lambda=0.5    # Controls balance: 0.0 = fully dynamic, 1.0 = fully static
    ):
        super().__init__()
        D = attr_embeddings.shape[1]
        self.hybrid_lambda = hybrid_lambda

        self.layers = nn.ModuleList([
            GCNLayer(D) for _ in range(num_layers)
        ])

        # --------------------------------------------------
        # Build prior static semantic graph from CLIP embeddings
        # --------------------------------------------------
        with torch.no_grad():
            norm_emb = F.normalize(attr_embeddings.float(), dim=-1)
            G = torch.matmul(norm_emb, norm_emb.t())  # [K, K]
            G = G / temperature

            if topk is not None:
                vals, idx = torch.topk(G, k=topk, dim=-1)
                mask = torch.zeros_like(G)
                mask.scatter_(1, idx, 1.0)
                G = G * mask

            G = F.softmax(G, dim=-1)

        # Store as a fixed structural prior matrix
        self.register_buffer("A_static", G)

    def forward(self, H):
        """
        H: [B, K, D] - Continuous hidden states from Learnable Cross-Attention
        """
        B, K, D = H.shape

        # 1. Compute Dynamic Batch-Aware Adjacency matrix
        # This allows features to cross-pollinate regardless of the original split
        A_dynamic = torch.matmul(H, H.transpose(1, 2)) / (D ** 0.5)
        A_dynamic = F.softmax(A_dynamic, dim=-1)  # [B, K, K]

        # 2. Fuse Static Text Prior and Dynamic Visual Context
        # unsqueeze(0) expands A_static from [K, K] to [1, K, K] for broadcasting
        A_hybrid = (self.hybrid_lambda * self.A_static.unsqueeze(0)) + ((1.0 - self.hybrid_lambda) * A_dynamic)

        # 3. Message passing through sequential layers
        for layer in self.layers:
            H = layer(H, A_hybrid)

        return H