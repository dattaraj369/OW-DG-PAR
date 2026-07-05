import torch
import torch.nn as nn
import torch.nn.functional as F


class PrototypeSynthesizer(nn.Module):
    """
    Stable residual prototype synthesis.
    """

    def __init__(
        self,
        attr_embeddings,
        seen_classes,
        unseen_classes,
        temperature=2.0,
        alpha=0.1,
        # margin=0.2
    ):
        super().__init__()

        self.temperature = temperature
        self.alpha = alpha
        # self.margin = margin

        self.seen_classes = seen_classes
        self.unseen_classes = unseen_classes

        # ------------------------------------------------
        # Trainable full prototype matrix
        # ------------------------------------------------
        attr_embeddings = F.normalize(
            attr_embeddings.float(),
            dim=-1,
            eps=1e-6
        )

        self.num_prototypes = 4

        proto = attr_embeddings.unsqueeze(1).repeat(
            1,
            self.num_prototypes,
            1
        )

        proto = proto + 0.01 * torch.randn_like(proto)

        self.prototypes = nn.Parameter(proto)

    def forward(self):

        # ------------------------------------------------
        # Normalize prototypes
        # ------------------------------------------------
        prototypes = F.normalize(
            self.prototypes,
            dim=-1,
            eps=1e-6
        )

        # [Ks, D]
        P_seen = prototypes[self.seen_classes]

        # [Ku, D]
        P_unseen = prototypes[self.unseen_classes]

        Ks, M, D = P_seen.shape
        Ku = P_unseen.shape[0]

        P_seen_flat = P_seen.reshape(Ks * M, D)
        P_unseen_flat = P_unseen.reshape(Ku * M, D)

        # ------------------------------------------------
        # DETACHED semantic similarity graph
        # Stable graph computation
        # ------------------------------------------------
        similarity = torch.msimilarity = torch.matmul(
            P_unseen_flat.detach(),
            P_seen_flat.detach().T
        )

        # ------------------------------------------------
        # Temperature smoothing
        # ------------------------------------------------
        similarity = similarity / self.temperature

        # numerical stabilization
        similarity = similarity - similarity.max(
            dim=-1,
            keepdim=True
        )[0]

        # [Ku, Ks]
        weights = F.softmax(
            similarity,
            dim=-1
        )

        # ------------------------------------------------
        # Synthesized unseen prototypes
        # IMPORTANT:
        # gradients still flow into P_seen
        # ------------------------------------------------
        synthesized_unseen = torch.matmul(
            weights,
            P_seen_flat
        )

        synthesized_unseen = synthesized_unseen.reshape(Ku, M, D)

        synthesized_unseen = F.normalize(
            synthesized_unseen,
            dim=-1,
            eps=1e-6
        )

        # ------------------------------------------------
        # Residual synthesis
        # Stable refinement
        # ------------------------------------------------
        # projection onto original unseen direction
        proj = (
            (synthesized_unseen * P_unseen)
            .sum(dim=-1, keepdim=True)
            * P_unseen
        )

        # orthogonal semantic component
        orthogonal_component = (
            synthesized_unseen - proj
        )

        orthogonal_component = F.normalize(
            orthogonal_component,
            dim=-1,
            eps=1e-6
        )

        # residual update
        refined_unseen = (
            P_unseen
            +
            self.alpha * orthogonal_component
        )

        refined_unseen = F.normalize(
            refined_unseen,
            dim=-1,
            eps=1e-6
        )

        # # ------------------------------------------------
        # # Mild separation regularization
        # # ------------------------------------------------
        # sep_similarity = torch.matmul(
        #     refined_unseen,
        #     P_seen.T
        # )

        # sep_loss = F.relu(
        #     sep_similarity - self.margin
        # ).mean()

        # ------------------------------------------------
        # Rebuild full prototype matrix
        # ------------------------------------------------
        full_prototypes = prototypes.clone()

        full_prototypes[self.unseen_classes] = refined_unseen

        full_prototypes = F.normalize(
            full_prototypes,
            dim=-1,
            eps=1e-6
        )

        return full_prototypes.float()