import torch
import torch.nn as nn
import torch.nn.functional as F


class EvidentialLoss(nn.Module):
    """
    Evidential deep-learning loss for binary attribute classification.

    Parameters
    ----------
    kl_weight  : scalar weight on the KL regularisation term
    pos_weight : optional [K] tensor of per-attribute positive-class weights.
                 Values > 1 increase the penalty for missing a positive
                 example on that attribute (useful for rare attributes).
                 Computed from training-set frequencies as
                 (1 - pos_rate) / pos_rate and clamped to [1, max_pos_weight].
    """

    def __init__(self, kl_weight: float = 0.01, pos_weight=None, align_weight: float = 0.5, pseudo_weight: float = 0.1, label_smoothing: float = 0.0, use_asymmetric_loss: bool = True, gamma_pos: float = 1.0, gamma_neg: float = 4.0):
        super().__init__()
        self.kl_weight = kl_weight
        self.align_weight = align_weight
        self.pseudo_weight = pseudo_weight
        self.label_smoothing = label_smoothing
        self.use_asymmetric_loss = use_asymmetric_loss
        self.gamma_pos = gamma_pos
        self.gamma_neg = gamma_neg
        
        # Disable pos_weight by default when asymmetric loss is enabled
        if use_asymmetric_loss:
            self.pos_weight = None
        else:
            # Registered as a buffer so it moves with .to(device) automatically.
            if pos_weight is not None:
                self.register_buffer("pos_weight", pos_weight.float())
            else:
                self.pos_weight = None

    def forward(self, alpha, targets, seen_mask, epoch, max_epochs, align_logits=None, clip_probs=None, unseen_mask=None):
        """
        Parameters
        ----------
        alpha        : [B, K, 2]  Dirichlet parameters (already softplus'd + 1)
        targets      : [B, K]     binary labels {0, 1}
        seen_mask    : [K]        1 for seen attributes, 0 for unseen
        epoch        : int        current epoch (0-indexed) for KL annealing
        max_epochs   : int        total training epochs
        align_logits : [B, K]     optional contrastive logits for semantic alignment loss
        clip_probs   : [B, K]     optional CLIP zero-shot predictions for pseudo-labeling
        unseen_mask  : [K]        optional mask for unseen attributes (1 for unseen, 0 for seen)
        """

        B, K, _ = alpha.shape

        # ----------------------------------------
        # One-hot labels with label smoothing
        # ----------------------------------------
        # apply label smoothing only to the seen classes (valid targets)
        targets_onehot = F.one_hot(targets.long(), num_classes=2).float()
        if self.label_smoothing > 0:
            targets_onehot = targets_onehot * (1 - self.label_smoothing) + 0.5 * self.label_smoothing

        # ----------------------------------------
        # Expected probabilities
        # ----------------------------------------
        S = alpha.sum(dim=-1, keepdim=True)
        probs = alpha / S

        # ----------------------------------------
        # Data loss: Asymmetric or Standard Evidential
        # ----------------------------------------
        if self.use_asymmetric_loss:
            # Asymmetric evidential loss (down-weights easy negatives)
            eps = 1e-7
            p_pos = (alpha[..., 1] / alpha.sum(dim=-1)).clamp(eps, 1 - eps)  # [B, K]
            y = targets.float()
            
            pos_loss = -y * ((1 - p_pos) ** self.gamma_pos) * torch.log(p_pos)
            neg_loss = -(1 - y) * (p_pos ** self.gamma_neg) * torch.log(1 - p_pos)
            data_loss = pos_loss + neg_loss  # [B, K]
        else:
            # Standard evidential MSE + variance loss
            mse = (targets_onehot - probs).pow(2)
            var = alpha * (S - alpha)
            var = var / (S * S * (S + 1))
            data_loss = (mse + var).sum(dim=-1)   # [B, K]
            
            # Per-attribute positive weighting (only for standard loss)
            if self.pos_weight is not None:
                weight = torch.where(
                    targets == 1,
                    self.pos_weight.unsqueeze(0).expand(B, -1),
                    torch.ones(B, K, device=alpha.device),
                )
                data_loss = data_loss * weight

        # ----------------------------------------
        # KL Regularisation
        # ----------------------------------------
        alpha_tilde = (alpha - 1) * (1 - targets_onehot) + 1

        beta = torch.ones_like(alpha_tilde)

        S_alpha = alpha_tilde.sum(dim=-1, keepdim=True)
        S_beta = beta.sum(dim=-1, keepdim=True)

        lnB_alpha = (
            torch.lgamma(S_alpha.squeeze(-1))
            - torch.lgamma(alpha_tilde).sum(dim=-1)
        )

        lnB_beta = (
            torch.lgamma(S_beta.squeeze(-1))
            - torch.lgamma(beta).sum(dim=-1)
        )

        dg0 = torch.digamma(S_alpha)
        dg1 = torch.digamma(alpha_tilde)

        kl = (
            ((alpha_tilde - beta) * (dg1 - dg0)).sum(dim=-1)
            + lnB_alpha
            - lnB_beta
        )

        # ----------------------------------------
        # KL Annealing
        # ----------------------------------------
        annealing_coef = min(1.0, epoch / (max_epochs * 0.3))

        loss = data_loss + annealing_coef * self.kl_weight * kl

        # ----------------------------------------
        # Seen-only supervision for Evidential loss
        # ----------------------------------------
        loss = loss * seen_mask.unsqueeze(0)

        loss = loss.sum() / (seen_mask.sum() * B + 1e-8)

        # ----------------------------------------
        # Semantic Alignment Loss
        # ----------------------------------------
        align_loss_val = torch.tensor(0.0, device=loss.device)
        if align_logits is not None:
            # Contrastive loss using BCE on cosine similarities
            # Only applied to seen attributes (targets must be valid)
            valid_mask = seen_mask.unsqueeze(0).expand(B, -1)
            # Make valid_mask same shape as align_logits
            valid_mask = valid_mask.float()
            bce_loss = F.binary_cross_entropy_with_logits(align_logits, targets.float(), reduction='none')
            bce_loss = bce_loss * valid_mask
            align_loss_val = bce_loss.sum() / (valid_mask.sum() + 1e-8)
            loss = loss + self.align_weight * align_loss_val

        # ----------------------------------------
        # Pseudo-label Regularization (Uncertainty-Guided)
        # ----------------------------------------
        pseudo_loss_val = torch.tensor(0.0, device=loss.device)
        if clip_probs is not None and unseen_mask is not None:
            # MSE between model probs and CLIP probs for unseen attributes
            model_probs = probs[..., 1] # Probability of positive class
            unseen_expanded = unseen_mask.unsqueeze(0).expand(B, -1)
            unseen_expanded = unseen_expanded.float()
            
            # Compute evidential uncertainty for adaptive weighting
            S = alpha.sum(dim=-1)                        # [B, K]
            uncertainty = 2.0 / (S + 1e-8)               # [B, K]
            pseudo_weight = (1.0 - uncertainty).clamp(0.0, 1.0).detach()
            
            # Apply MSE with uncertainty-guided weighting on unseen attributes
            mse_pseudo = (model_probs - clip_probs.detach()).pow(2)
            weighted_mse = mse_pseudo * pseudo_weight * unseen_expanded
            pseudo_loss_val = weighted_mse.sum() / ((pseudo_weight * unseen_expanded).sum() + 1e-8)
            loss = loss + self.pseudo_weight * pseudo_loss_val

        return (
            loss,
            data_loss.mean().detach(),
            kl.mean().detach(),
            annealing_coef,
            align_loss_val.detach(),
            pseudo_loss_val.detach(),
        )
