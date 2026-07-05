import torch
import torch.nn as nn
import torch.nn.functional as F


class AttributeGate(nn.Module):

    def __init__(
        self,
        dim,
        hidden_dim=256,
        dropout=0.1
    ):
        super().__init__()

        self.gate = nn.Sequential(

            nn.Linear(dim, hidden_dim),

            nn.ReLU(),

            nn.Dropout(dropout),

            nn.Linear(hidden_dim, dim),

            nn.Sigmoid()
        )

    def forward(self, Z):
        """
        Z: [B, K, D]
        """

        gates = self.gate(Z)

        Z = Z * gates

        return Z