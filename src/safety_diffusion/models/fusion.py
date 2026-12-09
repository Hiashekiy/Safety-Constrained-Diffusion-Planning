"""Polygon Condition Fusion: concat[E_P, e_lambda] -> E_side of 128-d per point."""

from __future__ import annotations

import torch
from torch import nn

TOKEN_DIM = 128


class PolygonConditionFusion(nn.Module):
    def __init__(self, token_dim: int = TOKEN_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * token_dim, token_dim),
            nn.SiLU(),
            nn.Linear(token_dim, token_dim),
            nn.SiLU(),
        )

    def forward(self, polygon_features: torch.Tensor, gauge_token: torch.Tensor,
                length: int) -> torch.Tensor:
        """Broadcast the Gauge token over the 180 points and fuse."""
        gauge = gauge_token.unsqueeze(1).expand(-1, length, -1)
        return self.net(torch.cat([polygon_features, gauge], dim=-1))
