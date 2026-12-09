"""Gauge Scale Encoder: r_lambda = [log lambda / log lambda_max, a_lambda] -> 128-d."""

from __future__ import annotations

import torch
from torch import nn

TOKEN_DIM = 128
HIDDEN_DIM = 64


class GaugeScaleEncoder(nn.Module):
    def __init__(self, token_dim: int = TOKEN_DIM, hidden_dim: int = HIDDEN_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, token_dim),
            nn.SiLU(),
        )

    def forward(self, gauge_scale_code: torch.Tensor) -> torch.Tensor:
        """`gauge_scale_code`: (B, 2) or (B,) -> (B, token_dim)."""
        code = gauge_scale_code
        if code.ndim == 1:
            code = torch.stack([code, torch.ones_like(code)], dim=-1)
        return self.net(code)
