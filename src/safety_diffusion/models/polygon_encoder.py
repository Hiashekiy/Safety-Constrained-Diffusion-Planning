"""Polygon Encoder: per-region edge features to one 128-d token.

Edge feature of halfspace j of region i is `[a_x, a_y, d]` with `d = b - a . c`.
The centre is a separate input, so translation stays explicit. Masked mean and
masked max over edges keep the padding rectangular without leaking zeros.
"""

from __future__ import annotations

import torch
from torch import nn

EDGE_DIM = 3
TOKEN_DIM = 128
HIDDEN_DIM = 64


def region_token_inputs(A: torch.Tensor, bias: torch.Tensor, centre: torch.Tensor,
                        mask: torch.Tensor) -> torch.Tensor:
    """Edge features (B, N, M, 3); expects halfspaces already in the unit box.

    `d = b - a . c` is used as it stands: `to_unit_box()` has already divided
    the metre distance by the map half width (s = 5 m), so `d` here is
    `d_m / s` and must not be scaled a second time. Training and inference both
    feed unit-box geometry.
    """
    d = bias - (A * centre.unsqueeze(-2)).sum(dim=-1)                 # (B, N, M)
    edges = torch.stack([A[..., 0], A[..., 1], d], dim=-1)
    return torch.where(mask.unsqueeze(-1), edges, torch.zeros_like(edges))


class PolygonEncoder(nn.Module):
    """Shared edge MLP plus masked mean/max aggregation, 128-d per trajectory point."""

    def __init__(self, edge_dim: int = EDGE_DIM, hidden_dim: int = HIDDEN_DIM,
                 token_dim: int = TOKEN_DIM):
        super().__init__()
        self.token_dim = int(token_dim)
        self.edge_mlp = nn.Sequential(
            nn.Linear(edge_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, token_dim),
            nn.SiLU(),
        )
        self.final_mlp = nn.Sequential(
            nn.Linear(2 * token_dim + 2, token_dim),
            nn.SiLU(),
            nn.Linear(token_dim, token_dim),
            nn.SiLU(),
        )

    def forward(self, A: torch.Tensor, bias: torch.Tensor, centre: torch.Tensor,
                mask: torch.Tensor) -> torch.Tensor:
        """Returns E_P of shape (B, N, token_dim)."""
        mask = mask.bool()
        edges = region_token_inputs(A, bias, centre, mask)             # (B, N, M, 3)
        embedded = self.edge_mlp(edges)                                # (B, N, M, D)

        weights = mask.unsqueeze(-1).to(embedded.dtype)
        count = weights.sum(dim=-2).clamp_min(1.0)
        mean = (embedded * weights).sum(dim=-2) / count
        masked = embedded.masked_fill(~mask.unsqueeze(-1), -1e9)
        maximum = masked.max(dim=-2).values
        return self.final_mlp(torch.cat([mean, maximum, centre], dim=-1))
