"""Multi-scale Polygon-FiLM modulation heads.

Every head maps the shared 128-d side token to `(gamma, beta)` with 2C outputs
and interpolates over the time axis to the length of that U-Net feature level.
All heads start at zero, so `h' = h` exactly at initialisation.
"""

from __future__ import annotations

from typing import Dict, Iterable, Mapping, Tuple

import torch
from torch import nn
from torch.nn import functional as F

TOKEN_DIM = 128

# name -> (channel count, feature length) at the hook point of the base U-Net
DEFAULT_FILM_SCALES: Mapping[str, Tuple[int, int]] = {
    "encoder1": (256, 180),
    "encoder2": (512, 90),
    "bottleneck": (1024, 45),
    "decoder1": (512, 90),
    "decoder2": (256, 180),
}


class PolygonFiLMHead(nn.Module):
    def __init__(self, channels: int, token_dim: int = TOKEN_DIM):
        super().__init__()
        self.channels = int(channels)
        self.proj = nn.Linear(token_dim, 2 * self.channels)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, side: torch.Tensor, length: int,
                gate: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """`side`: (B, N, D) -> gamma, beta of shape (B, C, length), both gated."""
        params = self.proj(side).transpose(1, 2)                       # (B, 2C, N)
        gamma, beta = params.split(self.channels, dim=1)
        if length != gamma.shape[-1]:
            gamma = F.interpolate(gamma, size=length, mode="linear", align_corners=True)
            beta = F.interpolate(beta, size=length, mode="linear", align_corners=True)
        gate = gate.to(gamma.dtype).view(-1, 1, 1)
        return gamma * gate, beta * gate


class PolygonFiLM(nn.Module):
    """A dictionary of per-scale heads plus the modulation operation."""

    def __init__(self, scales: Mapping[str, Tuple[int, int]] = DEFAULT_FILM_SCALES,
                 token_dim: int = TOKEN_DIM):
        super().__init__()
        self.scales: Dict[str, Tuple[int, int]] = {name: (int(c), int(t)) for name, (c, t) in scales.items()}
        self.heads = nn.ModuleDict({name: PolygonFiLMHead(c, token_dim) for name, (c, _) in self.scales.items()})

    def modulate(self, name: str, hidden: torch.Tensor, side: torch.Tensor,
                 gate: torch.Tensor) -> torch.Tensor:
        """hidden (B, C, T) -> (1 + gate * gamma) * hidden + gate * beta."""
        gamma, beta = self.heads[name](side, hidden.shape[-1], gate)
        if gamma.shape[1] != hidden.shape[1]:
            raise ValueError(f"{name}: head has {gamma.shape[1]} channels, feature has {hidden.shape[1]}")
        return (1.0 + gamma) * hidden + beta
