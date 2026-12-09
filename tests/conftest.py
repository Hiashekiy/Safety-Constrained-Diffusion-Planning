"""Shared fixtures and synthetic stand-ins for the safety_diffusion tests."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from safety_diffusion.models import GaugeDiPPERPolicy  # noqa: E402

FAKE_SCALES = {
    "encoder1": (4, 180),
    "encoder2": (8, 180),
    "bottleneck": (16, 180),
    "decoder1": (8, 180),
    "decoder2": (2, 180),
}


class FakeUNet(nn.Module):
    """1-D stand-in exposing the submodule paths Polygon-FiLM hooks into."""

    def __init__(self) -> None:
        super().__init__()
        self.down_modules = nn.ModuleList([
            nn.Sequential(nn.Identity(), nn.Conv1d(2, 4, 1)),
            nn.Sequential(nn.Identity(), nn.Conv1d(4, 8, 1)),
            nn.Sequential(nn.Identity(), nn.Conv1d(8, 16, 1)),
        ])
        self.up_modules = nn.ModuleList([
            nn.Sequential(nn.Identity(), nn.Identity(), nn.Conv1d(16, 8, 1)),
            nn.Sequential(nn.Identity(), nn.Identity(), nn.Conv1d(8, 2, 1)),
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.transpose(1, 2)
        for module in self.down_modules:
            h = module(h)
        for module in self.up_modules:
            h = module(h)
        return h.transpose(1, 2)


class FakeBasePolicy(nn.Module):
    """Same call surface as dipper.DiPPERPolicy, small enough for unit tests."""

    def __init__(self) -> None:
        super().__init__()
        self.noise_pred_net = FakeUNet()
        self.timestep_scale = nn.Parameter(torch.ones(1))

    def encode_obs(self, image: torch.Tensor, start: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
        return torch.cat([start, goal], dim=-1)

    def predict_noise(self, noisy_action: torch.Tensor, timestep, obs_cond: torch.Tensor) -> torch.Tensor:
        return self.noise_pred_net(noisy_action) * self.timestep_scale


def square_regions(batch: int, length: int, start: np.ndarray, goal: np.ndarray,
                   half_width) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Axis-aligned square regions centred on the straight line start -> goal."""
    start = np.asarray(start, dtype=np.float64).reshape(batch, 2)
    goal = np.asarray(goal, dtype=np.float64).reshape(batch, 2)
    u = np.linspace(0.0, 1.0, length)[None, :, None]
    centre = start[:, None, :] * (1.0 - u) + goal[:, None, :] * u
    normals = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
    A = np.tile(normals, (batch, length, 1, 1))
    offsets = np.broadcast_to(np.asarray(half_width, dtype=np.float64), (batch, length, 1))
    bias = np.einsum("bnmk,bnk->bnm", A, centre) + offsets
    mask = np.ones((batch, length, 4), dtype=bool)
    return A, bias, centre, mask


@pytest.fixture()
def fake_policy() -> GaugeDiPPERPolicy:
    policy = GaugeDiPPERPolicy(FakeBasePolicy(), scales=FAKE_SCALES)
    policy.eval()
    return policy
