"""Gauge-conditioned DiPPeR policy: the frozen base U-Net plus a Polygon-FiLM side branch.

The base network keeps its layers, ordering, channels, residual paths and its
map / start-goal / timestep conditioning. The only addition is a per-scale
modulation applied to existing feature tensors through forward hooks, gated by
`m_P(n)` and zero-initialised, so a freshly constructed policy reproduces the
base output bit for bit.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Dict, Mapping, Optional, Tuple

import torch
from torch import nn

from .film import DEFAULT_FILM_SCALES, PolygonFiLM
from .fusion import PolygonConditionFusion
from .gauge_encoder import GaugeScaleEncoder
from .polygon_encoder import PolygonEncoder

FILM_HOOK_PATHS: Mapping[str, str] = {
    "encoder1": "noise_pred_net.down_modules.0.1",
    "encoder2": "noise_pred_net.down_modules.1.1",
    "bottleneck": "noise_pred_net.down_modules.2.1",
    "decoder1": "noise_pred_net.up_modules.0.2",
    "decoder2": "noise_pred_net.up_modules.1.2",
}

SIDE_DIM = 128


def _check_lambda_max(value) -> float:
    """lambda_max must be a finite positive number; inference depends on it."""
    if value is None:
        raise ValueError("the side-branch checkpoint carries no lambda_max")
    value = float(value)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"lambda_max must be a finite positive number, got {value}")
    return value


def add_dipper_to_path() -> Optional[Path]:
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "third_party" / "dipper" / "src"
        if candidate.is_dir():
            if str(candidate) not in sys.path:
                sys.path.insert(0, str(candidate))
            return candidate
    return None


def load_base_policy(checkpoint: str | Path, device: str = "cpu") -> nn.Module:
    add_dipper_to_path()
    from dipper.checkpoint import load_policy  # type: ignore

    return load_policy(str(checkpoint), device=device, obs_horizon=1, strict=True)


class GaugeDiPPERPolicy(nn.Module):
    """Base DiPPeR policy with the Gauge / Polygon side branch attached."""

    def __init__(self, base: nn.Module, scales: Mapping[str, Tuple[int, int]] = DEFAULT_FILM_SCALES,
                 side_dim: int = SIDE_DIM):
        super().__init__()
        self.base = base
        self.side_dim = int(side_dim)
        self.polygon_encoder = PolygonEncoder(token_dim=side_dim)
        self.gauge_encoder = GaugeScaleEncoder(token_dim=side_dim)
        self.fusion = PolygonConditionFusion(token_dim=side_dim)
        self.film = PolygonFiLM(scales=scales, token_dim=side_dim)

        self._base_frozen = False
        self.lambda_max: Optional[float] = None
        self._side: Optional[torch.Tensor] = None
        self._gate: Optional[torch.Tensor] = None
        self._handles = []
        for name, path in FILM_HOOK_PATHS.items():
            module = self.base.get_submodule(path)
            self._handles.append(module.register_forward_hook(self._make_hook(name)))

    @classmethod
    def from_checkpoint(cls, checkpoint: str | Path, device: str = "cpu",
                        side_checkpoint: Optional[str | Path] = None, **kwargs) -> "GaugeDiPPERPolicy":
        """Build the policy from the original DiPPeR weights.

        `side_checkpoint` optionally restores a trained Gauge side branch; the
        `lambda_max` stored with it is returned by `load_side_branch`, kept on
        `policy.lambda_max` and must be reused at inference.
        """
        policy = cls(load_base_policy(checkpoint, device=device), **kwargs)
        if side_checkpoint is not None:
            policy.load_side_branch(side_checkpoint)
        return policy

    def _make_hook(self, name: str):
        def hook(module, inputs, output):
            if self._side is None or self._gate is None:
                return output
            return self.film.modulate(name, output, self._side, self._gate)

        return hook

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles = []

    def encode_obs(self, image: torch.Tensor, start: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
        return self.base.encode_obs(image, start, goal)

    def region_features(self, A: torch.Tensor, bias: torch.Tensor, centre: torch.Tensor,
                        mask: torch.Tensor) -> torch.Tensor:
        return self.polygon_encoder(A, bias, centre, mask)

    def build_side(self, polygon_features: torch.Tensor, gauge_scale_code: torch.Tensor) -> torch.Tensor:
        length = polygon_features.shape[1]
        token = self.gauge_encoder(gauge_scale_code)
        return self.fusion(polygon_features, token, length)

    def forward(self, sample: torch.Tensor, timestep, obs_cond: Optional[torch.Tensor] = None,
                polygon_features: Optional[torch.Tensor] = None,
                gauge_scale_code: Optional[torch.Tensor] = None,
                polygon_gate=None,
                region_A: Optional[torch.Tensor] = None,
                region_bias: Optional[torch.Tensor] = None,
                region_centre: Optional[torch.Tensor] = None,
                region_mask: Optional[torch.Tensor] = None,
                image: Optional[torch.Tensor] = None,
                start: Optional[torch.Tensor] = None,
                goal: Optional[torch.Tensor] = None,
                side: bool = True) -> torch.Tensor:
        """Predict the latent noise, optionally modulated by the polygon side branch.

        Either pass `polygon_features` (B, 180, 128) or the region tensors, and
        `gauge_scale_code` as the (B, 2) or (B,) Gauge scale code. With
        `side=False` the polygon branch is skipped completely and the plain base
        network is called, which is the baseline DiPPeR path.
        """
        if obs_cond is None:
            if image is None or start is None or goal is None:
                raise ValueError("provide obs_cond or image/start/goal")
            obs_cond = self.encode_obs(image, start, goal)

        if not side:
            return self.base.predict_noise(sample, timestep, obs_cond)

        if polygon_features is None:
            if region_A is None or region_bias is None or region_centre is None or region_mask is None:
                raise ValueError("provide polygon_features or region_A/region_bias/region_centre/region_mask")
            polygon_features = self.region_features(region_A, region_bias, region_centre, region_mask)

        if gauge_scale_code is None:
            raise ValueError("gauge_scale_code is required for the side branch")
        code = torch.as_tensor(gauge_scale_code, dtype=sample.dtype, device=sample.device)
        if code.shape[-1] != 2 and code.ndim >= 2:
            code = code.reshape(-1, 2)

        self._side = self.build_side(polygon_features, code)
        gate = polygon_gate if polygon_gate is not None else code.new_ones(code.shape[0])
        self._gate = torch.as_tensor(gate, dtype=sample.dtype, device=sample.device)
        if self._gate.ndim == 0:
            self._gate = self._gate.view(1)
        if self._gate.ndim == 2:
            self._gate = self._gate[:, 0]
        try:
            return self.base.predict_noise(sample, timestep, obs_cond)
        finally:
            self._side = None
            self._gate = None

    def train(self, mode: bool = True):  # noqa: D401 - keep the base network frozen when asked
        super().train(mode)
        if self._base_frozen:
            self.base.eval()
        return self

    def freeze_base(self) -> None:
        """Freeze the original DiPPeR parameters and keep the base in eval mode."""
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)
        self._base_frozen = True
        self.base.eval()

    def trainable_parameters(self):
        """Parameters the Gauge training entry is allowed to update: the side branch."""
        for module in (self.polygon_encoder, self.gauge_encoder, self.fusion, self.film):
            yield from module.parameters()

    def save_side_branch(self, path: str | Path, lambda_max: float) -> Path:
        """Save only the Gauge side branch, together with the lambda_max it was trained with.

        `lambda_max` is mandatory: inference has to reuse the value the branch was
        trained with, so it is never optional.
        """
        payload = {
            "state_dict": {name: tensor.detach().cpu()
                           for name, tensor in self.state_dict().items()
                           if not name.startswith("base.")},
            "lambda_max": _check_lambda_max(lambda_max),
        }
        torch.save(payload, str(path))
        return Path(path)

    def load_side_branch(self, checkpoint: str | Path, strict: bool = True) -> Optional[float]:
        """Restore a trained Gauge side branch and return its lambda_max.

        The checkpoint must contain exactly the side-branch parameters: no
        `base.*` entry is accepted, and a missing or unexpected parameter raises
        unless `strict=False`. The original DiPPeR weights are verified to be
        unchanged after loading.
        """
        try:
            payload = torch.load(str(checkpoint), map_location="cpu", weights_only=True)
        except TypeError:  # pragma: no cover - older torch
            payload = torch.load(str(checkpoint), map_location="cpu")
        state = payload.get("state_dict", payload) if isinstance(payload, dict) else payload
        if not isinstance(state, dict):
            raise ValueError(f"{checkpoint} does not contain a state dict")
        if any(name.startswith("base.") for name in state):
            raise ValueError(f"{checkpoint} contains base.* parameters; it is not a side-branch file")

        expected = {name for name in self.state_dict() if not name.startswith("base.")}
        missing = sorted(expected - set(state))
        unexpected = sorted(set(state) - expected)
        if strict and (missing or unexpected):
            raise ValueError(
                f"side-branch checkpoint mismatch: missing {missing}, unexpected {unexpected}"
            )

        base_before = {name: tensor.detach().clone()
                       for name, tensor in self.base.state_dict().items()}
        own = self.state_dict()
        with torch.no_grad():
            for name, tensor in state.items():
                if name not in own:
                    continue
                if own[name].shape != tensor.shape:
                    raise ValueError(
                        f"{name}: checkpoint has shape {tuple(tensor.shape)}, "
                        f"policy expects {tuple(own[name].shape)}"
                    )
                own[name].copy_(tensor)
        for name, tensor in self.base.state_dict().items():
            if not torch.equal(tensor, base_before[name]):
                raise RuntimeError(f"loading the side branch changed base parameter {name}")
        stored = payload.get("lambda_max") if isinstance(payload, dict) else None
        self.lambda_max = _check_lambda_max(stored)
        return self.lambda_max

    def parameter_counts(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        base_total = sum(p.numel() for p in self.base.parameters())
        side = sum(p.numel() for p in self.polygon_encoder.parameters()) \
            + sum(p.numel() for p in self.gauge_encoder.parameters()) \
            + sum(p.numel() for p in self.fusion.parameters()) \
            + sum(p.numel() for p in self.film.parameters())
        return {"base": base_total, "side": side, "total": total}
