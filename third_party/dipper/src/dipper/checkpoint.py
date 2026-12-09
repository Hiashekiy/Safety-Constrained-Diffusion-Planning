"""Loading the released DiPPeR weights with a readable failure mode."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Mapping, Tuple

import torch

from .nets import DiPPERPolicy, OBS_HORIZON

# Parameter count of the released checkpoint (2*[2 + 512 + 2] conditioning, 3 UNet levels).
REFERENCE_PARAM_COUNT = 83_783_746


class CheckpointMismatch(RuntimeError):
    """Raised when a checkpoint does not match the network definition."""


def load_state_dict(path: str | Path, map_location: str | torch.device = "cpu") -> Dict[str, torch.Tensor]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {path}")
    try:
        obj = torch.load(path, map_location=map_location, weights_only=True)
    except Exception:
        obj = torch.load(path, map_location=map_location, weights_only=False)

    if not isinstance(obj, Mapping):
        raise CheckpointMismatch(f"expected a mapping of parameters, got {type(obj).__name__}")

    for wrapper in ("state_dict", "model_state_dict", "ema_nets", "nets"):
        inner = obj.get(wrapper)
        if isinstance(inner, Mapping) and any(torch.is_tensor(v) for v in inner.values()):
            obj = inner
            break

    state = dict(obj)
    for prefix in ("module.", "nets.", "model."):
        if state and all(k.startswith(prefix) for k in state):
            state = {k[len(prefix):]: v for k, v in state.items()}
    return {k: v for k, v in state.items() if torch.is_tensor(v)}


def compare_state_dict(
    reference: Mapping[str, torch.Tensor],
    candidate: Mapping[str, torch.Tensor],
) -> Dict[str, object]:
    ref, cand = dict(reference), dict(candidate)
    missing = sorted(set(ref) - set(cand))
    unexpected = sorted(set(cand) - set(ref))
    shape_mismatch = sorted(
        k for k in set(ref) & set(cand) if tuple(ref[k].shape) != tuple(cand[k].shape)
    )
    return {
        "ok": not (missing or unexpected or shape_mismatch),
        "num_params": len(ref),
        "missing": missing,
        "unexpected": unexpected,
        "shape_mismatch": shape_mismatch,
    }


def load_policy(
    path: str | Path,
    device: str | torch.device = "cpu",
    obs_horizon: int = OBS_HORIZON,
    strict: bool = True,
) -> DiPPERPolicy:
    """Build the network and load the checkpoint; refuse silent partial loads."""
    device = torch.device(device)
    policy = DiPPERPolicy(obs_horizon=obs_horizon)
    state = load_state_dict(path, map_location="cpu")
    report = compare_state_dict(policy.nets.state_dict(), state)
    if not report["ok"]:
        preview = {
            key: report[key][:8]
            for key in ("missing", "unexpected", "shape_mismatch")
        }
        raise CheckpointMismatch(
            "checkpoint does not match the network definition "
            f"(missing/unexpected/shape_mismatch preview: {preview})"
        )
    policy.nets.load_state_dict(state, strict=True)
    policy.to(device).eval()
    return policy


def parameter_count(policy: DiPPERPolicy) -> int:
    return sum(p.numel() for p in policy.parameters())
