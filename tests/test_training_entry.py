"""Minimal training entry: only the Gauge side branch may change."""

from __future__ import annotations

import numpy as np
import torch

from safety_diffusion.gauge import diffusion_schedule
from safety_diffusion.models import GaugeDiPPERPolicy
from safety_diffusion.training import train_step

from conftest import FAKE_SCALES, FakeBasePolicy, square_regions

LENGTH = 180


def _batch(batch: int = 2, half_width: float = 0.5):
    start = np.array([[-0.5, -0.4], [0.1, 0.2]])[:batch]
    goal = np.array([[0.5, 0.4], [-0.3, -0.1]])[:batch]
    A, bias, centre, mask = square_regions(batch, LENGTH, start, goal, half_width)
    u = np.linspace(0.0, 1.0, LENGTH)[None, :, None]
    gt = start[:, None, :] * (1.0 - u) + goal[:, None, :] * u
    return {
        "occupancy": np.zeros((batch, 100, 100, 3), dtype=np.float32),
        "start": start, "goal": goal, "gt": gt,
        "A": A, "bias": bias, "centre": centre, "mask": mask,
    }


def _policy() -> GaugeDiPPERPolicy:
    return GaugeDiPPERPolicy(FakeBasePolicy(), scales=FAKE_SCALES)


def test_train_step_updates_only_the_side_branch():
    policy = _policy()
    policy.freeze_base()
    policy.train()
    base_before = {k: v.clone() for k, v in policy.base.state_dict().items()}
    side_before = {k: v.clone() for k, v in policy.state_dict().items() if not k.startswith("base.")}

    optimizer = torch.optim.Adam(list(policy.trainable_parameters()), lr=1e-2)
    batch = _batch()
    alphas = diffusion_schedule(100)["alphas_cumprod"]
    stats = train_step(policy, optimizer, batch, lambda_max=8.0, alphas_cumprod=alphas,
                       rng=np.random.default_rng(0), timestep=np.array([50, 50]), device="cpu")

    assert np.isfinite(stats["loss"])
    for name, tensor in policy.base.state_dict().items():
        assert torch.equal(tensor, base_before[name]), name
    changed = [name for name, tensor in policy.state_dict().items()
               if not name.startswith("base.") and not torch.equal(tensor, side_before[name])]
    assert changed


def test_optimizer_receives_no_base_parameter():
    policy = _policy()
    policy.freeze_base()
    base_ids = {id(p) for p in policy.base.parameters()}
    assert all(id(p) not in base_ids for p in policy.trainable_parameters())
    assert all(not p.requires_grad for p in policy.base.parameters())


def test_frozen_base_stays_in_eval_mode():
    policy = _policy()
    policy.freeze_base()
    policy.train()
    assert policy.training is True
    assert policy.base.training is False


def test_zero_initialised_branch_reproduces_the_base_output():
    policy = _policy()
    policy.eval()
    batch = _batch()
    sample = torch.zeros(2, LENGTH, 2)
    timestep = torch.tensor([50, 50])
    obs = policy.encode_obs(torch.zeros(2, 3, 100, 100),
                            torch.tensor(batch["start"], dtype=torch.float32),
                            torch.tensor(batch["goal"], dtype=torch.float32))
    base_out = policy.base.predict_noise(sample, timestep, obs)
    modulated = policy(
        sample=sample, timestep=timestep, obs_cond=obs,
        region_A=torch.tensor(batch["A"], dtype=torch.float32),
        region_bias=torch.tensor(batch["bias"], dtype=torch.float32),
        region_centre=torch.tensor(batch["centre"], dtype=torch.float32),
        region_mask=torch.tensor(batch["mask"]),
        gauge_scale_code=torch.tensor([[0.5, 1.0], [0.5, 1.0]]),
        polygon_gate=torch.ones(2),
    )
    assert torch.allclose(modulated, base_out, atol=1e-6)


def test_side_false_bypasses_the_branch():
    policy = _policy()
    policy.eval()
    sample = torch.zeros(2, LENGTH, 2)
    timestep = torch.tensor([50, 50])
    obs = policy.encode_obs(torch.zeros(2, 3, 100, 100),
                            torch.zeros(2, 2), torch.zeros(2, 2))
    base_out = policy.base.predict_noise(sample, timestep, obs)
    plain = policy(sample=sample, timestep=timestep, obs_cond=obs, side=False)
    assert torch.equal(plain, base_out)
