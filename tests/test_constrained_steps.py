"""The constrained phase can be shortened; the plan must stay well formed."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from safety_diffusion.gauge.schedule import GUIDANCE_STEPS, NUM_TIMESTEPS, diffusion_schedule
from safety_diffusion.training import GaugeSampler
from conftest import square_regions

TOTAL = NUM_TIMESTEPS - GUIDANCE_STEPS


def _sampler(policy, **kwargs) -> GaugeSampler:
    return GaugeSampler(policy, alphas_cumprod=diffusion_schedule()["alphas_cumprod"],
                        device="cpu", on_inverse_failure="mark", **kwargs)


def test_the_default_plan_is_the_full_schedule(fake_policy):
    sampler = _sampler(fake_policy)
    assert sampler.timesteps == list(range(NUM_TIMESTEPS - 1, -1, -1))
    assert sampler.constrained_steps == TOTAL


def test_a_short_plan_visits_the_requested_number_of_constrained_steps(fake_policy):
    sampler = _sampler(fake_policy, constrained_steps=10)
    assert len(sampler.timesteps) == GUIDANCE_STEPS + 10
    assert sampler.constrained_steps == 10
    assert sampler.timesteps[0] == NUM_TIMESTEPS - 1
    assert sampler.timesteps[-1] == 0
    assert all(a > b for a, b in zip(sampler.timesteps, sampler.timesteps[1:]))
    # the switch timestep is still visited, otherwise no regions would be built
    assert TOTAL in sampler.timesteps


@pytest.mark.parametrize("count", [0, 1, -1, TOTAL + 1])
def test_out_of_range_step_counts_are_refused(fake_policy, count):
    with pytest.raises(ValueError):
        _sampler(fake_policy, constrained_steps=count)


def test_a_short_plan_keeps_the_endpoints(fake_policy):
    start = np.array([[-0.8, -0.6]])
    goal = np.array([[0.7, 0.5]])
    regions = square_regions(1, 160, start, goal, 0.35)
    sampler = _sampler(fake_policy, constrained_steps=10)
    result = sampler.sample(
        image=torch.zeros(1, 3, 100, 100), start=torch.tensor(start, dtype=torch.float32),
        goal=torch.tensor(goal, dtype=torch.float32),
        region_provider=lambda guide, device: regions, seed=0, record_steps=True)
    trajectory = result["trajectory"][0]
    assert np.allclose(trajectory[0], start[0], atol=1e-6)
    assert np.allclose(trajectory[-1], goal[0], atol=1e-6)
    assert len(result["steps"]) == GUIDANCE_STEPS + 10

@pytest.mark.parametrize("count", [2, 5, 10, 20, 40, 55, 79])
def test_the_requested_step_count_is_honoured_exactly(fake_policy, count):
    sampler = _sampler(fake_policy, constrained_steps=count)
    assert sampler.constrained_steps == count
    assert len(sampler.timesteps) == GUIDANCE_STEPS + count
    assert len(set(sampler.timesteps)) == len(sampler.timesteps)

@pytest.mark.parametrize("count", [2, 6, 10, 15])
def test_the_guidance_block_can_be_shortened(fake_policy, count):
    sampler = _sampler(fake_policy, guidance_steps=count)
    guidance = [t for t in sampler.timesteps if t >= TOTAL]
    assert len(guidance) == count
    assert guidance[0] == NUM_TIMESTEPS - 1
    # the switch timestep has to stay: the regions are built there
    assert guidance[-1] == TOTAL
    assert all(a > b for a, b in zip(guidance, guidance[1:]))


def test_both_blocks_can_be_short_at_once(fake_policy):
    sampler = _sampler(fake_policy, guidance_steps=6, constrained_steps=6)
    assert len(sampler.timesteps) == 12
    assert sampler.timesteps[0] == NUM_TIMESTEPS - 1
    assert sampler.timesteps[-1] == 0


@pytest.mark.parametrize("count", [0, 1, -2])
def test_a_guidance_block_below_two_steps_is_refused(fake_policy, count):
    with pytest.raises(ValueError):
        _sampler(fake_policy, guidance_steps=count)

def test_cuda_graphs_are_never_attempted_on_cpu(fake_policy):
    """The flag must stay inert off CUDA: capture is a CUDA-only path."""
    start = np.array([[-0.8, -0.6]])
    goal = np.array([[0.7, 0.5]])
    regions = square_regions(1, 160, start, goal, 0.35)
    sampler = _sampler(fake_policy, use_cuda_graph=True)
    result = sampler.sample(
        image=torch.zeros(1, 3, 100, 100), start=torch.tensor(start, dtype=torch.float32),
        goal=torch.tensor(goal, dtype=torch.float32),
        region_provider=lambda guide, device: regions, seed=0)
    assert sampler._graphs == {}
    assert result["trajectory"].shape == (1, 160, 2)
