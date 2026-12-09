"""Closed-loop GaugeSampler behaviour: endpoints, modes and inverse failures."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from safety_diffusion.gauge import inverse_map
from safety_diffusion.training import GaugeSampler, InverseMapFailure

from conftest import square_regions

LENGTH = 180
STEPS = 100
LAMBDA_MAX = 8.0


def _sampler(policy, **kwargs) -> GaugeSampler:
    # A mild alpha schedule keeps the stand-in network's x0 estimate bounded, so
    # the test exercises the coordinate handling rather than a diverging denoiser.
    alphas = np.linspace(0.55, 0.99, STEPS)
    return GaugeSampler(policy, lambda_max=LAMBDA_MAX, alphas_cumprod=alphas,
                        num_timesteps=STEPS, device="cpu", clip_latent=5.0, **kwargs)


def _inputs(batch: int = 2):
    start = np.array([[-0.5, -0.4], [0.1, 0.2]])[:batch]
    goal = np.array([[0.5, 0.4], [-0.3, -0.1]])[:batch]
    image = torch.zeros(batch, 3, 100, 100)
    return image, torch.tensor(start, dtype=torch.float32), torch.tensor(goal, dtype=torch.float32), start, goal


def _provider(half_width):
    def provider(guide: np.ndarray, device: str):
        return square_regions(guide.shape[0], guide.shape[1], guide[:, 0], guide[:, -1], half_width)
    return provider


def test_sampler_rejects_a_non_100_step_schedule(fake_policy):
    with pytest.raises(ValueError, match="100 diffusion steps"):
        GaugeSampler(fake_policy, lambda_max=LAMBDA_MAX, num_timesteps=20, device="cpu")


def test_gauge_mode_requires_a_region_provider(fake_policy):
    image, start, goal, _, _ = _inputs()
    sampler = _sampler(fake_policy)
    with pytest.raises(ValueError, match="region_provider"):
        sampler.sample(image=image, start=start, goal=goal, seed=0)


def test_baseline_mode_refuses_a_region_provider(fake_policy):
    image, start, goal, _, _ = _inputs()
    sampler = _sampler(fake_policy)
    with pytest.raises(ValueError):
        sampler.sample(image=image, start=start, goal=goal, seed=0, mode="baseline",
                       region_provider=_provider(2.0))


def test_endpoints_are_required(fake_policy):
    image, _, _, _, _ = _inputs()
    sampler = _sampler(fake_policy)
    with pytest.raises(ValueError, match="start and goal"):
        sampler.sample(image=image, seed=0, region_provider=_provider(2.0))


def test_final_and_guide_endpoints_are_exact(fake_policy):
    image, start_t, goal_t, start, goal = _inputs()
    sampler = _sampler(fake_policy)
    result = sampler.sample(image=image, start=start_t, goal=goal_t, seed=0,
                            region_provider=_provider(2.0))
    assert result["valid"].all()
    assert result["failures"] == []
    assert np.allclose(result["trajectory"][:, 0], start, atol=0.0)
    assert np.allclose(result["trajectory"][:, -1], goal, atol=0.0)
    assert np.allclose(result["guide"][:, 0], start, atol=0.0)
    assert np.allclose(result["guide"][:, -1], goal, atol=0.0)


def test_latent_endpoints_are_inverse_mapped_not_physical(fake_policy):
    _, _, _, start, goal = _inputs()
    # Region centres are offset from the endpoints, so the latent endpoint is a
    # genuinely different point from the physical one.
    shift = np.array([0.15, 0.1])
    regions = square_regions(2, LENGTH, start + shift, goal + shift, 0.4)
    sampler = _sampler(fake_policy)
    lam = 3.0
    z_start, z_goal, stats_start, stats_goal = sampler._endpoint_latents(start, goal, regions, lam)
    A, bias, centre, mask = regions
    expected_start = inverse_map(start[:, None], centre[:, 0:1], A[:, 0:1], bias[:, 0:1],
                                 lam, mask[:, 0:1])[0][:, 0]
    expected_goal = inverse_map(goal[:, None], centre[:, -1:], A[:, -1:], bias[:, -1:],
                                lam, mask[:, -1:])[0][:, 0]
    assert stats_start.valid and stats_goal.valid
    assert np.allclose(z_start, expected_start)
    assert np.allclose(z_goal, expected_goal)
    assert not np.allclose(z_start, start)
    assert not np.allclose(z_goal, goal)


def test_baseline_mode_runs_without_regions(fake_policy):
    image, start_t, goal_t, start, goal = _inputs()
    sampler = _sampler(fake_policy)
    result = sampler.sample(image=image, start=start_t, goal=goal_t, seed=0, mode="baseline")
    assert result["regions"] is None
    assert result["guide"] is None
    assert result["failures"] == []
    assert np.isfinite(result["trajectory"]).all()
    assert np.allclose(result["trajectory"][:, 0], start, atol=0.0)
    assert np.allclose(result["trajectory"][:, -1], goal, atol=0.0)
    assert all(step.get("stage") != "gauge" for step in result["steps"])


def test_inverse_failure_raises_with_context(fake_policy):
    image, start_t, goal_t, _, _ = _inputs()
    sampler = _sampler(fake_policy, on_inverse_failure="raise")
    with pytest.raises(InverseMapFailure) as excinfo:
        sampler.sample(image=image, start=start_t, goal=goal_t, seed=0,
                       region_provider=_provider(1e-6))
    failure = excinfo.value
    assert failure.invalid_indices
    assert failure.samples == [0, 1]
    assert np.isfinite(failure.lam)


def test_inverse_failure_only_marks_the_failing_sample(fake_policy):
    image, start_t, goal_t, start, goal = _inputs()
    sampler = _sampler(fake_policy, on_inverse_failure="mark")
    half_width = np.array([[[2.0]], [[1e-6]]])
    result = sampler.sample(image=image, start=start_t, goal=goal_t, seed=0,
                            region_provider=_provider(half_width))
    assert list(result["valid"]) == [True, False]
    assert np.isfinite(result["trajectory"][0]).all()
    assert np.isnan(result["trajectory"][1]).all()
    assert np.allclose(result["trajectory"][0, 0], start[0], atol=0.0)
    assert np.allclose(result["trajectory"][0, -1], goal[0], atol=0.0)
    assert result["failures"]
    failure = result["failures"][0]
    assert {"t", "n", "lambda", "invalid_indices", "samples"} <= set(failure)
    assert failure["samples"] == [1]


def test_record_steps_returns_every_reverse_step(fake_policy):
    image, start_t, goal_t, _, _ = _inputs()
    sampler = _sampler(fake_policy)
    result = sampler.sample(image=image, start=start_t, goal=goal_t, seed=0,
                            region_provider=_provider(2.0), record_steps=True)
    recorded = result["trajectory_steps"]
    assert len(recorded) == STEPS
    assert [step["t"] for step in recorded] == list(range(STEPS - 1, -1, -1))
    assert all(step["x0_hat"].shape == (2, LENGTH, 2) for step in recorded)
    assert recorded[0]["stage"] == "guidance"
    assert recorded[0]["lambda"] == float("inf")
    assert recorded[-1]["stage"] == "gauge"
    assert np.allclose(recorded[-1]["x0_hat"], result["trajectory"])


def test_steps_are_not_recorded_by_default(fake_policy):
    image, start_t, goal_t, _, _ = _inputs()
    sampler = _sampler(fake_policy)
    result = sampler.sample(image=image, start=start_t, goal=goal_t, seed=0,
                            region_provider=_provider(2.0))
    assert result["trajectory_steps"] == []


def test_region_provider_receives_the_guide(fake_policy):
    image, start_t, goal_t, start, goal = _inputs()
    seen = {}

    def provider(guide: np.ndarray, device: str):
        seen["guide"] = guide.copy()
        return square_regions(guide.shape[0], guide.shape[1], guide[:, 0], guide[:, -1], 2.0)

    sampler = _sampler(fake_policy)
    sampler.sample(image=image, start=start_t, goal=goal_t, seed=0, region_provider=provider)
    assert seen["guide"].shape == (2, LENGTH, 2)
    assert np.allclose(seen["guide"][:, 0], start, atol=0.0)
    assert np.allclose(seen["guide"][:, -1], goal, atol=0.0)
