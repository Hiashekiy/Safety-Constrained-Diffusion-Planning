"""The DDPM schedule has to match diffusers' DDPMScheduler."""

from __future__ import annotations

import torch
import pytest

from dipper import DDPMSchedule
from dipper.schedule import betas_for_alpha_bar


def test_schedule_shape_and_monotonicity():
    schedule = DDPMSchedule.squaredcos_cap_v2()
    assert schedule.num_train_timesteps == 100
    assert schedule.betas.shape == (100,)
    assert 0.0 < float(schedule.betas[0]) < float(schedule.betas[-1])
    assert float(schedule.betas[-1]) <= 0.9995
    assert float(schedule.alphas_cumprod[0]) > float(schedule.alphas_cumprod[-1])
    assert float(schedule.alphas_cumprod[0]) > 0.99
    assert float(schedule.alphas_cumprod[-1]) < 0.01
    assert torch.all(betas_for_alpha_bar(100) <= 0.999)


def test_timesteps_are_descending_and_bounded():
    schedule = DDPMSchedule.squaredcos_cap_v2()
    full = schedule.timesteps(100)
    assert full.tolist() == list(range(99, -1, -1))
    assert schedule.timesteps(20).tolist() == list(range(95, -1, -5))
    assert schedule.timesteps(10).tolist() == list(range(90, -1, -10))
    assert schedule.timesteps(4).tolist() == [75, 50, 25, 0]
    assert schedule.timesteps(1).tolist() == [0]
    with pytest.raises(ValueError):
        schedule.timesteps(0)
    with pytest.raises(ValueError):
        schedule.timesteps(101)


def test_step_matches_closed_form_for_epsilon():
    schedule = DDPMSchedule.squaredcos_cap_v2()
    torch.manual_seed(0)
    sample = torch.randn(1, 8, 2)
    model_output = torch.randn(1, 8, 2)
    for t in (99, 50, 7):
        noise = torch.randn(1, 8, 2)
        out = schedule.step(model_output, sample, t, noise=noise)

        ac_t = schedule.alphas_cumprod[t]
        ac_prev = schedule.alphas_cumprod[t - 1]
        ratio = ac_t / ac_prev
        x0 = ((sample - (1 - ac_t).sqrt() * model_output) / ac_t.sqrt()).clamp(-1.0, 1.0)
        mean = (
            ac_prev.sqrt() * (1 - ratio) / (1 - ac_t) * x0
            + ratio.sqrt() * (1 - ac_prev) / (1 - ac_t) * sample
        )
        sigma = (schedule.betas[t] * (1 - ac_prev) / (1 - ac_t)).sqrt()
        assert torch.allclose(out, mean + sigma * noise, atol=1e-6)


def test_final_step_is_deterministic_and_clipped():
    schedule = DDPMSchedule.squaredcos_cap_v2()
    sample = torch.full((1, 4, 2), 3.0)
    model_output = torch.zeros(1, 4, 2)
    out = schedule.step(model_output, sample, 0)
    assert torch.all(out.abs() <= 1.0)
    assert torch.equal(out, schedule.step(model_output, sample, 0, noise=torch.ones_like(sample)))


def test_out_of_range_timestep_is_rejected():
    schedule = DDPMSchedule.squaredcos_cap_v2()
    with pytest.raises(ValueError):
        schedule.step(torch.zeros(1, 2, 2), torch.zeros(1, 2, 2), 100)


def test_coarse_step_lands_on_the_scheduled_timestep():
    """A reduced schedule must land on the next scheduled timestep, not on t - 1."""
    schedule = DDPMSchedule.squaredcos_cap_v2()
    steps = schedule.timesteps(20).tolist()
    pairs = list(zip(steps[:-1], steps[1:]))
    t, prev = max(
        pairs,
        key=lambda tp: abs(
            float((1 - schedule.alphas_cumprod[tp[1]]).sqrt())
            - float((1 - schedule.alphas_cumprod[tp[0] - 1]).sqrt())
        ),
    )
    torch.manual_seed(0)
    sample = torch.randn(2, 5, 2)
    model_output = torch.randn(2, 5, 2)
    noise = torch.randn(2, 5, 2)

    def closed_form(prev_t: int) -> torch.Tensor:
        ac_t = schedule.alphas_cumprod[t]
        ac_prev = schedule.alphas_cumprod[prev_t]
        x0 = ((sample - (1 - ac_t).sqrt() * model_output) / ac_t.sqrt()).clamp(-1.0, 1.0)
        cur_beta = 1 - ac_t / ac_prev
        mean = (
            ac_prev.sqrt() * cur_beta / (1 - ac_t) * x0
            + (ac_t / ac_prev).sqrt() * (1 - ac_prev) / (1 - ac_t) * sample
        )
        return mean + ((1 - ac_prev) / (1 - ac_t) * cur_beta).clamp(min=1e-20).sqrt() * noise

    actual = schedule.step(model_output, sample, t, prev, noise=noise)
    assert torch.allclose(actual, closed_form(prev), atol=1e-6)
    assert not torch.allclose(actual, closed_form(t - 1), atol=1e-4), (
        "the coarse walk must land on the scheduled timestep, not on t - 1"
    )


def test_agrees_with_diffusers():
    diffusers = pytest.importorskip("diffusers")
    reference = diffusers.DDPMScheduler(
        num_train_timesteps=100,
        beta_schedule="squaredcos_cap_v2",
        clip_sample=True,
        prediction_type="epsilon",
    )
    schedule = DDPMSchedule.squaredcos_cap_v2()
    assert torch.allclose(reference.betas, schedule.betas, atol=1e-6)
    assert torch.allclose(reference.alphas_cumprod, schedule.alphas_cumprod, atol=1e-6)

    reference.set_timesteps(100)
    assert list(reference.timesteps) == schedule.timesteps(100).tolist()

    torch.manual_seed(3)
    sample = torch.randn(2, 6, 2)
    model_output = torch.randn(2, 6, 2)
    for t in (99, 42, 0):
        generator = torch.Generator().manual_seed(11)
        expected = reference.step(model_output, t, sample, generator=generator, return_dict=False)[0]
        noise = torch.randn(2, 6, 2, generator=torch.Generator().manual_seed(11))
        actual = schedule.step(model_output, sample, t, noise=noise)
        assert torch.allclose(actual, expected, atol=1e-5), f"divergence at t={t}"

    # diffusers steps with the stride train//n, which matches the schedule walk
    # whenever that stride equals the linspace spacing (n = 100 and n = 20 here).
    reference.set_timesteps(20)
    steps = schedule.timesteps(20).tolist()
    assert steps == list(reference.timesteps)
    sample = torch.randn(2, 6, 2, generator=torch.Generator().manual_seed(5))
    for i, t in enumerate(steps):
        prev = steps[i + 1] if i + 1 < len(steps) else -1
        expected = reference.step(
            model_output, t, sample, generator=torch.Generator().manual_seed(100 + i), return_dict=False
        )[0]
        noise = torch.randn(2, 6, 2, generator=torch.Generator().manual_seed(100 + i))
        actual = schedule.step(model_output, sample, t, prev, noise=noise)
        assert torch.allclose(actual, expected, atol=1e-5), f"divergence at t={t} in the 20-step walk"
        sample = actual
