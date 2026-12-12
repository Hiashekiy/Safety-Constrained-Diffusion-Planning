"""Closed-loop GaugeSampler behaviour: the two phases, endpoints, modes and failures."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from safety_diffusion.gauge import inverse_map
from safety_diffusion.gauge.schedule import CONSTRAINED_LAMBDA, GUIDANCE_STEPS, LATENT_NOISE_SCALE
from safety_diffusion.training import GaugeSampler, InverseMapFailure
from safety_diffusion.training.inference import CLIP_SAMPLE_RANGE

from conftest import square_regions

LENGTH = 160
STEPS = 100
SWITCH_T = STEPS - GUIDANCE_STEPS              # t = 80, the last guidance step
SHIFT = np.array([0.15, 0.1])


def _sampler(policy, **kwargs) -> GaugeSampler:
    # A mild alpha schedule keeps the stand-in network's x0 estimate bounded, so
    # the test exercises the coordinate handling rather than a diverging denoiser.
    alphas = np.linspace(0.55, 0.99, STEPS)
    return GaugeSampler(policy, alphas_cumprod=alphas, num_timesteps=STEPS, device="cpu",
                        clip_latent=5.0, **kwargs)


def _inputs(batch: int = 2):
    start = np.array([[-0.5, -0.4], [0.1, 0.2]])[:batch]
    goal = np.array([[0.5, 0.4], [-0.3, -0.1]])[:batch]
    image = torch.zeros(batch, 3, 100, 100)
    return image, torch.tensor(start, dtype=torch.float32), torch.tensor(goal, dtype=torch.float32), start, goal


def _provider(half_width, shift=(0.0, 0.0)):
    """Regions centred on the endpoints, optionally moved off them."""
    shift = np.asarray(shift, dtype=np.float64)

    def provider(guide: np.ndarray, device: str):
        return square_regions(guide.shape[0], guide.shape[1],
                              guide[:, 0] + shift, guide[:, -1] + shift, half_width)
    return provider


def _run_with_spies(sampler, image, start_t, goal_t, regions, monkeypatch):
    """Run the loop recording every Gauge map call, posterior step and network call."""
    import safety_diffusion.training.inference as inference

    mapped, stepped, calls = [], [], []
    real_forward = inference.forward_map
    real_step = sampler._ddpm_step
    real_noise = sampler._policy_noise

    def spy_forward(z, centre, A, bias, lam, mask=None):
        out = real_forward(z, centre, A, bias, lam, mask)
        mapped.append({"z": np.asarray(z, dtype=np.float64).copy(), "lambda": float(lam),
                       "x": np.asarray(out, dtype=np.float64).copy()})
        return out

    def spy_step(latent, eps, t, rng, clip_x0=None, noise_scale=1.0):
        out = real_step(latent, eps, t, rng, clip_x0=clip_x0, noise_scale=noise_scale)
        stepped.append({"t": int(t), "clip_x0": clip_x0,
                        "z": np.asarray(latent, dtype=np.float64).copy(),
                        "eps": np.asarray(eps, dtype=np.float64).copy(),
                        "z_next": np.asarray(out, dtype=np.float64).copy()})
        return out

    def spy_noise(sample, t, obs_cond, regions_arg, gate, side):
        calls.append({"t": int(t), "gate": float(gate), "side": bool(side),
                      "sample": np.asarray(sample.cpu(), dtype=np.float64).copy()})
        return real_noise(sample, t, obs_cond, regions_arg, gate, side)

    monkeypatch.setattr(inference, "forward_map", spy_forward)
    monkeypatch.setattr(sampler, "_ddpm_step", spy_step)
    monkeypatch.setattr(sampler, "_policy_noise", spy_noise)
    result = sampler.sample(image=image, start=start_t, goal=goal_t, seed=0,
                            region_provider=lambda guide, dev: regions)
    return result, mapped, stepped, calls


def test_sampler_rejects_a_non_100_step_schedule(fake_policy):
    with pytest.raises(ValueError, match="100 diffusion steps"):
        GaugeSampler(fake_policy, num_timesteps=20, device="cpu")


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
    regions = square_regions(2, LENGTH, start + SHIFT, goal + SHIFT, 0.4)
    sampler = _sampler(fake_policy)
    z_start, z_goal, stats_start, stats_goal = sampler._endpoint_latents(start, goal, regions)
    A, bias, centre, mask = regions
    expected_start = inverse_map(start[:, None], centre[:, 0:1], A[:, 0:1], bias[:, 0:1],
                                 CONSTRAINED_LAMBDA, mask[:, 0:1])[0][:, 0]
    expected_goal = inverse_map(goal[:, None], centre[:, -1:], A[:, -1:], bias[:, -1:],
                                CONSTRAINED_LAMBDA, mask[:, -1:])[0][:, 0]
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
    # The region centres sit off the endpoints, so a region this small leaves the
    # physical endpoint outside it: g > lambda = 1 and the inverse map has no domain.
    with pytest.raises(InverseMapFailure) as excinfo:
        sampler.sample(image=image, start=start_t, goal=goal_t, seed=0,
                       region_provider=_provider(0.1, SHIFT))
    failure = excinfo.value
    assert failure.invalid_indices
    assert failure.samples == [0, 1]
    assert failure.lam == CONSTRAINED_LAMBDA
    # the endpoint latents are prepared once, right after the regions are built
    assert failure.timestep == SWITCH_T


def test_inverse_failure_only_marks_the_failing_sample(fake_policy):
    image, start_t, goal_t, start, goal = _inputs()
    sampler = _sampler(fake_policy, on_inverse_failure="mark")
    half_width = np.array([[[0.4]], [[0.1]]])
    result = sampler.sample(image=image, start=start_t, goal=goal_t, seed=0,
                            region_provider=_provider(half_width, SHIFT))
    assert list(result["valid"]) == [True, False]
    assert np.isfinite(result["trajectory"][0]).all()
    assert np.isnan(result["trajectory"][1]).all()
    assert np.allclose(result["trajectory"][0, 0], start[0], atol=0.0)
    assert np.allclose(result["trajectory"][0, -1], goal[0], atol=0.0)
    assert result["failures"]
    # one record per invalid endpoint, not one per step
    assert len(result["failures"]) == 2
    for failure in result["failures"]:
        assert {"t", "n", "lambda", "invalid_indices", "samples"} <= set(failure)
        assert failure["samples"] == [1]
        assert failure["t"] == SWITCH_T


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
    assert recorded[GUIDANCE_STEPS - 1]["stage"] == "guidance"
    assert recorded[GUIDANCE_STEPS]["stage"] == "gauge"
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


def test_the_guide_is_never_inverse_mapped(fake_policy, monkeypatch):
    """The switch applies no inverse map to the guide."""
    import safety_diffusion.training.inference as inference

    image, start_t, goal_t, _, _ = _inputs()
    sampler = _sampler(fake_policy)
    seen = []
    real = inference.inverse_map

    def spy(x, centre, A, bias, lam, mask, *args, **kwargs):
        out = real(x, centre, A, bias, lam, mask, *args, **kwargs)
        seen.append((np.asarray(x).shape, np.asarray(x).copy()))
        return out

    monkeypatch.setattr(inference, "inverse_map", spy)
    result = sampler.sample(image=image, start=start_t, goal=goal_t, seed=0,
                            region_provider=_provider(2.0))
    full = [call for call in seen if call[0][1] == LENGTH]
    assert not [call for call in full if np.allclose(call[1], result["guide"])]


def test_the_constrained_loop_only_inverse_maps_the_endpoints(fake_policy, monkeypatch):
    """No inverse map is applied to a whole trajectory anywhere in the loop."""
    import safety_diffusion.training.inference as inference

    image, start_t, goal_t, _, _ = _inputs()
    sampler = _sampler(fake_policy)
    shapes = []
    real = inference.inverse_map

    def spy(x, centre, A, bias, lam, mask, *args, **kwargs):
        shapes.append(np.asarray(x).shape)
        return real(x, centre, A, bias, lam, mask, *args, **kwargs)

    monkeypatch.setattr(inference, "inverse_map", spy)
    sampler.sample(image=image, start=start_t, goal=goal_t, seed=0,
                   region_provider=_provider(2.0))
    # the endpoint latents are computed once, after the regions exist
    assert len(shapes) == 2, shapes
    assert all(shape[1] == 1 for shape in shapes), shapes


def test_guidance_steps_run_the_plain_network(fake_policy, monkeypatch):
    image, start_t, goal_t, _, _ = _inputs()
    sampler = _sampler(fake_policy)
    regions = square_regions(2, LENGTH, start_t.numpy(), goal_t.numpy(), 2.0)
    _, _, _, calls = _run_with_spies(sampler, image, start_t, goal_t, regions, monkeypatch)

    guidance = [call for call in calls if call["t"] >= SWITCH_T]
    constrained = [call for call in calls if call["t"] < SWITCH_T]
    assert len(guidance) == GUIDANCE_STEPS
    assert all(call["side"] is False and call["gate"] == 0.0 for call in guidance)
    assert len(constrained) == STEPS - GUIDANCE_STEPS
    assert all(call["side"] is True and call["gate"] == 1.0 for call in constrained)


def test_constrained_steps_map_forward_then_step_the_posterior(fake_policy, monkeypatch):
    """Inside the loop the latent is only mapped for the network input."""
    image, start_t, goal_t, start, goal = _inputs()
    sampler = _sampler(fake_policy)
    regions = square_regions(2, LENGTH, start, goal, 2.0)
    result, mapped, stepped, calls = _run_with_spies(sampler, image, start_t, goal_t,
                                                     regions, monkeypatch)
    assert result["valid"].all()
    assert len(stepped) == STEPS
    assert [entry["t"] for entry in stepped] == list(range(STEPS - 1, -1, -1))
    by_t = {call["t"]: call for call in calls}

    # one forward map per constrained step (the network input) plus the final decode
    assert len(mapped) == (STEPS - GUIDANCE_STEPS) + 1
    for offset, t in enumerate(range(SWITCH_T - 1, -1, -1)):
        entry = stepped[STEPS - 1 - t]
        network_map = mapped[offset]
        assert network_map["lambda"] == CONSTRAINED_LAMBDA
        # the map is fed the physical latent, centre + s * region-relative u
        assert np.allclose(regions[2] + LATENT_NOISE_SCALE * entry["z"], network_map["z"])
        assert np.allclose(by_t[t]["sample"], network_map["x"])


def test_the_first_constrained_latent_comes_from_the_guidance_phase(fake_policy, monkeypatch):
    image, start_t, goal_t, start, goal = _inputs()
    sampler = _sampler(fake_policy)
    regions = square_regions(2, LENGTH, start, goal, 2.0)
    _, mapped, stepped, _ = _run_with_spies(sampler, image, start_t, goal_t, regions, monkeypatch)

    z_start, z_goal, _, _ = sampler._endpoint_latents(start, goal, regions)
    # the switch step re-noises the guidance clean estimate, so the latent handed to
    # the first constrained step is the one that step starts from
    carried = stepped[STEPS - SWITCH_T]["z"]
    assert np.allclose(mapped[0]["z"][:, 1:-1],
                       regions[2][:, 1:-1] + LATENT_NOISE_SCALE * carried[:, 1:-1])
    assert np.allclose(mapped[0]["z"][:, 0], z_start)
    assert np.allclose(mapped[0]["z"][:, -1], z_goal)


def test_the_final_decode_happens_once_after_the_loop(fake_policy, monkeypatch):
    image, start_t, goal_t, start, goal = _inputs()
    sampler = _sampler(fake_policy)
    regions = square_regions(2, LENGTH, start, goal, 2.0)
    result, mapped, stepped, _ = _run_with_spies(sampler, image, start_t, goal_t, regions, monkeypatch)

    z_start, z_goal, _, _ = sampler._endpoint_latents(start, goal, regions)
    expected = stepped[-1]["z_next"].copy()
    expected[:, 0, :] = z_start
    expected[:, -1, :] = z_goal
    final = mapped[-1]
    assert final["lambda"] == CONSTRAINED_LAMBDA
    # the interior is region-relative and rescaled; the endpoints keep their physical latent
    assert np.allclose(final["z"][:, 1:-1],
                       regions[2][:, 1:-1] + LATENT_NOISE_SCALE * expected[:, 1:-1])
    assert np.allclose(final["z"][:, 0], z_start)
    assert np.allclose(final["z"][:, -1], z_goal)
    assert np.allclose(final["x"], result["trajectory"])


def test_clean_estimate_is_clipped_only_when_asked(fake_policy):
    sampler = _sampler(fake_policy)
    z = np.zeros((1, LENGTH, 2))
    eps = np.full((1, LENGTH, 2), 1.0e3)
    plain = sampler._x0_from_eps(z, eps, 50)
    clipped = sampler._x0_from_eps(z, eps, 50, clip=CLIP_SAMPLE_RANGE)
    assert np.abs(plain).max() > CLIP_SAMPLE_RANGE
    assert np.allclose(clipped, np.clip(plain, -CLIP_SAMPLE_RANGE, CLIP_SAMPLE_RANGE))


def test_guidance_steps_clip_the_clean_estimate_and_constrained_steps_do_not(fake_policy, monkeypatch):
    image, start_t, goal_t, start, goal = _inputs()
    sampler = _sampler(fake_policy)
    regions = square_regions(2, LENGTH, start, goal, 2.0)
    _, _, stepped, _ = _run_with_spies(sampler, image, start_t, goal_t, regions, monkeypatch)

    guidance = [entry for entry in stepped if entry["t"] >= SWITCH_T]
    constrained = [entry for entry in stepped if entry["t"] < SWITCH_T]
    assert len(guidance) == GUIDANCE_STEPS
    assert all(entry["clip_x0"] == CLIP_SAMPLE_RANGE for entry in guidance)
    assert len(constrained) == STEPS - GUIDANCE_STEPS
    assert all(entry["clip_x0"] is None for entry in constrained)


def test_the_guide_is_the_clipped_clean_estimate(fake_policy, monkeypatch):
    """A large predicted noise must not push the guide outside the unit box."""
    image, start_t, goal_t, start, goal = _inputs()
    sampler = _sampler(fake_policy)
    regions = square_regions(2, LENGTH, start, goal, 2.0)

    def big_eps(sample, t, obs_cond, regions_arg, gate, side):
        return torch.full_like(sample, 50.0)

    monkeypatch.setattr(sampler, "_policy_noise", big_eps)
    result = sampler.sample(image=image, start=start_t, goal=goal_t, seed=0,
                            region_provider=lambda guide, dev: regions)
    assert np.abs(result["guide"]).max() <= CLIP_SAMPLE_RANGE + 1e-12


def test_baseline_mode_applies_the_final_posterior_step(fake_policy, monkeypatch):
    """The plain loop steps at t = 0 as well, exactly like the original DiPPeR."""
    image, start_t, goal_t, start, goal = _inputs()
    sampler = _sampler(fake_policy)
    stepped = []
    real_step = sampler._ddpm_step

    def spy_step(latent, eps, t, rng, clip_x0=None, noise_scale=1.0):
        out = real_step(latent, eps, t, rng, clip_x0=clip_x0, noise_scale=noise_scale)
        stepped.append((int(t), np.asarray(out, dtype=np.float64).copy()))
        return out

    monkeypatch.setattr(sampler, "_ddpm_step", spy_step)
    result = sampler.sample(image=image, start=start_t, goal=goal_t, seed=0, mode="baseline")
    assert len(stepped) == STEPS
    assert [t for t, _ in stepped] == list(range(STEPS - 1, -1, -1))
    assert np.allclose(stepped[-1][1][:, 1:-1], result["trajectory"][:, 1:-1])


class _FixedNoise:
    """A stand-in generator so the injected posterior noise is exactly known."""

    def __init__(self, value: float):
        self.value = float(value)

    def standard_normal(self, size):
        return np.full(size, self.value, dtype=np.float64)


def test_guidance_step_matches_the_original_dipper_scheduler(fake_policy):
    """The guidance phase must reproduce DDPMScheduler.step with clip_sample=True."""
    from safety_diffusion.models.gauge_policy import add_dipper_to_path

    add_dipper_to_path()
    from dipper.schedule import DDPMSchedule

    schedule = DDPMSchedule.squaredcos_cap_v2(STEPS)
    sampler = GaugeSampler(fake_policy,
                           alphas_cumprod=np.asarray(schedule.alphas_cumprod, dtype=np.float64),
                           num_timesteps=STEPS, device="cpu")
    assert schedule.clip_sample is True
    assert schedule.clip_sample_range == CLIP_SAMPLE_RANGE

    rng = np.random.default_rng(0)
    latent = rng.standard_normal((2, LENGTH, 2))
    eps = rng.standard_normal((2, LENGTH, 2))
    noise = np.ones((2, LENGTH, 2), dtype=np.float64)

    unclipped_differs = False
    for t in (99, 80, 40, 1, 0):
        expected = schedule.step(
            torch.as_tensor(eps, dtype=torch.float32),
            torch.as_tensor(latent, dtype=torch.float32),
            t, t - 1,
            noise=torch.as_tensor(noise, dtype=torch.float32),
        ).numpy().astype(np.float64)
        got = sampler._ddpm_step(latent, eps, t, _FixedNoise(1.0), clip_x0=CLIP_SAMPLE_RANGE)
        assert np.allclose(got, expected, atol=1e-4), t
        plain = sampler._ddpm_step(latent, eps, t, _FixedNoise(1.0))
        unclipped_differs = unclipped_differs or not np.allclose(plain, expected, atol=1e-4)
    assert unclipped_differs, "the clip must actually change the guidance posterior"



def test_baseline_mode_never_inverse_maps(fake_policy, monkeypatch):
    import safety_diffusion.training.inference as inference

    def boom(*args, **kwargs):
        raise AssertionError("baseline mode must not use the Gauge inverse map")

    monkeypatch.setattr(inference, "inverse_map", boom)
    image, start_t, goal_t, start, goal = _inputs()
    sampler = _sampler(fake_policy)
    result = sampler.sample(image=image, start=start_t, goal=goal_t, seed=0, mode="baseline")
    assert np.isfinite(result["trajectory"]).all()
    assert np.allclose(result["trajectory"][:, 0], start, atol=0.0)
    assert np.allclose(result["trajectory"][:, -1], goal, atol=0.0)
