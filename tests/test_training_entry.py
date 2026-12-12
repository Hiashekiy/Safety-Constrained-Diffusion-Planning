"""Minimal training entry: batching, mini-batches, saving and reloading the branch."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from safety_diffusion.data.gauge_dataset import GaugePolygonSample
from safety_diffusion.gauge import (CONSTRAINED_LAMBDA, GUIDANCE_STEPS, LATENT_NOISE_SCALE,
                                    NUM_TIMESTEPS, constrained_timesteps, diffusion_schedule,
                                    gauge_values)
from safety_diffusion.models import GaugeDiPPERPolicy
from safety_diffusion.training import TrainConfig, collate_samples, train, train_step
from safety_diffusion.training.noise_step import build_gauge_step

from conftest import FAKE_SCALES, FakeBasePolicy, square_regions

LENGTH = 160


def _policy() -> GaugeDiPPERPolicy:
    return GaugeDiPPERPolicy(FakeBasePolicy(), scales=FAKE_SCALES)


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


def _sample(edges: int) -> GaugePolygonSample:
    """One synthetic sample with a chosen number of halfspaces per region."""
    start = np.array([-0.5, -0.4])
    goal = np.array([0.5, 0.4])
    A, bias, centre, mask = square_regions(1, LENGTH, start, goal, 0.5)
    A, bias, centre, mask = A[0], bias[0], centre[0], mask[0]
    if edges > 4:
        pad = edges - 4
        A = np.concatenate([A, np.zeros((LENGTH, pad, 2))], axis=1)
        bias = np.concatenate([bias, np.zeros((LENGTH, pad))], axis=1)
        mask = np.concatenate([mask, np.zeros((LENGTH, pad), dtype=bool)], axis=1)
    u = np.linspace(0.0, 1.0, LENGTH)[:, None]
    gt = start * (1.0 - u) + goal * u
    g = gauge_values(gt, centre, A, bias, mask)
    margin = 1.0 - g
    return GaugePolygonSample(
        occupancy=np.zeros((100, 100, 3), dtype=np.float32),
        blocked=np.zeros((100, 100), dtype=np.uint8),
        start=start, goal=goal, gt_trajectory=gt, guide_trajectory=gt,
        A=A, bias=bias, mask=mask, centre=centre,
        kinds=["original"] * LENGTH,
        gt_inside_margin=margin, valid_mask=margin > 0.0,
        sample_valid=bool((margin > 0.0).all()),
        stations_m=np.zeros((80, 2)), diagnostics={},
    )


def test_collate_pads_samples_with_different_edge_counts():
    batch = collate_samples([_sample(4), _sample(7), _sample(5)])
    assert batch["A"].shape == (3, LENGTH, 7, 2)
    assert batch["bias"].shape == (3, LENGTH, 7)
    assert batch["mask"].shape == (3, LENGTH, 7)
    assert not batch["mask"][0, :, 4:].any()
    assert np.all(batch["A"][0, :, 4:] == 0.0)
    assert np.all(batch["bias"][0, :, 4:] == 0.0)
    # the widest sample keeps its own four real edges and its own padding rows
    assert batch["mask"][1, :, :4].all()
    assert not batch["mask"][1, :, 4:].any()
    assert batch["mask"][2, :, :4].all()
    assert not batch["mask"][2, :, 5:].any()


def test_padded_edges_do_not_change_the_gauge():
    narrow = _sample(4)
    wide = _sample(9)
    g_narrow = gauge_values(narrow.gt_trajectory, narrow.centre, narrow.A, narrow.bias, narrow.mask)
    g_wide = gauge_values(wide.gt_trajectory, wide.centre, wide.A, wide.bias, wide.mask)
    assert np.allclose(g_narrow, g_wide)


def test_train_step_updates_only_the_side_branch():
    policy = _policy()
    policy.freeze_base()
    policy.train()
    base_before = {k: v.clone() for k, v in policy.base.state_dict().items()}
    side_before = {k: v.clone() for k, v in policy.state_dict().items() if not k.startswith("base.")}

    optimizer = torch.optim.Adam(list(policy.trainable_parameters()), lr=1e-2)
    batch = _batch()
    alphas = diffusion_schedule(100)["alphas_cumprod"]
    stats = train_step(policy, optimizer, batch, alphas_cumprod=alphas,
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


def test_build_gauge_step_rejects_a_non_100_step_schedule():
    batch = _batch(batch=1)
    with pytest.raises(ValueError, match="100 diffusion steps"):
        build_gauge_step(batch["gt"], batch["A"], batch["bias"], batch["centre"], batch["mask"],
                         np.array([50]), np.linspace(0.5, 0.99, 20),
                         rng=np.random.default_rng(0))


def test_build_gauge_step_rejects_guidance_timesteps():
    """The guidance steps run the frozen base network alone, so they are not trained."""
    batch = _batch(batch=1)
    alphas = diffusion_schedule(NUM_TIMESTEPS)["alphas_cumprod"]
    for t in (NUM_TIMESTEPS - 1, NUM_TIMESTEPS - GUIDANCE_STEPS):
        with pytest.raises(ValueError, match="constrained phase"):
            build_gauge_step(batch["gt"], batch["A"], batch["bias"], batch["centre"], batch["mask"],
                             np.array([t]), alphas, rng=np.random.default_rng(0))


def test_build_gauge_step_uses_the_fixed_lambda_one():
    batch = _batch(batch=1)
    alphas = diffusion_schedule(NUM_TIMESTEPS)["alphas_cumprod"]
    step = build_gauge_step(batch["gt"], batch["A"], batch["bias"], batch["centre"], batch["mask"],
                            np.array([40]), alphas, rng=np.random.default_rng(0))
    assert step.polygon_gate.tolist() == [1.0]
    assert np.isfinite(step.sample).all()
    assert np.isfinite(step.latent).all()
    assert step.diagnostics["latent_abs_max"] > 0.0


def test_train_step_samples_only_constrained_timesteps():
    policy = _policy()
    policy.freeze_base()
    policy.train()
    optimizer = torch.optim.Adam(list(policy.trainable_parameters()), lr=1e-3)
    batch = _batch()
    alphas = diffusion_schedule(NUM_TIMESTEPS)["alphas_cumprod"]
    rng = np.random.default_rng(0)
    allowed = set(constrained_timesteps().tolist())
    for _ in range(6):
        stats = train_step(policy, optimizer, batch, alphas, rng, device="cpu")
        assert set(stats["timestep"]) <= allowed
        assert all(t <= NUM_TIMESTEPS - GUIDANCE_STEPS - 1 for t in stats["timestep"])


def test_train_rejects_a_non_100_step_configuration(tmp_path):
    with pytest.raises(ValueError, match="100 diffusion steps"):
        train(TrainConfig(checkpoint="unused", output_dir=tmp_path, steps=1, num_timesteps=20),
              samples=[_sample(4)])


def test_train_runs_mini_batches_and_saves_a_reloadable_branch(tmp_path, monkeypatch):
    created = []

    def _from_checkpoint(cls, checkpoint, device="cpu", side_checkpoint=None, **kwargs):
        policy = cls(FakeBasePolicy(), scales=FAKE_SCALES)
        created.append(policy)
        return policy

    monkeypatch.setattr(GaugeDiPPERPolicy, "from_checkpoint", classmethod(_from_checkpoint))

    samples = [_sample(4), _sample(7), _sample(5)]
    summary = train(TrainConfig(checkpoint="unused", output_dir=tmp_path, steps=4, batch_size=2),
                    samples=samples)

    assert summary["samples"] == 3
    assert summary["batch_size"] == 2
    assert len(summary["steps"]) == 4
    assert all(len(step["batch"]) == 2 for step in summary["steps"])
    assert all(np.isfinite(step["loss"]) for step in summary["steps"])
    side_path = tmp_path / "gauge_side_branch.pt"
    assert side_path.is_file()

    assert summary["schedule"]["guidance_steps"] == GUIDANCE_STEPS
    assert summary["constrained_lambda"] == CONSTRAINED_LAMBDA
    assert "lambda_max" not in summary

    trained = created[-1]
    fresh = _policy()
    assert fresh.load_side_branch(side_path) is None
    for name, tensor in trained.state_dict().items():
        if not name.startswith("base."):
            assert torch.allclose(fresh.state_dict()[name], tensor), name


def test_train_uses_the_official_optimizer_recipe(tmp_path, monkeypatch):
    """AdamW, weight decay 1e-6 and a cosine schedule after a warmup."""
    def _from_checkpoint(cls, checkpoint, device="cpu", side_checkpoint=None, **kwargs):
        return cls(FakeBasePolicy(), scales=FAKE_SCALES)

    monkeypatch.setattr(GaugeDiPPERPolicy, "from_checkpoint", classmethod(_from_checkpoint))

    summary = train(TrainConfig(checkpoint="unused", output_dir=tmp_path, steps=4, batch_size=2,
                               learning_rate=1e-4, warmup_steps=2),
                    samples=[_sample(4), _sample(7)])

    assert summary["optimizer"]["type"] == "AdamW"
    assert summary["optimizer"]["weight_decay"] == 1e-6
    assert summary["optimizer"]["warmup_steps"] == 2
    assert summary["optimizer"]["lr_schedule"] == "cosine_with_warmup"
    assert summary["optimizer"]["ema"] is False

    rates = [step["learning_rate"] for step in summary["steps"]]
    assert rates[0] == pytest.approx(0.0)        # first step of the warmup
    assert rates[1] == pytest.approx(5e-5)       # one step into a two-step warmup
    assert rates[2] == pytest.approx(1e-4)       # warmup finished, decay not started
    assert rates[3] < rates[2]                   # cosine decay has begun


def test_cosine_warmup_factor_shape():
    from safety_diffusion.training.train import cosine_warmup_factor

    assert cosine_warmup_factor(0, 500, 1000) == 0.0
    assert cosine_warmup_factor(250, 500, 1000) == pytest.approx(0.5)
    assert cosine_warmup_factor(500, 500, 1000) == pytest.approx(1.0)
    assert cosine_warmup_factor(1000, 500, 1000) == pytest.approx(0.0, abs=1e-12)
    # a run shorter than the warmup never leaves the ramp
    assert cosine_warmup_factor(3, 500, 10) == pytest.approx(3 / 500)


def test_load_side_branch_rejects_base_and_unknown_parameters(tmp_path):
    policy = _policy()
    good = {name: tensor.detach().clone()
            for name, tensor in policy.state_dict().items() if not name.startswith("base.")}

    with_base = tmp_path / "with_base.pt"
    torch.save({"state_dict": {**good, "base.timestep_scale": torch.zeros(1)},
                "latent_noise_scale": LATENT_NOISE_SCALE}, with_base)
    with pytest.raises(ValueError, match="base"):
        policy.load_side_branch(with_base)

    unknown = tmp_path / "unknown.pt"
    torch.save({"state_dict": {**good, "bogus": torch.zeros(1)},
                "latent_noise_scale": LATENT_NOISE_SCALE}, unknown)
    with pytest.raises(ValueError, match="unexpected"):
        policy.load_side_branch(unknown)

    incomplete = tmp_path / "incomplete.pt"
    trimmed = dict(list(good.items())[:-1])
    torch.save({"state_dict": trimmed, "latent_noise_scale": LATENT_NOISE_SCALE}, incomplete)
    with pytest.raises(ValueError, match="missing"):
        policy.load_side_branch(incomplete)


def test_side_branch_checkpoint_carries_no_lambda_metadata(tmp_path):
    """The Gauge scale is fixed at 1, so there is no lambda_max to reuse at inference."""
    policy = _policy()
    path = policy.save_side_branch(tmp_path / "side.pt")
    payload = torch.load(str(path), map_location="cpu", weights_only=True)
    assert "lambda_max" not in payload
    assert set(payload) == {"state_dict", "latent_noise_scale"}
    assert payload["latent_noise_scale"] == pytest.approx(LATENT_NOISE_SCALE)
    assert _policy().load_side_branch(path) is None


def test_loading_the_side_branch_leaves_the_base_untouched(tmp_path):
    policy = _policy()
    base_before = {k: v.clone() for k, v in policy.base.state_dict().items()}
    path = policy.save_side_branch(tmp_path / "side.pt")
    other = _policy()
    with torch.no_grad():
        for parameter in other.base.parameters():
            parameter.add_(1.0)
    other.load_side_branch(path)
    for name, tensor in policy.base.state_dict().items():
        assert torch.equal(tensor, base_before[name]), name
