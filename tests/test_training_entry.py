"""Minimal training entry: batching, mini-batches, saving and reloading the branch."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from safety_diffusion.data.gauge_dataset import GaugePolygonSample
from safety_diffusion.gauge import diffusion_schedule, gauge_values
from safety_diffusion.models import GaugeDiPPERPolicy
from safety_diffusion.training import TrainConfig, collate_samples, train, train_step
from safety_diffusion.training.noise_step import build_gauge_step

from conftest import FAKE_SCALES, FakeBasePolicy, square_regions

LENGTH = 180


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
        stations_m=np.zeros((90, 2)), diagnostics={},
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


def test_build_gauge_step_rejects_a_non_100_step_schedule():
    batch = _batch(batch=1)
    with pytest.raises(ValueError, match="100 diffusion steps"):
        build_gauge_step(batch["gt"], batch["A"], batch["bias"], batch["centre"], batch["mask"],
                         np.array([50]), 8.0, np.linspace(0.5, 0.99, 20),
                         rng=np.random.default_rng(0))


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

    trained = created[-1]
    fresh = _policy()
    restored_lambda = fresh.load_side_branch(side_path)
    assert restored_lambda == pytest.approx(summary["lambda_max"])
    for name, tensor in trained.state_dict().items():
        if not name.startswith("base."):
            assert torch.allclose(fresh.state_dict()[name], tensor), name


def test_load_side_branch_rejects_base_and_unknown_parameters(tmp_path):
    policy = _policy()
    good = {name: tensor.detach().clone()
            for name, tensor in policy.state_dict().items() if not name.startswith("base.")}

    with_base = tmp_path / "with_base.pt"
    torch.save({"state_dict": {**good, "base.timestep_scale": torch.zeros(1)}, "lambda_max": 1.0},
               with_base)
    with pytest.raises(ValueError, match="base"):
        policy.load_side_branch(with_base)

    unknown = tmp_path / "unknown.pt"
    torch.save({"state_dict": {**good, "bogus": torch.zeros(1)}, "lambda_max": 1.0}, unknown)
    with pytest.raises(ValueError, match="unexpected"):
        policy.load_side_branch(unknown)

    incomplete = tmp_path / "incomplete.pt"
    trimmed = dict(list(good.items())[:-1])
    torch.save({"state_dict": trimmed, "lambda_max": 1.0}, incomplete)
    with pytest.raises(ValueError, match="missing"):
        policy.load_side_branch(incomplete)


def test_side_branch_requires_a_valid_lambda_max(tmp_path):
    policy = _policy()
    with pytest.raises(ValueError):
        policy.save_side_branch(tmp_path / "none.pt", lambda_max=None)
    with pytest.raises(ValueError):
        policy.save_side_branch(tmp_path / "zero.pt", lambda_max=0.0)
    with pytest.raises(ValueError):
        policy.save_side_branch(tmp_path / "inf.pt", lambda_max=float("inf"))

    good = {name: tensor.detach().clone()
            for name, tensor in policy.state_dict().items() if not name.startswith("base.")}
    without = tmp_path / "without_lambda.pt"
    torch.save({"state_dict": good}, without)
    with pytest.raises(ValueError, match="lambda_max"):
        policy.load_side_branch(without)


def test_loading_the_side_branch_leaves_the_base_untouched(tmp_path):
    policy = _policy()
    base_before = {k: v.clone() for k, v in policy.base.state_dict().items()}
    path = policy.save_side_branch(tmp_path / "side.pt", lambda_max=12.5)
    other = _policy()
    with torch.no_grad():
        for parameter in other.base.parameters():
            parameter.add_(1.0)
    other.load_side_branch(path)
    for name, tensor in policy.base.state_dict().items():
        assert torch.equal(tensor, base_before[name]), name
