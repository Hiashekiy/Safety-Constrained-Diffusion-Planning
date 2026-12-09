"""The sampling loop: endpoints, determinism and argument guards."""

from __future__ import annotations

import numpy as np
import pytest

from conftest import ASSETS, requires_checkpoint
from dipper import estimate_path_steps, evaluate_path, load_cost_map, load_map, plan, plan_global
from dipper.planner import as_condition_image

pytestmark = requires_checkpoint


@pytest.fixture(scope="module")
def sampled(policy, maze):
    start, goal = maze["reference"][0], maze["reference"][-1]
    first = plan(policy, maze["image"], start, goal, spec=maze["spec"], seed=0)
    second = plan(policy, maze["image"], start, goal, spec=maze["spec"], seed=1)
    return {"seed0": first, "seed1": second, "start": start, "goal": goal}


def test_path_shape_and_endpoints(sampled, maze):
    result = sampled["seed0"]
    assert result.path.shape == (160, 2)
    assert result.normalized.shape == (160, 2)
    assert np.allclose(result.path[0], sampled["start"], atol=1e-5)
    assert np.allclose(result.path[-1], sampled["goal"], atol=1e-5)
    assert np.abs(result.normalized).max() <= 1.0 + 1e-6
    assert result.condition_image.shape == (100, 100, 3)
    assert result.seed == 0


def test_same_seed_reproduces_identical_path(sampled, policy, maze):
    again = plan(policy, maze["image"], sampled["start"], sampled["goal"], spec=maze["spec"], seed=0)
    assert np.array_equal(again.path, sampled["seed0"].path)


def test_sampling_stays_out_of_walls_on_the_training_distribution_map(policy, maze):
    result = plan(policy, maze["image"], maze["reference"][0], maze["reference"][-1], spec=maze["spec"], seed=0)
    metrics = evaluate_path(result.path, maze["cost"], spec=maze["spec"])
    assert metrics.collision_fraction < 0.05


def test_batched_sampling_and_auto_path_steps_achieve_zero_collision(policy, maze):
    steps = estimate_path_steps(
        maze["reference"][0], maze["reference"][-1], cost_map=maze["cost"], spec=maze["spec"]
    )
    assert steps % 4 == 0 and 16 <= steps <= 160
    result = plan(
        policy,
        maze["image"],
        maze["reference"][0],
        maze["reference"][-1],
        spec=maze["spec"],
        path_steps=None,
        num_samples=8,
        seed=0,
        cost_map=maze["cost"],
    )
    assert result.candidates is not None and result.candidates.shape[0] == 8
    metrics = evaluate_path(result.path, maze["cost"], spec=maze["spec"])
    assert metrics.collision_fraction == 0.0


def test_invalid_path_steps_is_rejected(policy, maze):
    with pytest.raises(ValueError, match="multiple of 4"):
        plan(policy, maze["image"], (0.0, 0.0), (1.0, 1.0), path_steps=50, diffusion_steps=2)
    with pytest.raises(ValueError, match="multiple of 4"):
        plan(policy, maze["image"], (0.0, 0.0), (1.0, 1.0), path_steps=4, diffusion_steps=2)


def test_plan_global_handles_long_maze_trajectory(policy):
    from dipper import MapSpec

    spec = MapSpec()
    map_path = ASSETS / "samples" / "maze_occu_1831.png"
    cost = load_cost_map(map_path, spec=spec)
    image = load_map(map_path, spec=spec)
    ref = np.load(ASSETS / "samples" / "maze_1831_traj_11.npy").astype("float64").T
    result = plan_global(policy, image, ref[0], ref[-1], spec=spec, num_samples=8, seed=0, cost_map=cost)
    metrics = evaluate_path(result.path, cost, spec=spec)
    assert metrics.collision_fraction < 0.02
    assert np.allclose(result.path[0], ref[0], atol=1e-4)
    assert np.allclose(result.path[-1], ref[-1], atol=1e-4)


def test_different_seed_changes_the_path(sampled):
    assert not np.allclose(sampled["seed0"].path, sampled["seed1"].path, atol=1e-3)


def test_too_many_diffusion_steps_is_rejected(policy, maze):
    with pytest.raises(ValueError):
        plan(policy, maze["image"], (0.0, 0.0), (1.0, 1.0), diffusion_steps=101)


def test_path_steps_and_frames(policy, maze):
    result = plan(
        policy,
        maze["image"],
        (0.0, 0.0),
        (1.0, 1.0),
        path_steps=32,
        diffusion_steps=3,
        seed=4,
        keep_frames=True,
    )
    assert result.path.shape == (32, 2)
    assert len(result.frames) == 3
    assert np.allclose(result.frames[-1], result.normalized)


def test_condition_image_accepts_a_flat_grid(maze):
    flat = maze["cost"]
    image = as_condition_image(flat)
    assert image.shape == (100, 100, 3)
    assert image[..., 0] == pytest.approx(flat)
    with pytest.raises(ValueError):
        as_condition_image(np.zeros((10, 10, 4), dtype=np.float32))
