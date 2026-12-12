"""Map pairing, map conditioning and the GT-guide policy on the real dataset."""

from __future__ import annotations

import numpy as np
import pytest

import csv
from pathlib import Path

from safety_diffusion.data import DEFAULT_DATA_DIR, InvalidMapPairError, MazeDataset
from safety_diffusion.data.traj_map import BLOCKED_COST, wall_hits
from safety_diffusion.sampling import NeuralIRISAdapter

pytestmark = pytest.mark.skipif(
    not DEFAULT_DATA_DIR.is_dir(), reason="maze_10k data directory is not available"
)

SHIFTED = (200, 0)          # pairing CSV: maze_200 traj_0 was planned on maze_199
NEURAL_IRIS_WEIGHTS = (
    DEFAULT_DATA_DIR.parents[2] / "Safety-Constrained Diffusion Planning"
    / "third_party" / "iris_region" / "iris_region" / "assets" / "models" / "free_center.pth"
)


@pytest.fixture(scope="module")
def dataset() -> MazeDataset:
    return MazeDataset()


@pytest.fixture(scope="module")
def adapter():
    pytest.importorskip("src.neural_iris")
    return NeuralIRISAdapter(crop_m=2.0, patch_size=128, device="cpu")


def test_sample_loads_the_paired_map(dataset):
    blocked, traj, pair = dataset.sample(*SHIFTED)
    assert pair[0] == 199
    assert np.array_equal(blocked, dataset.blocked(199))
    assert not np.array_equal(blocked, dataset.blocked(200))
    assert wall_hits(blocked, traj) == 0
    assert wall_hits(dataset.blocked(200), traj) > 0


def test_missing_paired_map_raises_instead_of_falling_back():
    private = MazeDataset()          # not the shared fixture: this one is patched
    private.pair = lambda mid, k: (999999, 0, 0, "shifted")
    with pytest.raises(FileNotFoundError):
        private.sample(0, 0)


def test_condition_image_keeps_the_raw_cost(dataset):
    condition = dataset.condition_image(0)
    cost = dataset.cost(0)
    assert condition.shape == (100, 100, 3)
    assert condition.dtype == np.float32
    assert condition.min() >= 0.0 and condition.max() <= 100.0
    for channel in range(3):
        assert np.array_equal(condition[..., channel], cost)
    # the old convention was a 0/1 free mask; the network must see the cost
    assert condition.max() == 100.0


def test_blocked_stays_binary_for_collision_checks(dataset):
    blocked = dataset.blocked(0)
    assert set(np.unique(blocked).tolist()) <= {0, 1}
    assert np.array_equal(blocked, (dataset.cost(0) >= BLOCKED_COST).astype(np.uint8))


def test_training_sample_uses_the_same_condition_image(dataset, adapter):
    from safety_diffusion.data.gauge_dataset import build_gauge_sample

    sample = build_gauge_sample(0, 0, dataset=dataset, adapter=adapter)
    map_used = sample.diagnostics["map_used"]
    assert np.array_equal(sample.occupancy, dataset.condition_image(map_used))
    assert np.array_equal(sample.blocked, dataset.blocked(map_used))


def test_gt_guide_is_the_default(dataset, adapter):
    from safety_diffusion.data.gauge_dataset import build_gauge_sample, trajectory_window
    from safety_diffusion.geometry.regions import REGION_LENGTH

    _, traj_m, _ = dataset.sample(0, 0)
    window_m = trajectory_window(traj_m, REGION_LENGTH, 0)
    sample = build_gauge_sample(0, 0, dataset=dataset, adapter=adapter)
    assert sample.diagnostics["guide_is_gt"] is True
    assert np.allclose(sample.guide_trajectory, (window_m + 5.0) / 5.0 - 1.0)
    assert np.allclose(sample.gt_trajectory, (window_m + 5.0) / 5.0 - 1.0)
    assert np.allclose(sample.start, sample.gt_trajectory[0])
    assert np.allclose(sample.goal, sample.gt_trajectory[-1])
    assert np.allclose(sample.start, (traj_m[0] + 5.0) / 5.0 - 1.0)
    assert np.allclose(sample.goal, (traj_m[REGION_LENGTH - 1] + 5.0) / 5.0 - 1.0)


def test_window_keeps_the_original_step(dataset, adapter):
    """The GT is cut, not resampled: the dataset's ~0.05 m step survives."""
    from safety_diffusion.data.gauge_dataset import build_gauge_sample
    from safety_diffusion.geometry.regions import REGION_LENGTH

    _, traj_m, _ = dataset.sample(0, 0)
    sample = build_gauge_sample(0, 0, dataset=dataset, adapter=adapter)
    assert sample.gt_trajectory.shape == (REGION_LENGTH, 2)
    steps = np.linalg.norm(np.diff(sample.gt_trajectory * 5.0, axis=0), axis=1)
    expected = np.linalg.norm(np.diff(traj_m[:REGION_LENGTH], axis=0), axis=1)
    assert np.allclose(steps, expected)
    assert sample.diagnostics["window_step_mean_m"] == pytest.approx(float(expected.mean()))
    assert sample.diagnostics["window_length"] == REGION_LENGTH
    assert sample.diagnostics["trajectory_points"] == len(traj_m)


def test_region_centres_are_two_stage_chebyshev_centres(dataset, adapter):
    """Original regions and overlaps alike: largest inscribed circle, guide point as tie break."""
    from safety_diffusion.data.gauge_dataset import build_gauge_sample
    from safety_diffusion.geometry.chebyshev import chebyshev_centre

    sample = build_gauge_sample(0, 0, dataset=dataset, adapter=adapter,
                               centre_rule="chebyshev_guide")
    stations = sample.stations_m / 5.0            # metres [-5, 5] -> unit box
    assert sample.diagnostics["centre_rule"] == "chebyshev_guide"
    assert sample.diagnostics["chebyshev_radius_min"] > 0.0
    assert np.allclose(sample.centre[-1], sample.centre[-2])

    for k in (0, 1, 2, 40, 157, 158):
        q = stations[k // 2] if k % 2 == 0 else 0.5 * (stations[k // 2] + stations[k // 2 + 1])
        edges = sample.mask[k]
        centre, radius, _ = chebyshev_centre(sample.A[k][edges], sample.bias[k][edges], q)
        assert np.allclose(sample.centre[k], centre, atol=1e-9)
        offsets = sample.bias[k][edges] - sample.A[k][edges] @ centre
        assert offsets.min() >= radius - 1e-9

    # every centre of the whole sequence keeps a strictly positive margin
    offsets = sample.bias - np.einsum("nmk,nk->nm", sample.A, sample.centre)
    assert float(offsets[sample.mask].min()) > 0.0


def test_region_centres_default_to_the_area_centroid(dataset, adapter):
    """The training sample builder takes the centroid of every polygon by default."""
    from safety_diffusion.data.gauge_dataset import build_gauge_sample
    from safety_diffusion.geometry.halfspaces import centroid, vertices_of_halfspaces

    sample = build_gauge_sample(0, 0, dataset=dataset, adapter=adapter)
    assert sample.diagnostics["centre_rule"] == "centroid"
    assert sample.diagnostics["radius_kind"] == "centroid_margin"
    for k in (0, 1, 2, 40, 157, 158):
        edges = sample.mask[k]
        expected = centroid(vertices_of_halfspaces(sample.A[k][edges], sample.bias[k][edges]))
        assert np.allclose(sample.centre[k], expected, atol=1e-9)
        offsets = sample.bias[k][edges] - sample.A[k][edges] @ expected
        assert offsets.min() > 0.0
    assert np.allclose(sample.centre[-1], sample.centre[-2])


def _first_short_pair(dataset):
    from safety_diffusion.geometry.regions import REGION_LENGTH

    pairing = Path(__file__).resolve().parents[1] / "data" / "traj_map_pairing.csv"
    with pairing.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["status"] == "unresolved":
                continue
            mid, k = int(row["map_in_name"]), int(row["traj_index"])
            if len(dataset.trajectory(mid, k)) < REGION_LENGTH:
                return mid, k
    raise AssertionError("the pairing table has no trajectory shorter than the window")


def test_short_trajectory_is_rejected(dataset, adapter):
    """A trajectory that cannot supply 160 points is refused, never stretched."""
    from safety_diffusion.data.gauge_dataset import TrajectoryTooShortError, build_gauge_sample

    mid, k = _first_short_pair(dataset)
    with pytest.raises(TrajectoryTooShortError):
        build_gauge_sample(mid, k, dataset=dataset, adapter=adapter)


def _first_unresolved_pair():
    pairing = Path(__file__).resolve().parents[1] / "data" / "traj_map_pairing.csv"
    with pairing.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["status"] == "unresolved":
                return int(row["map_in_name"]), int(row["traj_index"])
    raise AssertionError("the pairing table has no unresolved row")


def test_unresolved_pairing_is_rejected():
    from safety_diffusion.data.gauge_dataset import build_gauge_sample

    mid, k = _first_unresolved_pair()
    with pytest.raises(InvalidMapPairError):
        build_gauge_sample(mid, k)


def test_out_of_map_points_count_as_hits():
    blocked = np.zeros((100, 100), dtype=np.uint8)
    pts = np.array([[0.0, 0.0], [6.0, 0.0], [-6.0, 0.0]])
    assert wall_hits(blocked, pts) == 2
    assert wall_hits(blocked, np.array([[0.0, 0.0]])) == 0


def test_explicit_guide_is_used_and_endpoints_stay_gt(dataset, adapter):
    from safety_diffusion.data.gauge_dataset import build_gauge_sample
    from safety_diffusion.geometry.regions import REGION_LENGTH

    _, traj_m, _ = dataset.sample(0, 0)
    guide_m = traj_m + 0.05
    sample = build_gauge_sample(0, 0, dataset=dataset, adapter=adapter, guide_trajectory=guide_m)
    assert sample.diagnostics["guide_is_gt"] is False
    # the explicit guide is cut to the same window the GT covers
    assert np.allclose(sample.guide_trajectory, (guide_m[:REGION_LENGTH] + 5.0) / 5.0 - 1.0)
    assert np.allclose(sample.start, (traj_m[0] + 5.0) / 5.0 - 1.0)
    assert np.allclose(sample.goal, (traj_m[REGION_LENGTH - 1] + 5.0) / 5.0 - 1.0)
