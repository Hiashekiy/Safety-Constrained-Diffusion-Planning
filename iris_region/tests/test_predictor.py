"""The unified predictor: API shape, the trajectory entry and the Region invariants.

Contract gate 3 lives here: a 100x100 map with 80 stations must come back as 80 Regions
with positive area and the station inside. The metric conversion is checked against the
documented rule, not against itself.
"""
import math
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from iris_region import Region, RegionError, load_predictor

RESOLUTION = 0.25
CROP_METRES = 2.0
PATCH_SIZE = 128


def build_map(size=100):
    """100x100 occupancy with a wall border and two interior blocks.

    The blocks sit in the gaps of the station lattice below (lattice cells are at 12,
    21.5, 31, 40.5, 50, 59.5, 69, 78.5, 88), so every station stands on a free cell. A
    station inside an obstacle is not a safe-region question, so the map must not contain
    one.
    """
    occupancy = np.zeros((size, size), dtype=np.uint8)
    occupancy[0, :] = 1
    occupancy[-1, :] = 1
    occupancy[:, 0] = 1
    occupancy[:, -1] = 1
    occupancy[44:47, 44:47] = 1
    occupancy[74:77, 24:27] = 1
    return occupancy


def station_positions(count=80):
    """count stations on a regular lattice inside the free part of the 25 m map."""
    side = int(math.ceil(math.sqrt(count)))
    xs = np.linspace(3.0, 22.0, side)
    ys = np.linspace(3.0, 22.0, side)
    positions = np.array([(x, y) for y in ys for x in xs], dtype=float)
    return positions[:count]


@pytest.fixture(scope="module")
def occupancy():
    grid = build_map()
    for x, y in station_positions(80):
        cell = (int(y / RESOLUTION), int(x / RESOLUTION))
        assert grid[cell] == 0, "station %r stands on an obstacle" % ((x, y),)
    return grid


@pytest.fixture(scope="module")
def positions():
    return station_positions()


@pytest.mark.parametrize("algorithm", ["free_center", "ray_center"])
def test_load_predictor_returns_regions_with_the_contract_fields(algorithm):
    predictor = load_predictor(algorithm=algorithm, device="cpu")
    patches = np.zeros((2, PATCH_SIZE, PATCH_SIZE), dtype=np.uint8)
    patches[:, 0, :] = 1
    regions = predictor.predict_regions(patches, batch_size=2)
    assert len(regions) == 2
    for region in regions:
        assert isinstance(region, Region)
        assert region.algorithm == algorithm
        assert region.center_metres.shape == (2,)
        assert region.semi_axis_major_metres >= region.semi_axis_minor_metres > 0.0
        a_mat, b_vec = region.halfspaces
        assert a_mat.ndim == 2 and a_mat.shape[1] == 2
        assert b_vec.shape == (a_mat.shape[0],)
        assert np.allclose(np.linalg.norm(a_mat, axis=1), 1.0)
        assert region.vertices_metres is not None
        assert region.area_square_metres > 0.0
        assert region.station_inside is True
        assert predictor.predict_regions(patches, batch_size=2)[0].center_cells.shape == (2,)


@pytest.mark.parametrize("algorithm", ["free_center", "ray_center"])
def test_predict_trajectory_returns_one_positive_region_per_station(algorithm, occupancy,
                                                                    positions):
    """Contract gate 3."""
    predictor = load_predictor(algorithm=algorithm, device="cpu")
    regions = predictor.predict_trajectory(occupancy, positions,
                                          resolution_metres_per_cell=RESOLUTION,
                                          crop_metres=CROP_METRES, batch_size=80)
    assert len(regions) == len(positions) == 80
    areas = np.array([region.area_square_metres for region in regions])
    assert np.all(areas > 0.0)
    assert all(region.station_inside for region in regions)
    inside = sum(bool(region.contains(region.center_metres)[0]) for region in regions)
    assert inside == len(regions)
    assert all(region.algorithm == algorithm for region in regions)


@pytest.mark.parametrize("algorithm", ["free_center", "ray_center"])
def test_trajectory_scales_patch_cells_into_metres(algorithm, occupancy, positions):
    predictor = load_predictor(algorithm=algorithm, device="cpu")
    metres_per_cell = 2.0 * CROP_METRES / PATCH_SIZE
    regions = predictor.predict_trajectory(occupancy, positions,
                                          resolution_metres_per_cell=RESOLUTION,
                                          crop_metres=CROP_METRES, batch_size=80)
    for region, station in zip(regions, positions):
        expected = station + (region.center_cells - 0.5 * PATCH_SIZE) * metres_per_cell
        assert np.allclose(region.center_metres, expected)
        assert region.semi_axis_major_metres == pytest.approx(
            region.semi_axis_major_cells * metres_per_cell)
        assert region.semi_axis_minor_metres == pytest.approx(
            region.semi_axis_minor_cells * metres_per_cell)


def test_trajectory_rejects_bad_inputs():
    predictor = load_predictor(algorithm="free_center", device="cpu")
    with pytest.raises(RegionError):
        predictor.predict_trajectory(np.zeros((10, 10, 10), dtype=np.uint8), [[1.0, 1.0]])
    with pytest.raises(RegionError):
        predictor.predict_trajectory(np.zeros((10, 10), dtype=np.uint8), [[1.0, 1.0]],
                                     resolution_metres_per_cell=0.0)


def test_trajectory_handles_an_empty_station_list():
    predictor = load_predictor(algorithm="free_center", device="cpu")
    assert predictor.predict_trajectory(np.zeros((20, 20), dtype=np.uint8), []) == []


def test_region_contains_reports_membership():
    predictor = load_predictor(algorithm="ray_center", device="cpu")
    occupancy = build_map()
    region = predictor.predict_trajectory(occupancy, [[12.5, 12.5]], 0.25, 2.0)[0]
    assert bool(region.contains(region.center_metres)[0])
    assert bool(region.contains(region.vertices_metres).all())
    far = np.array([[region.center_metres[0] + 500.0, region.center_metres[1]]])
    assert not bool(region.contains(far)[0])
    described = region.as_dict()
    assert described["algorithm"] == "ray_center"
    assert described["num_vertices"] >= 3


def test_halfspaces_match_the_vertices():
    predictor = load_predictor(algorithm="free_center", device="cpu")
    occupancy = build_map()
    region = predictor.predict_trajectory(occupancy, [[8.0, 8.0]], 0.25, 2.0)[0]
    a_mat, b_vec = region.halfspaces
    residuals = region.vertices_metres @ a_mat.T - b_vec
    assert float(residuals.max()) < 1e-6


@pytest.mark.parametrize("algorithm", ["free_center", "ray_center"])
def test_batched_region_builder_matches_make_region(algorithm):
    """predict_regions must stay a batched spelling of one make_region per sample."""
    from iris_region.predictor import _regions_from_fits
    from iris_region.region import make_region

    predictor = load_predictor(algorithm=algorithm, device="cpu")
    patches = np.zeros((4, PATCH_SIZE, PATCH_SIZE), dtype=np.uint8)
    patches[:, 0, :] = 1
    patches[0, 50:60, 50:60] = 1
    patches[1, 78:92, 30:70] = 1
    patches[2, 20:100, 96:104] = 1
    fits = predictor._predict_fits(patches, None)
    batched = _regions_from_fits(algorithm, fits, predictor.patch_size, 1.0)

    for fit, region in zip(fits, batched):
        reference = make_region(algorithm, fit.center_cells, fit.semi_axis_a_cells,
                                fit.semi_axis_b_cells, fit.angle_rad, fit.a_mat_cells,
                                fit.b_vec_cells, patch_size=predictor.patch_size,
                                metres_per_cell=1.0)
        assert region.center_metres == pytest.approx(reference.center_metres)
        assert region.semi_axis_major_metres == pytest.approx(reference.semi_axis_major_metres)
        assert region.semi_axis_minor_metres == pytest.approx(reference.semi_axis_minor_metres)
        assert region.angle_rad == pytest.approx(reference.angle_rad)
        assert region.area_square_metres == pytest.approx(reference.area_square_metres, rel=1e-12)
        assert region.station_inside == reference.station_inside
        a_mat, b_vec = region.halfspaces
        ref_a, ref_b = reference.halfspaces
        assert np.array_equal(a_mat, ref_a) and np.array_equal(b_vec, ref_b)
        # Both rings start at an arbitrary hull vertex, so compare them as point sets.
        assert np.allclose(np.sort(region.vertices_metres, axis=0),
                           np.sort(reference.vertices_metres, axis=0), atol=1e-9)


def test_cli_predict_and_evaluate_run():
    from iris_region.cli import main

    dataset = os.path.join(ROOT, "data", "iris-dataset", "splits", "test_iris.npz")
    if not os.path.isfile(dataset):
        pytest.skip("test split not installed")
    assert main(["predict", "--algorithm", "free_center", "--dataset", dataset,
                 "--limit", "2"]) == 0
    assert main(["evaluate", "--algorithm", "free_center", "--split", "test",
                 "--limit", "4"]) == 0


def test_module_entry_point_help():
    result = subprocess.run([sys.executable, "-m", "iris_region", "--help"],
                            cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0
    assert "benchmark" in result.stdout
