"""Tests that need no checkpoints: map conventions, the corridor frame, the guards."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from gauge_planner import load_occupancy
from gauge_planner.corridor import Corridor
from gauge_planner.mapio import OccupancyMap
from gauge_planner.planner import GaugePlanner, PlanError


def _grid() -> np.ndarray:
    grid = np.zeros((100, 100), dtype=np.float32)
    grid[10:20, 5:15] = 100.0          # rows 10..19 -> y in [-4.0, -3.0), cols 5..14 -> x in [-4.5, -3.5)
    return grid


def test_map_values_become_cells_in_the_dataset_frame():
    occupancy = load_occupancy(_grid())
    assert occupancy.blocked.sum() == 100
    assert occupancy.span_m == pytest.approx(10.0)
    assert occupancy.bounds == (-5.0, -5.0, 5.0, 5.0)
    assert occupancy.is_free((-4.0, -2.5))      # row 25, one metre above the block
    assert not occupancy.is_free((-4.0, -3.5))  # row 15, inside the block
    assert occupancy.condition.shape == (100, 100, 3)
    assert float(occupancy.condition.max()) == pytest.approx(100.0)


def test_nearest_free_reports_how_far_the_repair_is():
    occupancy = load_occupancy(_grid())
    free, distance = occupancy.nearest_free((-4.0, -3.5))
    assert free is not None
    assert occupancy.is_free(free)
    assert distance < 1.0


def test_corridor_origin_moves_polygons_without_scaling():
    region = SimpleNamespace(kind="original", radius=0.5,
                             centre=np.array([6.5, 6.5]),
                             vertices=np.array([[6.0, 6.0], [7.0, 6.0], [7.0, 7.0], [6.0, 7.0]]),
                             A=np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]]),
                             bias=np.array([7.0, -6.0, 7.0, -6.0]))
    units = (np.zeros((1, 4, 2)), np.zeros((1, 4)), np.zeros((1, 2)), np.ones((1, 4), dtype=bool))
    corridor = Corridor.from_sequence(SimpleNamespace(regions=[region]),
                                      stations_m=np.zeros((1, 2)), unit_arrays=units,
                                      scale=1.0, origin=(-5.0, -5.0))
    shifted = corridor.regions[0]
    assert np.allclose(shifted.centre_m, [1.5, 1.5])
    assert np.allclose(shifted.vertices_m.min(axis=0), [1.0, 1.0])
    assert shifted.contains(np.array([[1.5, 1.5]]))[0]
    assert not shifted.contains(np.array([[6.5, 6.5]]))[0]
    assert shifted.area_m2 == pytest.approx(1.0)


def test_corridor_scale_turns_pipeline_metres_into_real_metres():
    """scale=10 with origin=(0, 0): a 1 pipeline-m square becomes a 10 m square at 10 m."""
    region = SimpleNamespace(kind="original", radius=0.5,
                             centre=np.array([1.5, 1.5]),
                             vertices=np.array([[1.0, 1.0], [2.0, 1.0], [2.0, 2.0], [1.0, 2.0]]),
                             A=np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]]),
                             bias=np.array([2.0, -1.0, 2.0, -1.0]))
    units = (np.zeros((1, 4, 2)), np.zeros((1, 4)), np.zeros((1, 2)), np.ones((1, 4), dtype=bool))
    corridor = Corridor.from_sequence(SimpleNamespace(regions=[region]),
                                      stations_m=np.zeros((1, 2)), unit_arrays=units,
                                      scale=10.0, origin=(0.0, 0.0))
    scaled = corridor.regions[0]
    assert np.allclose(scaled.centre_m, [15.0, 15.0])
    assert scaled.area_m2 == pytest.approx(100.0)
    assert scaled.radius_m == pytest.approx(5.0)
    assert scaled.contains(np.array([[15.0, 15.0]]))[0]
    assert not scaled.contains(np.array([[25.0, 15.0]]))[0]


def test_guard_refuses_a_blocked_endpoint():
    occupancy = load_occupancy(_grid())
    planner = GaugePlanner(device="cpu")
    with pytest.raises(PlanError, match="blocked cell"):
        planner._validate(occupancy, np.array([-4.0, -3.9]), np.array([0.0, 0.0]))
    with pytest.raises(PlanError, match="outside the map"):
        planner._validate(occupancy, np.array([9.0, 0.0]), np.array([0.0, 0.0]))


def test_a_coarse_map_is_planned_at_its_own_scale():
    """A 100x100 map with 1 m cells is a 100 m field: accepted, with scale 10."""
    occupancy = OccupancyMap(blocked=np.zeros((100, 100), dtype=np.uint8),
                             cost=np.zeros((100, 100), dtype=np.float32),
                             condition=np.zeros((100, 100, 3), dtype=np.float32),
                             resolution_m=1.0, origin_m=(0.0, 0.0))
    planner = GaugePlanner(device="cpu")
    planner._validate(occupancy, np.array([10.0, 10.0]), np.array([90.0, 90.0]))
    assert occupancy.span_m == pytest.approx(100.0)
    assert occupancy.scale == pytest.approx(10.0)


def test_guard_refuses_a_non_square_map():
    occupancy = OccupancyMap(blocked=np.zeros((100, 50), dtype=np.uint8),
                             cost=np.zeros((100, 50), dtype=np.float32),
                             condition=np.zeros((100, 50, 3), dtype=np.float32))
    planner = GaugePlanner(device="cpu")
    with pytest.raises(PlanError, match="square map"):
        planner._validate(occupancy, np.array([0.0, 0.0]), np.array([1.0, 1.0]))
