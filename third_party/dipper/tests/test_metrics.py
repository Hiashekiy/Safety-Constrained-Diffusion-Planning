"""Path metrics and clearance."""

from __future__ import annotations

import numpy as np
import pytest

from dipper import MapSpec, clearance_field, evaluate_path, resample_path

SPEC = MapSpec()


def _corridor_with_wall() -> np.ndarray:
    cost = np.zeros((100, 100), dtype=np.float32)
    cost[:, 50] = 100.0
    return cost


def test_resample_spacing_and_endpoints():
    path = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 2.0]])
    points = resample_path(path, 0.25)
    steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
    assert np.allclose(points[0], path[0])
    assert np.allclose(points[-1], path[-1])
    assert steps.max() <= 0.25 + 1e-9
    assert len(points) == pytest.approx(12 + 1)


def test_clearance_is_distance_to_the_nearest_blocked_cell():
    field = clearance_field(_corridor_with_wall(), SPEC)
    assert field[0, 50] == pytest.approx(0.0)
    assert field[0, 40] == pytest.approx(1.0)
    assert field[0, 30] == pytest.approx(2.0)
    assert field[0, 0] == pytest.approx(5.0)


def test_straight_path_in_free_space_has_no_collision():
    cost = np.zeros((100, 100), dtype=np.float32)
    path = np.array([[-3.0, 0.0], [3.0, 0.0]])
    metrics = evaluate_path(path, cost, SPEC)
    assert metrics.collision_fraction == 0.0
    assert metrics.path_length_m == pytest.approx(6.0)
    assert metrics.goal_error_m == pytest.approx(0.0)
    assert metrics.start_error_m == pytest.approx(0.0)


def test_path_through_a_wall_is_a_collision():
    cost = _corridor_with_wall()
    path = np.array([[-1.0, 0.0], [1.0, 0.0]])
    metrics = evaluate_path(path, cost, SPEC)
    assert metrics.collision_fraction > 0.0
    assert metrics.max_cost_along_path == pytest.approx(100.0)
    assert metrics.min_clearance_m == pytest.approx(0.0)


def test_curvature_separates_a_line_from_a_zigzag():
    straight = np.stack([np.linspace(-1, 1, 21), np.zeros(21)], axis=1)
    zigzag = straight + np.stack([np.zeros(21), 0.1 * (np.arange(21) % 2)], axis=1)
    cost = np.zeros((100, 100), dtype=np.float32)
    assert evaluate_path(straight, cost, SPEC).mean_abs_curvature < 1e-6
    assert evaluate_path(zigzag, cost, SPEC).mean_abs_curvature > 0.1
