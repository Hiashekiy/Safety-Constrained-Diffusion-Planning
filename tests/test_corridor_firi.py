"""Tests for the 2D FIRI bridge, following the plan's ten required cases.

Each case pins one property the corridor depends on: the seed hull stays inside
the returned polytope, every obstacle point sits outside it, the obstacle margin
and rectangle refinement keep the region clear of blocked cells, and the failure
codes fire instead of returning an unverified region.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from safety_diffusion.corridor.config import CorridorConfig, CorridorError, FailureCode  # noqa: E402
from safety_diffusion.corridor.firi2d import firi_2d                              # noqa: E402
from safety_diffusion.corridor.geometry2d import (chebyshev_inradius,            # noqa: E402
                                                  points_inside, polygon_from_halfspaces,
                                                  rects_from_mask, rects_hitting_polygon)
from safety_diffusion.corridor.mvie2d import max_volume_inscribed_ellipse        # noqa: E402

BOX_NORMALS = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])


def _box(lo, hi):
    """Halfspaces of an axis-aligned box in the corridor's row order."""
    return BOX_NORMALS.copy(), np.array([hi[0], -lo[0], hi[1], -lo[1]])


def _square(cx, cy, half):
    return np.array([[cx - half, cy - half], [cx + half, cy - half],
                     [cx + half, cy + half], [cx - half, cy + half]])


def _hull_is_contained(result, hull, tol=1e-9):
    return bool(np.all(points_inside(hull, result.A, result.bias, tol=tol)))


def _outside(result, points):
    """True per point: it violates at least one halfspace, so the region excludes it."""
    return np.any(np.asarray(points, dtype=np.float64) @ result.A.T > result.bias - 1e-9, axis=1)


def test_free_space_keeps_only_the_box():
    config = CorridorConfig()
    hull = _square(0.0, 0.0, 0.2)
    result = firi_2d(hull, np.zeros((0, 2)), _box((-2.0, -2.0), (2.0, 2.0)), config)
    assert result.planes_added == 0
    assert result.ellipse.area > 0.0
    assert _hull_is_contained(result, hull)
    assert np.isclose(chebyshev_inradius(result.A, result.bias), 2.0, atol=1e-6)


def test_obstacles_outside_the_box_are_ignored():
    config = CorridorConfig()
    hull = _square(0.0, 0.0, 0.2)
    points = np.array([[5.0, 5.0], [-6.0, 0.0]])
    result = firi_2d(hull, points, _box((-2.0, -2.0), (2.0, 2.0)), config)
    assert result.planes_added == 0
    assert _hull_is_contained(result, hull)


def test_obstacle_near_the_hull_adds_a_plane():
    config = CorridorConfig()
    hull = _square(0.0, 0.0, 0.2)
    point = np.array([[0.6, 0.0]])
    result = firi_2d(hull, point, _box((-3.0, -3.0), (3.0, 3.0)), config)
    assert result.planes_added == 1
    assert _hull_is_contained(result, hull)
    assert _outside(result, point).all()
    assert result.point_count == 1


def test_obstacle_inside_the_initial_ellipse_is_cut_out():
    config = CorridorConfig()
    hull = _square(0.0, 0.0, 0.1)
    point = np.array([[1.2, 0.0]])
    result = firi_2d(hull, point, _box((-2.0, -2.0), (2.0, 2.0)), config)
    assert result.planes_added >= 1
    assert _outside(result, point).all()
    assert _hull_is_contained(result, hull)


def test_non_axis_aligned_multi_point_seed():
    config = CorridorConfig()
    angle = 0.6
    rotation = np.array([[np.cos(angle), -np.sin(angle)],
                         [np.sin(angle), np.cos(angle)]])
    local = np.array([[-0.3, -0.1], [0.3, -0.1], [0.0, 0.25]])
    hull = local @ rotation.T
    points = np.array([[1.5, 1.5], [-1.6, 1.2]])
    result = firi_2d(hull, points, _box((-2.0, -2.0), (2.0, 2.0)), config)
    assert _hull_is_contained(result, hull)
    assert _outside(result, points).all()


def test_every_seed_vertex_is_contained():
    config = CorridorConfig()
    hull = _square(0.0, 0.0, 0.4)
    points = np.array([[1.0, 0.0], [0.0, 1.1], [-1.2, 0.2], [0.3, -1.3]])
    result = firi_2d(hull, points, _box((-3.0, -3.0), (3.0, 3.0)), config)
    assert np.all(result.A @ hull.T <= result.bias[:, None] + 1e-9)
    assert _outside(result, points).all()


def test_obstacle_inside_the_seed_hull_fails():
    config = CorridorConfig()
    hull = _square(0.0, 0.0, 0.5)
    with pytest.raises(CorridorError) as caught:
        firi_2d(hull, np.array([[0.0, 0.0]]), _box((-2.0, -2.0), (2.0, 2.0)), config)
    assert caught.value.code is FailureCode.SEED_HULL_COLLIDES_WITH_OBSTACLE


def test_narrow_free_space_still_returns_a_convex_region():
    config = CorridorConfig()
    hull = np.array([[-0.01, -0.4], [0.01, -0.4], [0.01, 0.4], [-0.01, 0.4]])
    result = firi_2d(hull, np.zeros((0, 2)), _box((-0.05, -2.0), (0.05, 2.0)), config)
    assert _hull_is_contained(result, hull)
    assert 0.0 < chebyshev_inradius(result.A, result.bias) <= 0.05 + 1e-9
    assert result.ellipse.radii.min() > 0.0


def test_near_collinear_seed_is_accepted_and_degenerate_seed_fails():
    config = CorridorConfig()
    thin = np.array([[-0.5, 0.0], [0.5, 1e-3], [0.5, -1e-3]])
    result = firi_2d(thin, np.zeros((0, 2)), _box((-2.0, -2.0), (2.0, 2.0)), config)
    assert _hull_is_contained(result, thin)
    collinear = np.array([[-0.5, 0.0], [0.0, 0.0], [0.5, 0.0]])
    with pytest.raises(CorridorError) as caught:
        firi_2d(collinear, np.zeros((0, 2)), _box((-2.0, -2.0), (2.0, 2.0)), config)
    assert caught.value.code is FailureCode.FIRI_INITIALIZATION_FAILED


def test_rectangle_refinement_removes_blocked_cells():
    config = CorridorConfig()
    hull = _square(0.0, 0.0, 0.2)
    mask = np.zeros((40, 40), dtype=bool)
    mask[18:22, 24:28] = True                       # a small block at x in [2.4, 2.8]
    corners, lo, hi = rects_from_mask(mask, 0.1)
    result = firi_2d(hull, np.zeros((0, 2)), _box((-2.0, -2.0), (2.0, 2.0)), config,
                     rectangles=(corners, lo, hi))
    assert _hull_is_contained(result, hull)
    assert rects_hitting_polygon(result.vertices, corners, lo, hi, tol=-1e-9).size == 0
    assert chebyshev_inradius(result.A, result.bias) > 0.0


def test_mvie_reports_none_for_an_empty_region():
    config = CorridorConfig()
    A = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
    bias = np.array([-1.0, -1.0, 1.0, 1.0])
    assert polygon_from_halfspaces(A, bias) is None
    assert max_volume_inscribed_ellipse(A, bias, config) is None
