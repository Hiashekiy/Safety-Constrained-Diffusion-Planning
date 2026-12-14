"""Unit tests for the planar geometry helpers of the corridor package.

The helpers are the only place where halfspace arithmetic, the Chebyshev LP and
obstacle overlap are decided, so each test pins one convention: unit normals,
empty and zero-area intersections, degenerate input, and the strict separation
property the FIRI bridge relies on.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from safety_diffusion.corridor import geometry2d as geo                     # noqa: E402
from safety_diffusion.geometry.halfspaces import GeometryError              # noqa: E402

SQUARE_A = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
SQUARE_B = np.ones(4)


def _square(lo, hi):
    """Halfspaces of an axis-aligned rectangle."""
    return SQUARE_A.copy(), np.array([hi[0], -lo[0], hi[1], -lo[1]])


def test_halfspaces_are_normalised():
    A, bias = geo.as_halfspaces(np.array([[2.0, 0.0], [0.0, -3.0]]), np.array([4.0, 6.0]))
    assert np.allclose(A, np.array([[1.0, 0.0], [0.0, -1.0]]))
    assert np.allclose(bias, np.array([2.0, 2.0]))


def test_duplicate_constraints_do_not_change_the_polygon():
    A = np.vstack([SQUARE_A, SQUARE_A[:2]])
    bias = np.concatenate([SQUARE_B, SQUARE_B[:2]])
    vertices = geo.polygon_from_halfspaces(A, bias)
    assert vertices is not None
    assert np.isclose(geo.polygon_from_halfspaces(SQUARE_A, SQUARE_B).__len__(), len(vertices))
    assert np.isclose(abs(geo.chebyshev_inradius(A, bias) - 1.0), 0.0, atol=1e-9)


def test_intersection_of_two_overlapping_squares():
    A = np.vstack([SQUARE_A, SQUARE_A])
    bias = np.concatenate([SQUARE_B, np.array([2.0, 0.0, 1.0, 0.0])])
    vertices = geo.polygon_from_halfspaces(A, bias)
    assert vertices is not None
    assert np.allclose(vertices.min(axis=0), [0.0, 0.0])
    assert np.allclose(vertices.max(axis=0), [1.0, 1.0])


def test_disjoint_halfspaces_have_no_polygon():
    A = np.vstack([SQUARE_A, SQUARE_A])
    bias = np.concatenate([SQUARE_B, np.array([5.0, -3.0, 1.0, 1.0])])
    assert geo.polygon_from_halfspaces(A, bias) is None


def test_boundary_contact_is_not_an_interior_intersection():
    A = np.vstack([SQUARE_A, SQUARE_A])
    bias = np.concatenate([SQUARE_B, np.array([3.0, -1.0, 1.0, 1.0])])
    assert geo.polygon_from_halfspaces(A, bias) is None
    assert geo.chebyshev_ball(A, bias) is None


def test_degenerate_input_is_rejected():
    assert geo.polygon_from_halfspaces(np.zeros((2, 2)), np.zeros(2)) is None
    assert geo.polygon_from_halfspaces(np.array([[1.0, 0.0], [-1.0, 0.0]]), np.ones(2)) is None
    with pytest.raises(GeometryError):
        geo.as_halfspaces(np.zeros((2, 2)), np.zeros(2))
    with pytest.raises(GeometryError):
        geo.hull_of_points(np.array([[0.0, 0.0], [1.0, 1.0]]))


def test_chebyshev_centre_of_a_rectangle_and_a_strip():
    A, bias = _square((-0.8, -1.0), (1.2, 1.0))
    centre, radius = geo.chebyshev_ball(A, bias)
    assert np.allclose(centre, [0.2, 0.0])
    assert np.isclose(radius, 1.0)
    strip_A = np.array([[0.0, 1.0], [0.0, -1.0]])
    strip_centre, strip_radius = geo.chebyshev_ball(strip_A, np.array([0.5, 0.5]))
    assert np.isclose(strip_radius, 0.5)


def test_halfspaces_and_vertices_round_trip():
    vertices = np.array([[0.0, 0.0], [2.0, 0.0], [2.0, 1.0], [0.0, 1.0]])
    A, bias = geo.polygon_halfspaces(vertices)
    back = geo.polygon_from_halfspaces(A, bias)
    assert back is not None
    assert np.allclose(np.sort(back, axis=0), np.sort(vertices, axis=0))
    assert np.isclose(geo.polygon_inradius(vertices), 0.5)


def test_obstacle_rectangles_are_checked_exactly():
    polygon = geo.polygon_from_halfspaces(SQUARE_A, SQUARE_B)
    mask = np.zeros((4, 4), dtype=bool)
    mask[1, 1] = True                              # inside [-1, 1]^2
    mask[3, 3] = True                              # far outside it
    corners, lo, hi = geo.rects_from_mask(mask, 0.5)
    hits = geo.rects_hitting_polygon(polygon, corners, lo, hi)
    assert len(corners) == 2
    assert list(hits) == [0]
    touching = geo.rects_hitting_polygon(polygon, corners, lo, hi, tol=-1e-9)
    assert list(touching) == [0]
    far = geo.polygon_from_halfspaces(*_square((4.0, 4.0), (5.0, 5.0)))
    assert geo.rects_hitting_polygon(far, corners, lo, hi).size == 0


def test_windowed_mask_only_reads_the_local_roi():
    blocked = np.zeros((20, 20), dtype=bool)
    blocked[5, 5] = True
    blocked[1, 1] = True
    corners, lo, hi = geo.rects_from_mask(blocked, 0.5, window=(4, 7, 4, 7))
    assert len(corners) == 1
    assert np.allclose(lo[0], [2.5, 2.5]) and np.allclose(hi[0], [3.0, 3.0])


def test_projection_and_strict_separation():
    hull = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    point = np.array([2.0, 0.5])
    projection, distance = geo.project_onto_polygon(point, hull)
    assert np.allclose(projection, [1.0, 0.5]) and np.isclose(distance, 1.0)
    normal, offset = geo.separating_plane_through(point, hull)
    assert np.allclose(normal, [1.0, 0.0])
    assert np.isclose(offset, 2.0)
    assert np.all(hull @ normal <= offset + 1e-12)
    assert np.all(hull @ normal < offset - 0.5)
    inside, inside_distance = geo.project_onto_polygon(np.array([0.25, 0.25]), hull)
    assert np.isclose(inside_distance, 0.0)


def test_polygon_overlap_test():
    square = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    overlapping = square + np.array([0.5, 0.5])
    apart = square + np.array([2.0, 2.0])
    assert geo.convex_polygons_intersect(square, overlapping)
    assert not geo.convex_polygons_intersect(square, apart)
    assert not geo.convex_polygons_intersect(square, apart, tol=0.0)

def test_segment_collision_with_a_polygon():
    square = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])
    segment = geo.segment_hits_polygon
    assert segment(np.array([-2.0, 0.0]), np.array([2.0, 0.0]), square)
    assert segment(np.array([-0.5, -0.5]), np.array([-0.2, 0.2]), square)
    assert not segment(np.array([-2.0, 3.0]), np.array([2.0, 3.0]), square)
    assert segment(np.array([-2.0, 1.0]), np.array([2.0, 1.0]), square)
