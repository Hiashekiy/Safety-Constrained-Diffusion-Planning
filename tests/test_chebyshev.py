"""The two-stage Chebyshev centre: largest inscribed circle first, guide point second.

Stage 1 is checked against an independent LP solve and against a dense sweep of
the polygon; stage 2 is checked against a brute-force search over the tightened
centre set `C* = {c : a_j . c <= b_j - r*}`.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import linprog

from safety_diffusion.geometry.chebyshev import chebyshev_centre, max_inscribed_circle, project_onto
from safety_diffusion.geometry.halfspaces import GeometryError, halfspaces_from_vertices

TOL = 1e-9


def _random_polygon(rng: np.random.Generator, count: int = 7) -> tuple[np.ndarray, np.ndarray]:
    angles = np.sort(rng.uniform(0.0, 2.0 * np.pi, count))
    radii = rng.uniform(0.3, 1.0, count)
    points = np.stack([radii * np.cos(angles), radii * np.sin(angles)], axis=1)
    return halfspaces_from_vertices(points)


def _margin(A: np.ndarray, bias: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Smallest boundary distance of every point, negative outside the polygon."""
    return (bias[None, :] - points @ A.T).min(axis=1)


def _lp_radius(A: np.ndarray, bias: np.ndarray) -> float:
    """Stage 1 through an independent LP solver: max r s.t. A c + r <= b."""
    result = linprog(c=[0.0, 0.0, -1.0],
                     A_ub=np.hstack([A, np.ones((len(A), 1))]),
                     b_ub=bias, bounds=[(None, None)] * 3, method="highs")
    assert result.success, result.message
    return float(-result.fun)


def test_stage1_matches_an_independent_lp_solve():
    rng = np.random.default_rng(0)
    for _ in range(40):
        A, bias = _random_polygon(rng)
        centre, radius = max_inscribed_circle(A, bias)
        assert radius == pytest.approx(_lp_radius(A, bias), abs=1e-9)
        assert np.all(A @ centre + radius <= bias + TOL)


def test_no_point_has_a_larger_margin_than_the_stage1_centre():
    rng = np.random.default_rng(1)
    for _ in range(10):
        A, bias = _random_polygon(rng)
        _, radius = max_inscribed_circle(A, bias)
        points = rng.uniform(-1.5, 1.5, size=(4000, 2))
        assert _margin(A, bias, points).max() <= radius + TOL


def test_stage1_radius_of_a_rectangle_is_half_its_short_side():
    A = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
    bias = np.array([4.0, 0.0, 1.0, 0.0])          # x in [0, 4], y in [0, 1]
    _, radius = max_inscribed_circle(A, bias)
    assert radius == pytest.approx(0.5)


def test_stage2_picks_the_centre_of_the_largest_circle_closest_to_the_guide_point():
    A = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
    bias = np.array([4.0, 0.0, 1.0, 0.0])          # C* is the segment y = 0.5, 0.5 <= x <= 3.5

    centre, radius, moved = chebyshev_centre(A, bias, np.array([0.2, 0.9]))
    assert radius == pytest.approx(0.5)
    assert np.allclose(centre, [0.5, 0.5])
    assert moved is True

    centre, _, _ = chebyshev_centre(A, bias, np.array([2.0, 0.4]))
    assert np.allclose(centre, [2.0, 0.5])          # inside C*, so the guide point wins

    centre, _, _ = chebyshev_centre(A, bias, np.array([5.0, 0.5]))
    assert np.allclose(centre, [3.5, 0.5])          # outside, projected onto C*


def test_stage2_keeps_the_stage1_centre_when_it_is_unique():
    A, bias = halfspaces_from_vertices(np.array([[0.0, 0.0], [4.0, 0.0], [0.0, 3.0]]))
    stage1, radius = max_inscribed_circle(A, bias)
    for q in (np.array([0.0, 0.0]), np.array([9.0, 9.0]), np.array([1.0, 0.5])):
        centre, r, moved = chebyshev_centre(A, bias, q)
        assert np.allclose(centre, stage1)
        assert r == pytest.approx(radius)
        assert moved is False


def _boundary_points(A: np.ndarray, rhs: np.ndarray, origin: np.ndarray,
                     rng: np.random.Generator, count: int = 256) -> np.ndarray:
    """Points of `{c : A c <= rhs}` on the ray from `origin` in random directions."""
    directions = rng.normal(size=(count, 2))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    slack = np.maximum(rhs - A @ origin, 0.0)
    denominator = directions @ A.T
    steps = np.where(denominator > 1e-12, slack[None, :] / np.maximum(denominator, 1e-12), np.inf)
    return origin + directions * np.maximum(steps.min(axis=1), 0.0)[:, None]


def test_stage2_is_the_projection_of_the_guide_point_onto_the_tightened_centre_set():
    """`c` is the projection of `q` onto `C*`: `(q - c) . (z - c) <= 0` for every `z` in `C*`."""
    rng = np.random.default_rng(2)
    for _ in range(15):
        A, bias = _random_polygon(rng)
        stage1, radius = max_inscribed_circle(A, bias)
        q = rng.uniform(-1.5, 1.5, size=2)
        centre, _, _ = chebyshev_centre(A, bias, q)
        assert np.all(A @ centre <= bias - radius + TOL)
        samples = np.vstack([stage1[None], _boundary_points(A, bias - radius, stage1, rng)])
        assert np.all((q - centre) @ (samples - centre).T <= 1e-6)
        assert np.linalg.norm(samples - q, axis=1).min() >= np.linalg.norm(centre - q) - TOL


def test_every_offset_of_the_final_centre_is_at_least_the_optimal_radius():
    rng = np.random.default_rng(3)
    for _ in range(25):
        A, bias = _random_polygon(rng)
        q = rng.uniform(-2.0, 2.0, size=2)
        centre, radius, _ = chebyshev_centre(A, bias, q)
        offsets = bias - A @ centre
        assert offsets.min() >= radius - TOL
        assert radius > 0.0


def test_a_guide_point_outside_the_polygon_never_leaves_the_polygon():
    A, bias = halfspaces_from_vertices(np.array([[0.0, 0.0], [2.0, 0.0], [2.0, 1.0], [0.0, 1.0]]))
    centre, radius, _ = chebyshev_centre(A, bias, np.array([10.0, -10.0]))
    assert np.all(A @ centre <= bias + TOL)
    assert (bias - A @ centre).min() >= radius - TOL


def test_projection_falls_back_when_no_candidate_passes():
    A = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
    rhs = np.array([0.0, 0.0, 0.0, 0.0])            # a single point at the origin
    assert np.allclose(project_onto(A, rhs, np.array([1.0, 1.0]), fallback=np.zeros(2)), np.zeros(2))


def test_a_polygon_without_a_usable_interior_is_refused():
    A = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
    sliver = np.array([1.0, 0.0, 1e-9, 0.0])        # 1e-9 m wide
    with pytest.raises(GeometryError, match="no usable interior"):
        chebyshev_centre(A, sliver, np.array([0.5, 0.0]))


def test_fewer_than_three_halfspaces_are_refused():
    A = np.array([[1.0, 0.0], [-1.0, 0.0]])
    with pytest.raises(GeometryError, match="at least 3 halfspaces"):
        max_inscribed_circle(A, np.array([1.0, 0.0]))


def test_an_empty_polygon_is_refused():
    """Contradictory halfspaces still admit (c, r) with a negative radius - no centre exists."""
    A = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
    bias = np.array([0.0, -1.0, 1.0, 1.0])          # x <= 0 and x >= 1 at the same time
    with pytest.raises(GeometryError, match="no interior"):
        max_inscribed_circle(A, bias)


def test_mismatched_shapes_are_refused():
    with pytest.raises(GeometryError, match=r"\(m, 2\)"):
        max_inscribed_circle(np.zeros((4, 3)), np.zeros(4))
