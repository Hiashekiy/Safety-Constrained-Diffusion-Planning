"""The Gauge map and the Polygon-FiLM branch must switch on together."""

from __future__ import annotations

import numpy as np
import pytest

from safety_diffusion.gauge.mapping import forward_map, inverse_map
from safety_diffusion.gauge.schedule import (CONTRACTION_END, GUIDANCE_STEPS, NUM_TIMESTEPS,
                                             gauge_scale_code, lambda_of, polygon_gate)

LAMBDA_MAX = 68.7


def _square(half_width: float = 1.0, length: int = 3):
    """Axis-aligned square regions around the origin, one per trajectory index."""
    centre = np.zeros((1, length, 2))
    normals = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
    A = np.tile(normals, (1, length, 1, 1))
    bias = np.einsum("bnmk,bnk->bnm", A, centre) + half_width
    mask = np.ones((1, length, 4), dtype=bool)
    return A, bias, centre, mask


def test_lambda_is_infinite_while_the_branch_is_gated_off():
    for n in range(0, GUIDANCE_STEPS + 1):
        assert polygon_gate(n) == 0.0
        assert lambda_of(n, LAMBDA_MAX) == float("inf")


def test_lambda_reaches_the_design_value_when_the_gate_is_one():
    for n in range(CONTRACTION_END, NUM_TIMESTEPS):
        assert polygon_gate(n) == 1.0
        assert lambda_of(n, LAMBDA_MAX) == pytest.approx(1.0)


def test_lambda_decreases_monotonically_over_the_contraction():
    lam = [lambda_of(n, LAMBDA_MAX) for n in range(GUIDANCE_STEPS + 1, NUM_TIMESTEPS)]
    assert all(np.isfinite(value) for value in lam)
    # the gate saturates at n = CONTRACTION_END - 1, so lambda is 1 from there on
    plateau = CONTRACTION_END - 1
    strict = [lambda_of(n, LAMBDA_MAX) for n in range(GUIDANCE_STEPS + 1, plateau + 1)]
    assert all(later < earlier for earlier, later in zip(strict, strict[1:]))
    assert all(lambda_of(n, LAMBDA_MAX) == pytest.approx(1.0)
               for n in range(plateau, NUM_TIMESTEPS))


def test_map_strength_never_exceeds_the_gate():
    """The compression of a point with g = 1 is 1 / lambda and must stay below m_P."""
    for n in range(GUIDANCE_STEPS + 1, NUM_TIMESTEPS):
        strength = 1.0 / lambda_of(n, LAMBDA_MAX)
        assert strength <= polygon_gate(n) + 1e-12


def test_map_is_the_identity_at_the_switch():
    A, bias, centre, mask = _square()
    points = np.array([[[0.2, -0.3], [2.5, 1.5], [-4.0, 0.5]]])
    lam = lambda_of(GUIDANCE_STEPS, LAMBDA_MAX)
    assert np.allclose(forward_map(points, centre, A, bias, lam, mask), points)
    back, stats = inverse_map(points, centre, A, bias, lam, mask, strict=False)
    assert stats.valid
    assert np.allclose(back, points)


def test_map_compression_grows_with_the_gate():
    A, bias, centre, mask = _square(length=1)
    point = np.array([[[2.0, 0.0]]])          # g = 2, outside the region
    distances = []
    for n in (11, 20, 30, 50, 70, 89):
        moved = forward_map(point, centre, A, bias, lambda_of(n, LAMBDA_MAX), mask)
        distances.append(float(np.linalg.norm(moved - centre)))
    assert all(later < earlier for earlier, later in zip(distances, distances[1:]))
    assert distances[-1] == pytest.approx(2.0 / 3.0)     # lambda = 1, g = 2
    # the plateau keeps the design value
    for n in (90, 99):
        moved = forward_map(point, centre, A, bias, lambda_of(n, LAMBDA_MAX), mask)
        assert float(np.linalg.norm(moved - centre)) == pytest.approx(2.0 / 3.0)


def test_scale_code_is_inactive_while_the_map_is_the_identity():
    for n in range(0, GUIDANCE_STEPS + 1):
        assert gauge_scale_code(n, LAMBDA_MAX) == (0.0, 0.0)
    for n in range(GUIDANCE_STEPS + 1, NUM_TIMESTEPS):
        ell, active = gauge_scale_code(n, LAMBDA_MAX)
        assert active == 1.0
        assert np.isfinite(ell)
