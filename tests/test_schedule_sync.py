"""The two-phase schedule: the Gauge map and the Polygon-FiLM branch switch on together."""

from __future__ import annotations

import numpy as np
import pytest

from safety_diffusion.gauge.mapping import forward_map, inverse_map
from safety_diffusion.gauge.schedule import (CONSTRAINED_LAMBDA, GUIDANCE_STEPS, NUM_TIMESTEPS,
                                             constrained_timesteps, is_guidance, lambda_of,
                                             phase_table, polygon_gate, reverse_index)


def _square(half_width: float = 1.0, length: int = 3):
    """Axis-aligned square regions around the origin, one per trajectory index."""
    centre = np.zeros((1, length, 2))
    normals = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
    A = np.tile(normals, (1, length, 1, 1))
    bias = np.einsum("bnmk,bnk->bnm", A, centre) + half_width
    mask = np.ones((1, length, 4), dtype=bool)
    return A, bias, centre, mask


def test_the_switch_is_the_twentieth_reverse_step():
    assert NUM_TIMESTEPS == 100
    assert GUIDANCE_STEPS == 20
    assert reverse_index(99) == 0
    assert reverse_index(80) == GUIDANCE_STEPS - 1
    assert reverse_index(79) == GUIDANCE_STEPS
    assert is_guidance(GUIDANCE_STEPS - 1)
    assert not is_guidance(GUIDANCE_STEPS)


def test_guidance_phase_is_unconstrained_and_unmodulated():
    for n in range(0, GUIDANCE_STEPS):
        assert is_guidance(n)
        assert polygon_gate(n) == 0.0
        assert lambda_of(n) == float("inf")


def test_constrained_phase_is_pinned_to_lambda_one():
    for n in range(GUIDANCE_STEPS, NUM_TIMESTEPS):
        assert not is_guidance(n)
        assert polygon_gate(n) == 1.0
        assert lambda_of(n) == CONSTRAINED_LAMBDA
    assert CONSTRAINED_LAMBDA == 1.0


def test_lambda_never_varies_inside_a_phase():
    lam = [lambda_of(n) for n in range(NUM_TIMESTEPS)]
    assert set(lam[:GUIDANCE_STEPS]) == {float("inf")}
    assert set(lam[GUIDANCE_STEPS:]) == {CONSTRAINED_LAMBDA}


def test_map_strength_never_exceeds_the_gate():
    """The compression of a point with g = 1 is 1 / lambda and must stay below m_P."""
    for n in range(GUIDANCE_STEPS, NUM_TIMESTEPS):
        assert 1.0 / lambda_of(n) <= polygon_gate(n) + 1e-12


def test_map_is_the_identity_during_guidance():
    A, bias, centre, mask = _square()
    points = np.array([[[0.2, -0.3], [2.5, 1.5], [-4.0, 0.5]]])
    for n in (0, GUIDANCE_STEPS - 1):
        lam = lambda_of(n)
        assert np.allclose(forward_map(points, centre, A, bias, lam, mask), points)
        back, stats = inverse_map(points, centre, A, bias, lam, mask, strict=False)
        assert stats.valid
        assert np.allclose(back, points)


def test_map_is_identical_at_every_constrained_step():
    A, bias, centre, mask = _square(length=1)
    point = np.array([[[2.0, 0.0]]])          # g = 2, outside the region
    moved = [forward_map(point, centre, A, bias, lambda_of(n), mask)
             for n in range(GUIDANCE_STEPS, NUM_TIMESTEPS)]
    assert all(np.allclose(entry, moved[0]) for entry in moved)
    # lambda = 1 and g = 2 compress the point to 2 / 3 of its distance
    assert float(np.linalg.norm(moved[0] - centre)) == pytest.approx(2.0 / 3.0)


def test_training_only_samples_the_constrained_phase():
    timesteps = constrained_timesteps()
    assert timesteps.tolist() == list(range(0, NUM_TIMESTEPS - GUIDANCE_STEPS))
    assert all(reverse_index(int(t)) >= GUIDANCE_STEPS for t in timesteps)
    assert all(polygon_gate(reverse_index(int(t))) == 1.0 for t in timesteps)


def test_phase_table_describes_the_switch():
    table = phase_table()
    assert table["num_timesteps"] == NUM_TIMESTEPS
    assert table["guidance_steps"] == GUIDANCE_STEPS
    assert table["switch_timestep"] == NUM_TIMESTEPS - GUIDANCE_STEPS
    assert table["constrained_lambda"] == CONSTRAINED_LAMBDA
    assert table["gate_guidance"] == 0.0
    assert table["gate_constrained"] == 1.0
