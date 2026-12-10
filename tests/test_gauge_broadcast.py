"""Lambda broadcasting of the Gauge forward and inverse maps."""

from __future__ import annotations

import numpy as np
import pytest

from safety_diffusion.gauge import broadcast_lambda, forward_map, inverse_map

from conftest import square_regions

B, N = 2, 160


def _regions(batch: int = B, length: int = N, half_width: float = 0.4):
    rng = np.random.default_rng(123)
    start = rng.uniform(-0.7, 0.7, size=(batch, 2))
    goal = rng.uniform(-0.7, 0.7, size=(batch, 2))
    return square_regions(batch, length, start, goal, half_width), start, goal


def _interior_points(centre: np.ndarray, half_width: float, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    offset = rng.uniform(-0.8, 0.8, size=centre.shape) * half_width
    return centre + offset


def test_scalar_lambda_shared_by_every_sample_and_point():
    (A, bias, centre, mask), _, _ = _regions()
    z = _interior_points(centre, 0.4)
    out = forward_map(z, centre, A, bias, 3.0, mask)
    expected = centre + (z - centre) / (1.0 + np.max(np.abs(z - centre), axis=-1) / 0.4 / 3.0)[..., None]
    assert np.allclose(out, expected)


def test_per_sample_lambda_matches_explicit_broadcast():
    (A, bias, centre, mask), _, _ = _regions()
    z = _interior_points(centre, 0.4, seed=1)
    lam = np.array([2.0, 9.0])
    per_sample = forward_map(z, centre, A, bias, lam, mask)
    explicit = np.stack([
        forward_map(z[0:1], centre[0:1], A[0:1], bias[0:1], 2.0, mask[0:1])[0],
        forward_map(z[1:2], centre[1:2], A[1:2], bias[1:2], 9.0, mask[1:2])[0],
    ])
    assert np.allclose(per_sample, explicit)
    assert not np.allclose(per_sample[0], forward_map(z[0:1], centre[0:1], A[0:1], bias[0:1], 9.0, mask[0:1])[0])


def test_per_sample_column_lambda_equals_vector_form():
    (A, bias, centre, mask), _, _ = _regions()
    z = _interior_points(centre, 0.4, seed=2)
    vector = forward_map(z, centre, A, bias, np.array([2.0, 9.0]), mask)
    column = forward_map(z, centre, A, bias, np.array([[2.0], [9.0]]), mask)
    assert np.allclose(vector, column)


def test_per_point_lambda_is_applied_pointwise():
    (A, bias, centre, mask), _, _ = _regions()
    z = _interior_points(centre, 0.4, seed=3)
    lam = np.linspace(2.0, 9.0, N)[None, :].repeat(B, axis=0)
    per_point = forward_map(z, centre, A, bias, lam, mask)
    for b in range(B):
        for i in (0, 57, 159):
            single = forward_map(z[b:b + 1, i:i + 1], centre[b:b + 1, i:i + 1],
                                 A[b:b + 1, i:i + 1], bias[b:b + 1, i:i + 1],
                                 float(lam[b, i]), mask[b:b + 1, i:i + 1])
            assert np.allclose(per_point[b, i], single[0, 0])


@pytest.mark.parametrize("lam", [5.0, np.array([2.0, 9.0]), np.array([[2.0], [9.0]])])
def test_forward_inverse_round_trip(lam):
    (A, bias, centre, mask), _, _ = _regions()
    z = _interior_points(centre, 0.4, seed=4)
    x, stats = inverse_map(z, centre, A, bias, lam, mask)
    assert stats.valid
    back = forward_map(x, centre, A, bias, lam, mask)
    assert np.abs(back - z).max() < 1e-9


def test_per_point_round_trip():
    (A, bias, centre, mask), _, _ = _regions()
    z = _interior_points(centre, 0.4, seed=5)
    lam = np.linspace(2.0, 9.0, N)[None, :].repeat(B, axis=0)
    x, stats = inverse_map(z, centre, A, bias, lam, mask)
    assert stats.valid
    assert np.abs(forward_map(x, centre, A, bias, lam, mask) - z).max() < 1e-9


@pytest.mark.parametrize("batch", [1, 2, 5])
def test_other_batch_sizes(batch):
    (A, bias, centre, mask), _, _ = _regions(batch=batch)
    z = _interior_points(centre, 0.4, seed=6)
    lam = np.linspace(2.0, 9.0, batch)
    x, stats = inverse_map(z, centre, A, bias, lam, mask)
    assert stats.valid
    assert np.abs(forward_map(x, centre, A, bias, lam, mask) - z).max() < 1e-9


def test_unbatched_call_accepts_per_point_lambda():
    (A, bias, centre, mask), _, _ = _regions(batch=1)
    A, bias, centre, mask = A[0], bias[0], centre[0], mask[0]
    z = _interior_points(centre, 0.4, seed=7)
    lam = np.linspace(2.0, 9.0, N)
    x, stats = inverse_map(z, centre, A, bias, lam, mask)
    assert stats.valid
    assert np.abs(forward_map(x, centre, A, bias, lam, mask) - z).max() < 1e-9


def test_unsupported_shapes_raise():
    (A, bias, centre, mask), _, _ = _regions()
    z = _interior_points(centre, 0.4, seed=8)
    with pytest.raises(ValueError):
        forward_map(z, centre, A, bias, np.array([1.0, 2.0, 3.0]), mask)
    with pytest.raises(ValueError):
        forward_map(z, centre, A, bias, np.zeros((B, N + 1)), mask)
    with pytest.raises(ValueError):
        inverse_map(z, centre, A, bias, np.zeros((B, N, 1)), mask)


def test_nan_input_is_reported_as_an_invalid_inverse_mapping():
    (A, bias, centre, mask), _, _ = _regions()
    z = _interior_points(centre, 0.4, seed=9)
    z[0, 5, 0] = np.nan
    out, stats = inverse_map(z, centre, A, bias, 5.0, mask, strict=False)
    assert stats.valid is False
    assert [0, 5] in stats.invalid_indices
    assert np.isnan(out[0, 5, 0])
    with pytest.raises(FloatingPointError):
        inverse_map(z, centre, A, bias, 5.0, mask, strict=True)


def test_nan_input_is_reported_even_when_lambda_is_infinite():
    (A, bias, centre, mask), _, _ = _regions()
    z = _interior_points(centre, 0.4, seed=10)
    z[1, 7, 1] = np.nan
    _, stats = inverse_map(z, centre, A, bias, np.inf, mask, strict=False)
    assert stats.valid is False
    assert [1, 7] in stats.invalid_indices


@pytest.mark.parametrize("lam", [0.0, -1.0, np.nan, -np.inf])
def test_non_positive_lambda_is_rejected(lam):
    (A, bias, centre, mask), _, _ = _regions()
    z = _interior_points(centre, 0.4, seed=11)
    with pytest.raises(ValueError, match="positive"):
        forward_map(z, centre, A, bias, lam, mask)
    with pytest.raises(ValueError, match="positive"):
        inverse_map(z, centre, A, bias, lam, mask)


def test_broadcast_helper_rejects_wrong_rank():
    with pytest.raises(ValueError):
        broadcast_lambda(np.zeros((B, N, 1)), (B, N), batched=True)
    with pytest.raises(ValueError):
        broadcast_lambda(np.zeros(N + 3), (N,), batched=False)
    assert broadcast_lambda(2.0, (B, N), batched=True).shape == (B, N)
