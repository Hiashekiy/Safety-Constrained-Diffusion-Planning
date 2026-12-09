"""Polygon Encoder edge features: d is already in unit-box units."""

from __future__ import annotations

import numpy as np
import torch

from safety_diffusion.geometry.halfspaces import to_unit_box
from safety_diffusion.models.polygon_encoder import region_token_inputs

MAP_SIZE_M = 10.0
HALF_WIDTH_M = 5.0


def _metre_square():
    centre_m = np.array([[[1.2, -0.7]]])          # (1, 1, 2) metres in the 0..10 frame
    normals = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
    A = normals[None, None, :, :]
    bias = np.einsum("bnmk,bnk->bnm", A, centre_m) + 0.8
    mask = np.ones((1, 1, 4), dtype=bool)
    return A, bias, centre_m, mask


def test_unit_box_distance_is_metre_distance_over_half_width():
    A, bias, centre_m, _ = _metre_square()
    d_m = bias - np.einsum("bnmk,bnk->bnm", A, centre_m)
    A_n, bias_n, centre_n = to_unit_box(A, bias, centre_m, map_size_m=MAP_SIZE_M)
    d_n = bias_n - np.einsum("bnmk,bnk->bnm", A_n, centre_n)
    assert np.allclose(d_n, d_m / HALF_WIDTH_M)


def test_encoder_third_feature_is_d_n_without_rescaling():
    A, bias, centre_m, mask = _metre_square()
    A_n, bias_n, centre_n = to_unit_box(A, bias, centre_m, map_size_m=MAP_SIZE_M)
    edges = region_token_inputs(
        torch.tensor(A_n), torch.tensor(bias_n), torch.tensor(centre_n), torch.tensor(mask)
    )
    d_n = bias_n - np.einsum("bnmk,bnk->bnm", A_n, centre_n)
    assert np.allclose(edges[..., 2].numpy(), d_n)
    # the removed constant would have shrunk it by 0.2; make sure it is gone
    assert not np.allclose(edges[..., 2].numpy(), d_n * 0.2)
    assert np.allclose(edges[..., 0].numpy(), A_n[..., 0])
    assert np.allclose(edges[..., 1].numpy(), A_n[..., 1])


def test_masked_edges_are_zero():
    A, bias, centre_m, mask = _metre_square()
    A_n, bias_n, centre_n = to_unit_box(A, bias, centre_m, map_size_m=MAP_SIZE_M)
    mask[:, :, 2:] = False
    edges = region_token_inputs(
        torch.tensor(A_n), torch.tensor(bias_n), torch.tensor(centre_n), torch.tensor(mask)
    )
    assert torch.all(edges[:, :, 2:] == 0)
