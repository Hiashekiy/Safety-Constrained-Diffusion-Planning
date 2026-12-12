"""Equality checks for the batched geometry against the scalar reference.

The batched helpers exist only for speed: every number they return must match the
per-region implementation bit for bit, otherwise a sample would drift whenever the
fast path and the fallback disagree.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "third_party" / "iris_region"))

from safety_diffusion.geometry import batch as gb                     # noqa: E402
from safety_diffusion.geometry import regions as gr                  # noqa: E402
from safety_diffusion.geometry.halfspaces import (area, centroid, halfspaces_from_vertices,
                                                  ordered_ring, vertices_of_halfspaces)  # noqa: E402
from iris_region.common.rays import cast_rays, cast_rays_batch       # noqa: E402


def _random_polygon(rng, faces=6):
    """A bounded convex polygon: stars of random radius around the origin."""
    angles = np.sort(np.arange(faces) * 2.0 * np.pi / faces
                     + rng.uniform(-0.2, 0.2, size=faces))
    radii = 2.0 + rng.uniform(0.0, 0.2, size=faces)
    points = np.stack([radii * np.cos(angles), radii * np.sin(angles)], axis=1)
    A, bias = halfspaces_from_vertices(points)
    # The canonical ring is the one rebuilt from the halfspaces, so the comparison
    # below exercises the batch helper rather than the rounding of a second rebuild.
    ring = vertices_of_halfspaces(A, bias)
    return A, bias, centroid(ring), ring


class _Region:
    """Minimal stand-in for an adapter region."""

    def __init__(self, A, bias, centre, vertices):
        self.A = A
        self.bias = bias
        self.centre = centre
        self.vertices = vertices


def test_batched_ray_cast_matches_the_scalar_walk():
    rng = np.random.default_rng(0)
    for shape in ((128, 128), (64, 64), (40, 64)):
        for density in (0.0, 0.05, 0.3, 0.7, 1.0):
            stack = (rng.random((4,) + shape) < density).astype(np.uint8)
            origin = (0.5 * shape[1], 0.5 * shape[0])
            _, got = cast_rays_batch(stack, origin=origin, num_rays=32)
            _, want = cast_rays_batch(stack[:0], origin=origin, num_rays=32)
            want = np.stack([cast_rays(m, origin=origin, num_rays=32)[1] for m in stack])
            assert np.array_equal(got, want)


def test_batched_vertices_and_centroids_match_the_scalar_helpers():
    rng = np.random.default_rng(1)
    polygons = [_random_polygon(rng, faces=int(rng.integers(5, 9))) for _ in range(12)]
    A_pad, bias_pad, counts = gb.pad_halfspaces([(A, bias) for A, bias, _, _ in polygons])
    vertices, vertex_counts = gb.vertices_from_halfspaces_batch(A_pad, bias_pad, counts)
    centres, signed, ok = gb.centroids_batch(vertices, vertex_counts)
    areas = gb.areas_batch(vertices, vertex_counts)
    for i, (A, bias, want_centre, want_vertices) in enumerate(polygons):
        assert vertex_counts[i] == len(want_vertices)
        assert np.array_equal(vertices[i, :vertex_counts[i]], want_vertices)
        assert np.array_equal(centres[i], want_centre)
        assert areas[i] == area(want_vertices)
        assert ok[i]
        assert signed[i] != 0.0


def test_batched_halfspaces_from_vertices_match_the_scalar_helper():
    rng = np.random.default_rng(2)
    polygons = [_random_polygon(rng, faces=int(rng.integers(5, 9))) for _ in range(10)]
    vertices, counts = gb.pad_points([v for _, _, _, v in polygons])
    A, bias, edges, ok = gb.halfspaces_from_vertices_batch(vertices, counts)
    for i, (_, _, _, v) in enumerate(polygons):
        want_A, want_bias = halfspaces_from_vertices(v)
        assert ok[i] and edges[i] == len(want_A)
        assert np.array_equal(A[i, :edges[i]], want_A)
        assert np.array_equal(bias[i, :edges[i]], want_bias)


def test_batched_sequence_matches_the_scalar_sequence():
    rng = np.random.default_rng(3)
    regions = [_Region(*_random_polygon(rng, faces=int(rng.integers(5, 9))))
               for _ in range(gr.ORIGINAL_REGION_COUNT)]
    stations = np.stack([rng.uniform(1.0, 9.0, size=2) for _ in regions])
    blocked = np.zeros((100, 100), dtype=np.uint8)
    fast = gr.build_region_sequence(regions, length=160, on_invalid="raise",
                                    stations_m=stations, blocked=blocked,
                                    resolution_m=0.1, centre_rule="centroid")
    slow = gr._build_region_sequence_scalar(regions, length=160, on_invalid="raise",
                                           stations_m=stations, blocked=blocked,
                                           resolution_m=0.1, centre_rule="centroid")
    assert np.array_equal(fast.A, slow.A)
    assert np.array_equal(fast.bias, slow.bias)
    assert np.array_equal(fast.mask, slow.mask)
    assert np.array_equal(fast.centre, slow.centre)
    assert np.array_equal(fast.radius, slow.radius)
    assert np.array_equal(fast.offsets, slow.offsets)
    assert fast.kinds == slow.kinds
    assert fast.diagnostics == slow.diagnostics

def test_batched_patches_match_the_per_station_crop():
    from safety_diffusion.sampling.ray_iris_adapter import RayIRISAdapter

    adapter = RayIRISAdapter(crop_m=2.0, patch_size=128, device="cpu")
    rng = np.random.default_rng(4)
    blocked = (rng.random((100, 100)) < 0.15).astype(np.uint8)
    centres = np.stack([rng.uniform(0.2, 9.8, size=2) for _ in range(20)])
    # Stations near the border exercise the "outside the map is blocked" rule.
    centres[:4] = np.array([[0.05, 0.05], [9.95, 9.95], [0.05, 9.95], [9.95, 0.05]])
    want = np.stack([adapter.patch(blocked, 0.1, c) for c in centres])
    got = gb.patches_batch(blocked, 0.1, centres, adapter.crop_m, adapter.patch_size)
    assert np.array_equal(got, want)
