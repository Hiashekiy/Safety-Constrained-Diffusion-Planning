"""The ellipse-carrying variant of the region builder must not change the regions.

`regions_from_guide_detailed` is the same computation as `regions_from_guide`
plus the per-station Neural-IRIS records the panel draws. These tests pin that
equality and the shape of the extra records against a stand-in adapter.
"""

from __future__ import annotations

import numpy as np
import pytest

from safety_diffusion.sampling.neural_iris_adapter import NeuralIRISRegion
from safety_diffusion.sampling.regions import (regions_from_guide,
                                               regions_from_guide_detailed)

HALF_WIDTH = 0.4


class StubAdapter:
    """One axis-aligned square region (and ellipse) per station."""

    def __init__(self) -> None:
        self.calls = 0

    def infer(self, blocked, centres_m, resolution_m, batch_size=64, on_invalid="raise"):
        from safety_diffusion.geometry.halfspaces import vertices_from_halfspaces

        self.calls += 1
        normals = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
        regions = []
        for index, centre in enumerate(np.asarray(centres_m, dtype=np.float64)):
            centre = np.asarray(centre, dtype=np.float64)
            bias = normals @ centre + HALF_WIDTH
            vertices = vertices_from_halfspaces(normals, bias, centre)
            regions.append(NeuralIRISRegion(
                centre=centre, a=0.5, b=0.3, theta=0.25, A=normals.copy(), bias=bias,
                vertices=vertices, station_covered=True))
        return regions


def _guide() -> np.ndarray:
    x = np.linspace(-4.0, 4.0, 60)
    return np.stack([x, np.full_like(x, -2.0)], axis=1)


def test_detailed_returns_the_same_regions_as_the_plain_builder():
    blocked = np.zeros((100, 100), dtype=np.uint8)
    guide = _guide()

    plain_seq, plain_stations = regions_from_guide(guide, blocked, StubAdapter())
    seq, stations, iris = regions_from_guide_detailed(guide, blocked, StubAdapter())

    assert np.allclose(plain_stations, stations)
    assert np.array_equal(plain_seq.A, seq.A)
    assert np.array_equal(plain_seq.bias, seq.bias)
    assert np.array_equal(plain_seq.centre, seq.centre)
    assert np.array_equal(plain_seq.mask, seq.mask)
    assert plain_seq.kinds == seq.kinds
    assert len(seq) == 160


def test_detailed_returns_one_ellipse_per_station():
    blocked = np.zeros((100, 100), dtype=np.uint8)
    adapter = StubAdapter()
    _, stations, iris = regions_from_guide_detailed(_guide(), blocked, adapter)

    assert adapter.calls == 1
    assert len(iris) == 80 == len(stations)
    for record, station in zip(iris, stations):
        assert np.allclose(record.centre, station + 5.0)
        assert record.a == pytest.approx(0.5)
        assert record.b == pytest.approx(0.3)
        assert record.theta == pytest.approx(0.25)
        assert len(record.vertices) >= 3


def test_detailed_sequence_stays_verifiable():
    blocked = np.zeros((100, 100), dtype=np.uint8)
    seq, _, _ = regions_from_guide_detailed(_guide(), blocked, StubAdapter(),
                                            on_invalid="copy_previous")
    assert seq.valid
    assert seq.diagnostics["radius_kind"] == "centroid_margin"
    assert seq.diagnostics["min_offset"] > 0.0
    assert seq.diagnostics["copied_regions"] == 0

def test_the_centres_are_the_area_centroid_and_its_margin():
    """The centre is the polygon's area centroid and the radius its boundary distance."""
    from safety_diffusion.geometry.halfspaces import centroid

    blocked = np.zeros((100, 100), dtype=np.uint8)
    seq, stations, _ = regions_from_guide_detailed(_guide(), blocked, StubAdapter())

    assert seq.diagnostics["radius_kind"] == "centroid_margin"
    assert seq.diagnostics["min_offset"] > 0.0
    for region in seq.regions[:80]:
        assert np.allclose(region.centre, centroid(region.vertices), atol=1e-9)
        offsets = region.bias - region.A @ region.centre
        assert offsets.min() > 0.0
        assert region.radius == pytest.approx(float(offsets.min()))


class TriangleAdapter:
    """A shape whose incenter differs from its centroid, unlike a square."""

    def infer(self, blocked, centres_m, resolution_m, batch_size=64, on_invalid="raise"):
        from safety_diffusion.geometry.halfspaces import vertices_from_halfspaces

        normals = np.array([[1.0, 0.0], [0.0, 1.0], [-np.sqrt(0.5), -np.sqrt(0.5)]])
        regions = []
        for centre in np.asarray(centres_m, dtype=np.float64):
            centre = np.asarray(centre, dtype=np.float64)
            bias = np.array([centre[0] + 1.2, centre[1] + 0.9, normals[2] @ centre + 0.7])
            vertices = vertices_from_halfspaces(normals, bias, centre)
            regions.append(NeuralIRISRegion(
                centre=centre, a=0.5, b=0.3, theta=0.0, A=normals.copy(), bias=bias,
                vertices=vertices, station_covered=True))
        return regions


def test_the_centroid_margin_undercuts_the_inscribed_circle():
    """A triangle's centroid is not its incenter, so its margin is below the inradius."""
    blocked = np.zeros((100, 100), dtype=np.uint8)
    seq, _, _ = regions_from_guide_detailed(_guide(), blocked, TriangleAdapter())

    for region in seq.regions[:80]:
        vertices = region.vertices
        # a triangle's area centroid is the mean of its vertices
        assert np.allclose(region.centre, vertices.mean(axis=0), atol=1e-9)
        offsets = region.bias - region.A @ region.centre
        assert offsets.min() > 0.0
        assert region.radius == pytest.approx(float(offsets.min()))
        sides = np.linalg.norm(np.roll(vertices, -1, axis=0) - vertices, axis=1)
        inradius = region.area / (0.5 * sides.sum())
        assert region.radius < inradius


def test_the_diagnostics_carry_only_the_frozen_keys():
    """One centre rule is left, so no rule-selection key survives in diagnostics."""
    blocked = np.zeros((100, 100), dtype=np.uint8)
    seq, _, _ = regions_from_guide_detailed(_guide(), blocked, StubAdapter())

    assert set(seq.diagnostics) == {
        "radius_kind", "edges_max", "failed_regions", "unverified_regions", "copied_regions",
        "overlap_count", "original_area_median", "overlap_area_median", "overlap_area_min",
        "min_offset"}
    assert seq.diagnostics["radius_kind"] == "centroid_margin"
    assert seq.diagnostics["min_offset"] == pytest.approx(
        float(min((r.bias - r.A @ r.centre).min() for r in seq.regions)))
