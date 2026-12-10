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
    assert seq.diagnostics["centre_rule"] == "chebyshev_guide"
    assert seq.diagnostics["copied_regions"] == 0

def test_the_centroid_rule_uses_the_area_centroid_and_its_margin():
    """The alternative centre rule must be the centroid, not a Chebyshev centre."""
    from safety_diffusion.geometry.halfspaces import centroid

    blocked = np.zeros((100, 100), dtype=np.uint8)
    seq, stations, _ = regions_from_guide_detailed(_guide(), blocked, StubAdapter(),
                                                   centre_rule="centroid")

    assert seq.diagnostics["centre_rule"] == "centroid"
    assert seq.diagnostics["radius_kind"] == "centroid_margin"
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


def test_the_two_centre_rules_differ_but_keep_the_polygons():
    blocked = np.zeros((100, 100), dtype=np.uint8)
    cheb, _, _ = regions_from_guide_detailed(_guide(), blocked, TriangleAdapter(),
                                             centre_rule="chebyshev_guide")
    cent, _, _ = regions_from_guide_detailed(_guide(), blocked, TriangleAdapter(),
                                             centre_rule="centroid")

    assert np.array_equal(cheb.A, cent.A)
    assert np.array_equal(cheb.bias, cent.bias)
    assert np.array_equal(cheb.mask, cent.mask)
    # the largest inscribed circle sits off the centroid in a triangle
    assert not np.allclose(cheb.centre, cent.centre)
    for region in cent.regions[:80]:
        assert np.all(region.bias - region.A @ region.centre > 0.0)


def test_the_chebyshev_rule_needs_stations():
    from safety_diffusion.geometry.regions import RegionValidityError, build_region_sequence

    blocked = np.zeros((100, 100), dtype=np.uint8)
    regions = TriangleAdapter().infer(blocked, _stations_map_frame(), resolution_m=0.1)
    with pytest.raises(RegionValidityError):
        build_region_sequence(regions, on_invalid="raise", centre_rule="chebyshev_guide")
    with pytest.raises(ValueError):
        build_region_sequence(regions, on_invalid="raise", centre_rule="ellipse")


def _stations_map_frame() -> np.ndarray:
    from safety_diffusion.sampling.stations import fixed_count_stations

    return fixed_count_stations(_guide() + 5.0, 80)
