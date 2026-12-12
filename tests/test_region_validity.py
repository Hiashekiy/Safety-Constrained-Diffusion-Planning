"""Region validity: no fake safe regions, no unverified copies."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from safety_diffusion.geometry.regions import (
    RegionValidityError,
    _is_obstacle_free,
    build_region_sequence,
)
from safety_diffusion.sampling.neural_iris_adapter import NeuralIRISAdapter, NeuralIRISError
from safety_diffusion.sampling.regions import snap_stations_to_free

NORMALS = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
CROP_M = 2.0
PATCH = 128


def _square(centre: np.ndarray, half: float = 0.3) -> SimpleNamespace:
    centre = np.asarray(centre, dtype=np.float64)
    bias = NORMALS @ centre + half
    vertices = np.array([
        [centre[0] + half, centre[1] + half],
        [centre[0] - half, centre[1] + half],
        [centre[0] - half, centre[1] - half],
        [centre[0] + half, centre[1] - half],
    ])
    return SimpleNamespace(A=NORMALS.copy(), bias=bias, centre=centre, vertices=vertices)


def _stations(spacing: float, count: int = 80) -> np.ndarray:
    return np.stack([5.0 + spacing * np.arange(count), np.full(count, 5.0)], axis=1)


def _free_map(size: int = 100) -> np.ndarray:
    return np.zeros((size, size), dtype=np.uint8)


def _predicted(halfspaces, centre_cells, major=30.0, minor=20.0, theta=0.0) -> SimpleNamespace:
    """The fields the adapter reads off one iris_region Region."""
    return SimpleNamespace(halfspaces=halfspaces,
                           center_cells=np.asarray(centre_cells, dtype=np.float64),
                           semi_axis_major_cells=major, semi_axis_minor_cells=minor,
                           angle_rad=theta)


def _adapter_with(regions) -> NeuralIRISAdapter:
    adapter = NeuralIRISAdapter(crop_m=CROP_M, patch_size=PATCH, device="cpu")
    adapter._predictor.predict_regions = lambda patches, batch_size=None: list(regions)
    return adapter


def test_missing_halfspaces_raise_instead_of_returning_the_crop_box():
    centres = np.array([[5.0, 5.0], [5.1, 5.0], [5.2, 5.0]])
    c_px = np.array([64.0, 64.0])          # patch pixel of the seed station
    bias_px = NORMALS @ c_px + 20.0        # 20 px half width around the station
    good = _predicted((NORMALS, bias_px), c_px)
    adapter = _adapter_with([good, good, _predicted((None, None), c_px)])
    with pytest.raises(NeuralIRISError) as excinfo:
        adapter.infer(_free_map(), centres, resolution_m=0.1, batch_size=3)
    assert "station 2" in str(excinfo.value)


def test_non_finite_halfspaces_raise():
    centres = np.array([[5.0, 5.0]])
    bad = NORMALS.copy()
    bad[0, 0] = np.nan
    adapter = _adapter_with([_predicted((bad, np.zeros(4)), np.array([64.0, 64.0]))])
    with pytest.raises(NeuralIRISError):
        adapter.infer(_free_map(), centres, resolution_m=0.1, batch_size=1)


def test_station_outside_region_is_reported_without_rejecting_it():
    centres = np.array([[5.0, 5.0]])
    # The ellipse centre sits at patch pixel (10, 10), far from the seed station at 64.
    c_px = np.array([10.0, 10.0])
    bias_px = NORMALS @ c_px + 2.0
    adapter = _adapter_with([_predicted((NORMALS, bias_px), c_px)])
    [region] = adapter.infer(_free_map(), centres, resolution_m=0.1, batch_size=1)
    assert not region.station_covered
    assert region.area() > 0.0


def test_raise_policy_refuses_an_unusable_region():
    regions = [_square(p) for p in _stations(0.05)]
    regions[7] = SimpleNamespace(A=NORMALS, bias=np.zeros(4), centre=np.array([5.0, 5.0]), vertices=None)
    with pytest.raises(RegionValidityError):
        build_region_sequence(regions, on_invalid="raise")


def test_copy_without_verification_marks_the_sequence_invalid():
    regions = [_square(p) for p in _stations(0.05)]
    regions[7] = SimpleNamespace(A=NORMALS, bias=np.zeros(4), centre=np.array([5.0, 5.0]), vertices=None)
    seq = build_region_sequence(regions, on_invalid="copy_previous")
    assert seq.valid is False
    assert seq.diagnostics["unverified_regions"]
    assert any(r["index"] == 14 for r in seq.diagnostics["unverified_regions"])


def test_copy_is_accepted_when_station_and_map_are_verified():
    stations = _stations(0.05)
    regions = [_square(p) for p in stations]
    regions[7] = SimpleNamespace(A=NORMALS, bias=np.zeros(4), centre=np.array([5.0, 5.0]), vertices=None)
    seq = build_region_sequence(regions, on_invalid="copy_previous",
                                stations_m=stations, blocked=_free_map(), resolution_m=0.1)
    assert seq.valid is True
    assert seq.diagnostics["unverified_regions"] == []
    assert seq.diagnostics["copied_regions"] == 1


def test_copy_fails_when_it_does_not_cover_the_station():
    stations = _stations(2.0)
    regions = [_square(p) for p in stations]
    regions[7] = SimpleNamespace(A=NORMALS, bias=np.zeros(4), centre=np.array([5.0, 5.0]), vertices=None)
    seq = build_region_sequence(regions, on_invalid="copy_previous",
                                stations_m=stations, blocked=_free_map(), resolution_m=0.1)
    assert seq.valid is False
    assert any("does not cover station" in r["reason"] for r in seq.diagnostics["unverified_regions"])


def test_copy_fails_when_it_touches_obstacles():
    stations = _stations(0.05)
    regions = [_square(p) for p in stations]
    regions[7] = SimpleNamespace(A=NORMALS, bias=np.zeros(4), centre=np.array([5.0, 5.0]), vertices=None)
    blocked = _free_map()
    blocked[45:55, 45:55] = 1
    seq = build_region_sequence(regions, on_invalid="copy_previous",
                                stations_m=stations, blocked=blocked, resolution_m=0.1)
    assert seq.valid is False
    assert any("blocked cells" in r["reason"] for r in seq.diagnostics["unverified_regions"])


def test_unrepairable_station_is_reported():
    blocked = np.ones((100, 100), dtype=np.uint8)
    stations = np.array([[5.0, 5.0], [0.05, 0.05]])
    _, moved, unrepaired = snap_stations_to_free(stations, blocked, resolution_m=0.1)
    assert unrepaired == [0, 1]
    assert moved == 0


def test_successful_snap_stays_in_the_map_frame_and_lands_on_a_free_cell_centre():
    blocked = np.zeros((100, 100), dtype=np.uint8)
    blocked[40:45, 60:65] = 1
    stations = np.array([[6.2, 4.2], [2.0, 3.0]])       # first one sits on a wall cell
    snapped, moved, unrepaired = snap_stations_to_free(stations, blocked, resolution_m=0.1)

    assert moved == 1
    assert unrepaired == []
    # untouched stations keep their exact position
    assert np.allclose(snapped[1], stations[1])
    # the moved station is the centre of a free cell in the [0, 10] map frame
    col = int(np.floor(snapped[0, 0] / 0.1))
    row = int(np.floor(snapped[0, 1] / 0.1))
    assert blocked[row, col] == 0
    assert np.allclose(snapped[0], [(col + 0.5) * 0.1, (row + 0.5) * 0.1])
    assert 0.0 <= snapped[0, 0] <= 10.0 and 0.0 <= snapped[0, 1] <= 10.0
    # and it moved by at most max_cells cells
    assert abs(snapped[0, 0] - stations[0, 0]) <= 0.35
    assert abs(snapped[0, 1] - stations[0, 1]) <= 0.35


def test_boundary_touching_cell_is_detected():
    # min_x = min_y = 4.5 falls exactly on a cell boundary, so the cell to the left
    # only touches the polygon edge.
    region = _square(np.array([5.0, 5.0]), 0.5)
    blocked = _free_map()
    blocked[50, 44] = 1
    assert _is_obstacle_free(region, blocked, 0.1) is False


def test_interior_obstacle_cell_is_detected():
    region = _square(np.array([5.05, 5.05]), 0.5)
    free = _free_map()
    assert _is_obstacle_free(region, free, 0.1) is True

    # Cell (52, 52) lies strictly inside the polygon and contains none of the
    # vertices, edge midpoints or the centre.
    blocked = _free_map()
    blocked[52, 52] = 1
    assert _is_obstacle_free(region, blocked, 0.1) is False
