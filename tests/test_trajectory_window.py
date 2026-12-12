"""The 160-point trajectory window: cut, never resampled, and refused when too short.

The official DiPPeR training set slices `action_horizon=160` windows out of
trajectories whose step is about 0.05 m, so the window keeps the dataset's own
points. Resampling a whole trajectory to a fixed count would change that step.

The region sequence built from that window carries the two-stage Chebyshev
centres: original regions and overlaps alike.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from safety_diffusion.data.gauge_dataset import TrajectoryTooShortError, trajectory_window
from safety_diffusion.geometry.chebyshev import chebyshev_centre
from safety_diffusion.geometry.regions import (ORIGINAL_REGION_COUNT, REGION_LENGTH,
                                               build_region_sequence)

NORMALS = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
TOL = 1e-9


def _line(count: int, step: float = 0.05) -> np.ndarray:
    return np.stack([step * np.arange(count), np.zeros(count)], axis=1)


def _square(centre: np.ndarray, half: float = 0.3) -> SimpleNamespace:
    centre = np.asarray(centre, dtype=np.float64)
    return SimpleNamespace(
        A=NORMALS.copy(), bias=NORMALS @ centre + half, centre=centre,
        vertices=np.array([
            [centre[0] + half, centre[1] + half],
            [centre[0] - half, centre[1] + half],
            [centre[0] - half, centre[1] - half],
            [centre[0] + half, centre[1] - half],
        ]),
    )


def test_window_length_is_the_official_action_horizon():
    assert REGION_LENGTH == 160
    assert ORIGINAL_REGION_COUNT == 80
    assert trajectory_window(_line(244)).shape == (REGION_LENGTH, 2)


def test_window_keeps_the_original_points_and_step():
    points = _line(244)
    window = trajectory_window(points)
    assert np.array_equal(window, points[:REGION_LENGTH])
    steps = np.linalg.norm(np.diff(window, axis=0), axis=1)
    assert np.allclose(steps, 0.05)


def test_window_start_selects_the_offset():
    points = _line(244)
    assert np.array_equal(trajectory_window(points, start=40), points[40:40 + REGION_LENGTH])


def test_window_does_not_alias_the_input():
    points = _line(200)
    window = trajectory_window(points)
    window[0, 0] = 99.0
    assert points[0, 0] == 0.0


def test_short_trajectory_is_refused():
    with pytest.raises(TrajectoryTooShortError):
        trajectory_window(_line(REGION_LENGTH - 1))
    with pytest.raises(TrajectoryTooShortError):
        trajectory_window(_line(200), start=41)


def test_invalid_window_arguments_raise():
    with pytest.raises(ValueError, match=">= 0"):
        trajectory_window(_line(200), start=-1)
    with pytest.raises(ValueError, match=r"\(N, 2\)"):
        trajectory_window(np.zeros(200))


def test_eighty_regions_become_a_160_region_sequence():
    stations = np.stack([5.0 + 0.05 * np.arange(ORIGINAL_REGION_COUNT),
                         np.full(ORIGINAL_REGION_COUNT, 5.0)], axis=1)
    seq = build_region_sequence([_square(p) for p in stations])

    assert seq.A.shape[0] == REGION_LENGTH
    assert seq.bias.shape[0] == REGION_LENGTH
    assert seq.mask.shape[0] == REGION_LENGTH
    assert seq.centre.shape[0] == REGION_LENGTH
    assert seq.radius.shape[0] == REGION_LENGTH
    assert len(seq.kinds) == REGION_LENGTH
    assert seq.kinds[0] == "original" and seq.kinds[1] == "overlap"
    assert seq.kinds[2 * ORIGINAL_REGION_COUNT - 2] == "original"
    assert seq.kinds[-1] == "terminal_copy"
    assert np.allclose(seq.centre[-1], seq.centre[-2])
    assert seq.diagnostics["overlap_count"] == ORIGINAL_REGION_COUNT - 1


def _rect(x0: float, y0: float, x1: float, y1: float, centre) -> SimpleNamespace:
    """Axis-aligned rectangle with the four unit normals of this module."""
    centre = np.asarray(centre, dtype=np.float64)
    return SimpleNamespace(
        A=NORMALS.copy(), bias=np.array([x1, -x0, y1, -y0]),
        centre=centre,
        vertices=np.array([[x1, y1], [x0, y1], [x0, y0], [x1, y0]]),
    )


def _chain(count: int = ORIGINAL_REGION_COUNT, spacing: float = 1.0,
            station_offset: float = 1.0):
    """Width-2 rectangles `spacing` apart; station i sits `station_offset` into rectangle i.

    With `station_offset=1.0` the station is the rectangle centre. Moving it
    towards the left edge (`station_offset=0.1`, `spacing=1.0`) puts the
    midpoint of two neighbouring stations outside the overlap strip, and a
    station far away puts the guide point outside the polygon altogether.
    """
    regions = [_rect(spacing * i, 0.0, spacing * i + 2.0, 1.0, (spacing * i + 1.0, 0.5))
               for i in range(count)]
    stations = np.array([[spacing * i + station_offset, 0.5] for i in range(count)])
    return regions, stations


def _guide_point(stations: np.ndarray, index: int) -> np.ndarray:
    """q of region `index`: its own station for an original, the midpoint for an overlap."""
    if index % 2 == 0:
        return stations[index // 2]
    return 0.5 * (stations[index // 2] + stations[index // 2 + 1])


def test_centres_are_two_stage_chebyshev_centres():
    regions, stations = _chain(spacing=0.5)
    seq = build_region_sequence(regions, stations_m=stations, centre_rule="chebyshev_guide")

    assert seq.diagnostics["centre_rule"] == "chebyshev_guide"
    assert seq.diagnostics["chebyshev_radius_min"] > 0.0
    for index, region in enumerate(seq.regions[:-1]):
        expected, radius, _ = chebyshev_centre(region.A, region.bias, _guide_point(stations, index))
        assert np.allclose(region.centre, expected)
        assert region.radius == pytest.approx(radius)
        assert np.allclose(seq.centre[index], expected)
        assert seq.radius[index] == pytest.approx(radius)
    # the terminal copy repeats the last original, centre and radius included
    assert np.allclose(seq.centre[-1], seq.centre[-2])
    assert seq.radius[-1] == pytest.approx(seq.radius[-2])
    # the polygon itself is untouched: only the reference point moved
    assert np.allclose(seq.bias[0], np.array([2.0, 0.0, 1.0, 0.0]))
    assert seq.min_offset > 0.0


def test_the_default_centre_with_stations_is_the_area_centroid():
    """A station set alone must no longer select the Chebyshev rule."""
    from safety_diffusion.geometry.halfspaces import centroid

    regions, stations = _chain(spacing=0.5)
    seq = build_region_sequence(regions, stations_m=stations)

    assert seq.diagnostics["centre_rule"] == "centroid"
    assert seq.diagnostics["radius_kind"] == "centroid_margin"
    for index, region in enumerate(seq.regions):
        assert np.allclose(region.centre, centroid(region.vertices), atol=1e-9)
        offsets = region.bias - region.A @ region.centre
        assert offsets.min() > 0.0
        assert seq.radius[index] == pytest.approx(float(offsets.min()))


def test_every_offset_is_at_least_the_optimal_radius():
    regions, stations = _chain(spacing=0.5)
    seq = build_region_sequence(regions, stations_m=stations, centre_rule="chebyshev_guide")
    for index, region in enumerate(seq.regions):
        offsets = region.bias - region.A @ region.centre
        assert offsets.min() >= region.radius - TOL
        assert region.radius > 0.0


def test_adapter_centres_are_kept_without_stations():
    regions, _ = _chain()
    seq = build_region_sequence(regions)
    assert seq.diagnostics["centre_rule"] == "adapter"
    assert np.allclose(seq.centre[0], np.array([1.0, 0.5]))
    assert np.all(seq.radius == 0.0)
    assert seq.diagnostics["chebyshev_radius_min"] is None


def test_guide_point_outside_the_overlap_is_projected_not_refused():
    """Stations near the left edge: their midpoint misses the [i+1, i+2] overlap strip."""
    regions, stations = _chain(spacing=1.0, station_offset=0.1)
    seq = build_region_sequence(regions, stations_m=stations, centre_rule="chebyshev_guide")

    assert seq.diagnostics["centre_rule"] == "chebyshev_guide"
    assert seq.diagnostics["stage2_moved"] >= 0
    assert seq.min_offset > 0.0
    for index in range(1, 2 * ORIGINAL_REGION_COUNT - 1, 2):
        region = seq.regions[index]
        # the guide point is outside, the centre still has the full margin inside
        assert np.any(region.A @ _guide_point(stations, index) > region.bias)
        assert np.all(region.A @ region.centre <= region.bias + TOL)
        assert (region.bias - region.A @ region.centre).min() >= region.radius - TOL


def test_station_outside_its_polygon_no_longer_refuses_the_region():
    regions, stations = _chain()
    stations = stations.copy()
    stations[7] = np.array([50.0, 50.0])
    seq = build_region_sequence(regions, stations_m=stations, centre_rule="chebyshev_guide")

    region = seq.regions[14]
    assert np.allclose(region.centre, chebyshev_centre(region.A, region.bias, stations[7])[0])
    assert np.all(region.A @ region.centre <= region.bias + TOL)
    assert (region.bias - region.A @ region.centre).min() >= region.radius - TOL


def test_region_sequence_refuses_a_wrong_region_count():
    stations = np.stack([5.0 + 0.05 * np.arange(ORIGINAL_REGION_COUNT - 1),
                         np.full(ORIGINAL_REGION_COUNT - 1, 5.0)], axis=1)
    with pytest.raises(Exception) as excinfo:
        build_region_sequence([_square(p) for p in stations])
    assert "80" in str(excinfo.value)
