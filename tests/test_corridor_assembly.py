"""Assembly tests for the ordered 2D convex safe corridor (plan section 10.3).

The assembly is the contract with the Gauge pipeline: exactly 160 ordered convex
pieces for 80 local regions, every consecutive pair inside one verified convex
support region, and a hard failure instead of a partial corridor whenever a link
cannot be certified.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from safety_diffusion.corridor.config import CorridorConfig, CorridorError, FailureCode  # noqa: E402
from safety_diffusion.corridor.corridor import (LocalRegion, build_corridor,           # noqa: E402
                                               make_local_region)
from safety_diffusion.corridor.firi2d import firi_2d                               # noqa: E402
from safety_diffusion.corridor.geometry2d import points_inside                     # noqa: E402

BOX_NORMALS = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])


def _square(lo, hi, index=0, station=None):
    bias = np.array([hi[0], -lo[0], hi[1], -lo[1]])
    return make_local_region(BOX_NORMALS, bias, station=station, index=index)


def _chain_x(centres, half=1.0):
    return [_square((cx - half, -half), (cx + half, half), index=i)
            for i, cx in enumerate(centres)]


def _blocked(shape=(80, 80), resolution=0.1):
    return np.zeros(shape, dtype=bool)


def test_all_pairs_overlapping():
    regions = _chain_x([0.0, 1.5, 3.0, 4.5])
    result = build_corridor(regions, blocked=_blocked(), config=CorridorConfig())
    assert len(result) == 8
    assert [item.mode for item in result.diagnostics] == ["overlap"] * 3
    assert [piece.kind for piece in result.pieces] == [
        "original", "overlap", "original", "overlap", "original", "overlap",
        "original", "terminal_copy"]
    assert len(result.adjacencies) == 7
    assert all(item.support == "local" for item in result.adjacencies)


def test_all_pairs_bridged():
    regions = _chain_x([0.0, 4.0, 8.0], half=0.6)
    result = build_corridor(regions, blocked=_blocked(), config=CorridorConfig())
    assert len(result) == 6
    assert [item.mode for item in result.diagnostics] == ["bridge"] * 2
    assert [piece.kind for piece in result.pieces] == [
        "original", "bridge", "bridge", "bridge", "bridge", "terminal_copy"]
    bridge_supports = [item.support for item in result.adjacencies]
    assert bridge_supports == ["local", "bridge", "local", "bridge", "local"]
    for piece in result.pieces:
        assert piece.inradius > 0.0
        assert piece.area > 0.0


def test_mixed_pairs_keep_the_branch_per_pair():
    regions = _chain_x([0.0, 1.5, 5.5], half=1.0)
    result = build_corridor(regions, blocked=_blocked(), config=CorridorConfig())
    assert [item.mode for item in result.diagnostics] == ["overlap", "bridge"]
    assert len(result) == 6
    assert [item.mode for item in result.diagnostics].count("bridge") == result.bridge_pairs


def test_boundary_contact_takes_the_bridge_branch():
    regions = [_square((0.0, 0.0), (2.0, 2.0), index=0),
               _square((2.0, 0.0), (4.0, 2.0), index=1)]
    result = build_corridor(regions, blocked=_blocked(), config=CorridorConfig())
    assert result.diagnostics[0].mode == "bridge"
    assert result.diagnostics[0].overlap_inradius <= 1e-12
    assert len(result) == 4
    assert result.to_region_sequence(length=4).valid


def test_blocked_bridge_fails_instead_of_shipping_a_partial_corridor():
    resolution = 0.1
    blocked = np.zeros((60, 60), dtype=bool)
    blocked[:, int(2.4 / resolution):int(2.6 / resolution)] = True     # wall through the gap
    regions = [_square((-2.0, -1.0), (2.0, 1.0), index=0),
               _square((3.0, -1.0), (7.0, 1.0), index=1)]
    with pytest.raises(CorridorError) as caught:
        build_corridor(regions, blocked=blocked, config=CorridorConfig())
    assert caught.value.code is not None


def test_piece_overlapping_an_obstacle_is_rejected():
    resolution = 0.1
    blocked = np.zeros((40, 40), dtype=bool)
    blocked[10:14, 10:14] = True                                     # x, y in [1.0, 1.4]
    regions = [_square((0.0, 0.0), (1.6, 1.6), index=0),
               _square((0.2, 0.2), (1.4, 1.4), index=1)]
    with pytest.raises(CorridorError) as caught:
        build_corridor(regions, blocked=blocked, config=CorridorConfig())
    assert caught.value.code is FailureCode.CORRIDOR_ADJACENCY_INVALID


def test_firi_reports_a_degenerate_output_when_no_inradius_is_available():
    config = CorridorConfig(minimum_corridor_inradius=10.0)
    hull = np.array([[-0.1, -0.1], [0.1, -0.1], [0.1, 0.1], [-0.1, 0.1]])
    box = (BOX_NORMALS.copy(), np.array([1.0, 1.0, 1.0, 1.0]))
    with pytest.raises(CorridorError) as caught:
        firi_2d(hull, np.zeros((0, 2)), box, config)
    assert caught.value.code is FailureCode.FIRI_OUTPUT_DEGENERATE


def test_terminal_index_and_support_chain():
    regions = _chain_x([0.0, 1.5, 3.0], half=1.0)
    result = build_corridor(regions, blocked=_blocked(), config=CorridorConfig())
    assert len(result) == 2 * len(regions)
    assert result.pieces[0].kind == "original"
    assert result.pieces[-1].kind == "terminal_copy"
    assert np.allclose(result.pieces[-1].vertices, regions[-1].vertices)
    assert [item.left for item in result.adjacencies] == list(range(len(result) - 1))
    assert [item.right for item in result.adjacencies] == list(range(1, len(result)))
    for item in result.adjacencies:
        assert item.min_clearance >= -1e-9


def test_region_sequence_is_padded_and_valid():
    regions = _chain_x([0.0, 1.5, 5.5], half=1.0)
    result = build_corridor(regions, blocked=_blocked(), config=CorridorConfig())
    sequence = result.to_region_sequence(length=len(result))
    assert len(sequence) == len(result)
    assert sequence.A.shape[0] == len(result)
    assert sequence.mask.sum(axis=1).min() >= 3
    assert np.all(sequence.radius > 0.0)
    assert sequence.valid
    assert sequence.kinds == [piece.kind for piece in result.pieces]
    with pytest.raises(CorridorError) as caught:
        result.to_region_sequence(length=len(result) + 2)
    assert caught.value.code is FailureCode.CORRIDOR_COUNT_MISMATCH


def test_eighty_local_regions_give_one_hundred_sixty_pieces():
    centres = []
    x = 0.0
    for index in range(80):
        centres.append(x)
        x += 3.0 if index in (20, 50) else 1.5
    regions = _chain_x(centres, half=1.0)
    result = build_corridor(regions, blocked=_blocked((140, 200)), config=CorridorConfig())
    assert len(result) == 160
    assert len(result.adjacencies) == 159
    assert result.bridge_pairs == 2
    assert result.pieces[0].kind == "original"
    assert result.pieces[-1].kind == "terminal_copy"
    assert points_inside(regions[0].station, result.pieces[0].A, result.pieces[0].bias)[0]
    assert points_inside(regions[-1].station, result.pieces[-1].A, result.pieces[-1].bias)[0]
    sequence = result.to_region_sequence()
    assert len(sequence) == 160
    assert sequence.valid

def test_inherited_piece_tolerates_the_adapter_raster_error():
    resolution = 0.05
    blocked = np.zeros((60, 60), dtype=bool)
    blocked[10, 31] = True                                           # x in [1.55, 1.60], y in [0.50, 0.55]
    regions = [_square((0.0, 0.0), (1.57, 1.6), index=0),
               _square((0.2, 0.2), (1.4, 1.4), index=1)]
    result = build_corridor(regions, blocked=blocked,
                            config=CorridorConfig(resolution_m=resolution),
                            resolution_m=resolution)
    assert len(result) == 4
    assert result.pieces[0].kind == "original"


def test_inherited_piece_rejects_a_penetration_beyond_the_raster_error():
    resolution = 0.05
    blocked = np.zeros((60, 60), dtype=bool)
    blocked[10:12, 28:32] = True                                     # x in [1.40, 1.60], y in [0.50, 0.60]
    regions = [_square((0.0, 0.0), (1.58, 1.6), index=0),
               _square((0.2, 0.2), (1.4, 1.4), index=1)]
    with pytest.raises(CorridorError) as caught:
        build_corridor(regions, blocked=blocked,
                       config=CorridorConfig(resolution_m=resolution),
                       resolution_m=resolution)
    assert caught.value.code is FailureCode.CORRIDOR_ADJACENCY_INVALID
    assert caught.value.details["overlapping"] >= 1


def test_terminal_stations_lie_inside_the_first_and_last_piece():
    regions = _chain_x([0.0, 1.5, 3.0], half=1.0)
    result = build_corridor(regions, blocked=_blocked(), config=CorridorConfig())
    for piece, station in ((result.pieces[0], regions[0].station),
                           (result.pieces[-1], regions[-1].station)):
        assert np.all(piece.A @ station <= piece.bias + 1e-9)


def test_a_station_outside_its_piece_is_refused():
    first, second = _chain_x([0.0, 1.5], half=1.0)
    stray = LocalRegion(index=0, A=first.A, bias=first.bias, vertices=first.vertices,
                        station=np.array([5.0, 5.0]))
    with pytest.raises(CorridorError) as caught:
        build_corridor([stray, second], blocked=_blocked(), config=CorridorConfig())
    assert caught.value.code is FailureCode.CORRIDOR_ADJACENCY_INVALID
    assert caught.value.details["which"] == "start"


def test_negative_inherited_tolerance_is_refused():
    with pytest.raises(CorridorError) as caught:
        CorridorConfig(inherited_obstacle_tolerance=-0.1).validated()
    assert caught.value.code is FailureCode.INVALID_LOCAL_REGION
