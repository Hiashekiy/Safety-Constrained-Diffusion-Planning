"""Assemble the 160 convex pieces of one 2D safe corridor from 80 local regions.

Ordering follows the plan: ``C_1 = P_1``, then for every pair ``(P_i, P_{i+1})`` two
pieces, and finally ``C_160 = P_80``. A pair takes one of two branches:

  * direct branch: the two local regions overlap with a usable inradius, so
    ``C_{2i} = P_i & P_{i+1}`` and ``C_{2i+1} = P_{i+1}``;
  * bridge branch: otherwise a FIRI bridge ``B_i`` is grown around the two anchor
    polygons and both stations, and ``C_{2i} = P_i & B_i``, ``C_{2i+1} = B_i & P_{i+1}``.

Both branches emit exactly two pieces per pair, so 80 local regions always give
160 pieces. Every piece is a subset of a local region or of the bridge, hence
convex by construction. The assembly then verifies what the later Gauge
construction needs: each piece has a positive inradius, avoids the inflated
obstacles, and each consecutive pair shares one convex support region (the local
region on either side of a connector, or the bridge between two connectors).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np

from ..geometry.batch import pad_halfspaces
from ..geometry.halfspaces import AREA_EPS, GeometryError, area, centroid
from ..geometry.regions import REGION_LENGTH, Region, RegionSequence
from .anchors import AnchorSeed, build_anchor_seed
from .config import DEFAULT_CONFIG, CorridorConfig, CorridorError, FailureCode
from .firi2d import FiriResult, firi_2d
from .geometry2d import (as_halfspaces, bbox_of_points, chebyshev_inradius,
                         polygon_from_halfspaces, rects_from_mask, rects_hitting_polygon)

ADJACENCY_TOL = 1e-9
"""Vertex-level slack when checking that a piece sits inside its support region."""

BOX_NORMALS = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])

INHERITED_KINDS = frozenset({"original", "overlap", "terminal_copy"})
"""Piece kinds copied from an input local region rather than grown by FIRI."""


@dataclass(frozen=True)
class LocalRegion:
    """One of the 80 local convex regions with its guide station."""

    index: int
    A: np.ndarray
    bias: np.ndarray
    vertices: np.ndarray
    station: np.ndarray

    @property
    def area(self) -> float:
        return float(area(self.vertices))

    @property
    def inradius(self) -> float:
        return chebyshev_inradius(self.A, self.bias)


@dataclass(frozen=True)
class CorridorPiece:
    """One delivered convex piece and the branch that produced it."""

    index: int
    A: np.ndarray
    bias: np.ndarray
    vertices: np.ndarray
    kind: str
    inradius: float = 0.0

    @property
    def centre(self) -> np.ndarray:
        return centroid(self.vertices)

    @property
    def area(self) -> float:
        return float(area(self.vertices))


@dataclass(frozen=True)
class Adjacency:
    """One consecutive pair and the convex support region that contains both."""

    left: int
    right: int
    support: str
    min_clearance: float


@dataclass(frozen=True)
class PairDiagnostics:
    """Why a pair took the direct or the bridge branch, and at what cost."""

    pair: int
    mode: str
    overlap_inradius: float
    anchor_scale: float = 1.0
    bridge_iterations: int = 0
    bridge_planes: int = 0
    bridge_refinements: int = 0
    bridge_points: int = 0
    seconds: float = 0.0


@dataclass
class CorridorResult:
    """The assembled pieces plus the verification record."""

    pieces: List[CorridorPiece]
    adjacencies: List[Adjacency]
    diagnostics: List[PairDiagnostics]
    local_count: int
    seconds: float
    config: CorridorConfig = field(default_factory=lambda: DEFAULT_CONFIG)

    def __len__(self) -> int:
        return len(self.pieces)

    @property
    def bridge_pairs(self) -> int:
        return sum(1 for item in self.diagnostics if item.mode == "bridge")

    def to_region_sequence(self, length: int = REGION_LENGTH) -> RegionSequence:
        """Padded ``RegionSequence`` of the delivered pieces.

        ``build_region_sequence`` cannot be reused here: it takes the 80 input
        regions and builds the naive intersections itself, while this corridor
        already holds the 160 verified pieces.
        """
        if len(self.pieces) != length:
            raise CorridorError(FailureCode.CORRIDOR_COUNT_MISMATCH,
                                f"{len(self.pieces)} pieces do not fill a {length}-region sequence")
        regions = []
        for piece in self.pieces:
            centre = centroid(piece.vertices)
            offsets = piece.bias - piece.A @ centre
            if not np.all(offsets > 0.0):
                raise CorridorError(FailureCode.CORRIDOR_ADJACENCY_INVALID,
                                   f"piece {piece.index} does not contain its centroid",
                                    index=piece.index)
            regions.append(Region(A=piece.A, bias=piece.bias, centre=centre,
                                  vertices=piece.vertices, kind=piece.kind,
                                  radius=float(offsets.min())))
        A, bias, counts = pad_halfspaces([(item.A, item.bias) for item in regions])
        slots = np.arange(A.shape[1])[None, :]
        mask = slots < counts[:, None]
        centre = np.stack([item.centre for item in regions])
        offsets = np.where(mask, bias - np.einsum("nmk,nk->nm", A, centre), 0.0)
        radius = np.where(mask, offsets, np.inf).min(axis=1)
        return RegionSequence(regions=regions, A=A, bias=bias, mask=mask, centre=centre,
                              offsets=offsets, radius=radius,
                              kinds=[item.kind for item in regions],
                              diagnostics={"local_count": self.local_count,
                                           "bridge_pairs": self.bridge_pairs,
                                           "seconds": self.seconds},
                              valid=bool(np.all(radius > 0.0)))


def make_local_region(A: np.ndarray, bias: np.ndarray, station: Optional[np.ndarray] = None,
                      index: int = 0, config: CorridorConfig = DEFAULT_CONFIG) -> LocalRegion:
    """Validate halfspaces and station, and cache the polygon."""
    cfg = config.validated()
    try:
        normals, offsets = as_halfspaces(A, bias)
    except GeometryError as error:
        raise CorridorError(FailureCode.INVALID_LOCAL_REGION,
                            f"the halfspaces cannot be normalised: {error}", index=index) from error
    vertices = polygon_from_halfspaces(normals, offsets)
    if vertices is None:
        raise CorridorError(FailureCode.INVALID_LOCAL_REGION,
                            "the local region is empty, unbounded or degenerate", index=index)
    if chebyshev_inradius(normals, offsets) <= 0.0:
        raise CorridorError(FailureCode.INVALID_LOCAL_REGION,
                            "the local region has no interior", index=index)
    point = centroid(vertices) if station is None else np.asarray(station, dtype=np.float64).reshape(2)
    margin = float(np.min(offsets - normals @ point))
    if margin <= cfg.geometry_eps:
        raise CorridorError(FailureCode.INVALID_SEED_POINT,
                            "the station is not strictly inside its local region",
                            index=index, margin=margin)
    return LocalRegion(index=index, A=normals, bias=offsets, vertices=vertices, station=point)


def build_corridor(regions: Sequence[LocalRegion], blocked: Optional[np.ndarray] = None,
                   config: CorridorConfig = DEFAULT_CONFIG,
                   resolution_m: Optional[float] = None) -> CorridorResult:
    """Assemble the piece sequence; ``blocked`` is the occupancy grid of the map."""
    cfg = config.validated()
    local = list(regions)
    count = len(local)
    if count < 2:
        raise CorridorError(FailureCode.CORRIDOR_COUNT_MISMATCH,
                            f"{count} local regions cannot form a corridor")
    obstacles = (_Obstacles(blocked, resolution_m or cfg.resolution_m, cfg.collision_clearance)
                 if blocked is not None else None)
    start = time.perf_counter()
    pieces: List[CorridorPiece] = [_piece_of_local(local[0], 0, "original", cfg)]
    adjacencies: List[Adjacency] = []
    diagnostics: List[PairDiagnostics] = []
    for pair in range(count - 1):
        first, second = local[pair], local[pair + 1]
        pair_start = time.perf_counter()
        overlap = _intersection(first, second)
        overlap_inradius = 0.0 if overlap is None else chebyshev_inradius(overlap[0], overlap[1])
        if overlap is not None and overlap_inradius >= cfg.overlap_inradius_eps:
            created = [
                (CorridorPiece(index=len(pieces), A=overlap[0], bias=overlap[1],
                               vertices=overlap[2], kind="overlap", inradius=overlap_inradius),
                 first, "local"),
                (_piece_of_local(second, len(pieces) + 1, "original", cfg), second, "local"),
            ]
            mode, anchor_scale = "overlap", 1.0
            bridge = None
        else:
            bridge, anchor_scale = _bridge(first, second, obstacles, cfg)
            support = CorridorPiece(index=-1, A=bridge.A, bias=bridge.bias,
                                    vertices=bridge.vertices, kind="bridge",
                                    inradius=chebyshev_inradius(bridge.A, bridge.bias))
            created = [
                (_connector(first, support, len(pieces), cfg), first, "local"),
                (_connector(support, second, len(pieces) + 1, cfg), support, "bridge"),
            ]
            mode = "bridge"
        for piece, support, label in created:
            adjacencies.append(_adjacency(pieces[-1], piece, support, label))
            pieces.append(piece)
        diagnostics.append(PairDiagnostics(
            pair=pair, mode=mode, overlap_inradius=overlap_inradius,
            anchor_scale=anchor_scale,
            bridge_iterations=0 if bridge is None else bridge.iterations,
            bridge_planes=0 if bridge is None else bridge.planes_added,
            bridge_refinements=0 if bridge is None else bridge.refinements,
            bridge_points=0 if bridge is None else bridge.point_count,
            seconds=time.perf_counter() - pair_start))

    tail = _piece_of_local(local[-1], len(pieces), "terminal_copy", cfg)
    adjacencies.append(_adjacency(pieces[-1], tail, local[-1], "local"))
    pieces.append(tail)
    _check_terminal(pieces[0], local[0].station, "start")
    _check_terminal(pieces[-1], local[-1].station, "goal")
    expected = 2 * count
    if len(pieces) != expected:
        raise CorridorError(FailureCode.CORRIDOR_COUNT_MISMATCH,
                            f"{len(pieces)} pieces for {count} local regions, expected {expected}")
    for piece in pieces:
        _validate_piece(piece, obstacles, cfg, FailureCode.CORRIDOR_ADJACENCY_INVALID)
    return CorridorResult(pieces=pieces, adjacencies=adjacencies, diagnostics=diagnostics,
                          local_count=count, seconds=time.perf_counter() - start, config=cfg)


class _Obstacles:
    """Occupancy grid as inflated axis-aligned rectangles in metres."""

    def __init__(self, blocked: np.ndarray, resolution_m: float, clearance: float):
        self.mask = np.asarray(blocked).astype(bool)
        self.resolution_m = float(resolution_m)
        self.clearance = float(clearance)
        self.corners, self.lo, self.hi = rects_from_mask(self.mask, self.resolution_m,
                                                         inflation=self.clearance)
        self.raw, self.raw_lo, self.raw_hi = rects_from_mask(self.mask, self.resolution_m,
                                                             inflation=0.0)

    def hits(self, polygon: np.ndarray, tol: float = -1e-9,
             inflated: bool = True) -> int:
        corners, lo, hi = ((self.corners, self.lo, self.hi) if inflated
                           else (self.raw, self.raw_lo, self.raw_hi))
        if len(corners) == 0:
            return 0
        return int(rects_hitting_polygon(polygon, corners, lo, hi, tol=tol).size)

    def _window(self, low: np.ndarray, high: np.ndarray) -> Tuple[int, int, int, int]:
        rows, cols = self.mask.shape
        row0 = max(0, int(np.floor(low[1] / self.resolution_m)) - 1)
        row1 = min(rows, int(np.ceil(high[1] / self.resolution_m)) + 1)
        col0 = max(0, int(np.floor(low[0] / self.resolution_m)) - 1)
        col1 = min(cols, int(np.ceil(high[0] / self.resolution_m)) + 1)
        return row0, row1, col0, col1

    def local(self, low: np.ndarray, high: np.ndarray, inflation: float):
        return rects_from_mask(self.mask, self.resolution_m, window=self._window(low, high),
                               inflation=inflation)

    def local_points(self, low: np.ndarray, high: np.ndarray, inflation: float) -> np.ndarray:
        corners, _, _ = self.local(low, high, inflation)
        if len(corners) == 0:
            return np.zeros((0, 2))
        return corners.reshape(-1, 2)


def _bridge(first: LocalRegion, second: LocalRegion, obstacles: Optional[_Obstacles],
            config: CorridorConfig) -> Tuple[FiriResult, float]:
    """Grow the FIRI bridge, shrinking the anchors when the seed hull collides."""
    cfg = config.validated()
    scale = 1.0
    last_error: Optional[CorridorError] = None
    for _ in range(cfg.anchor_max_shrinks + 1):
        seed = build_anchor_seed(first, second, cfg, scale)
        low, high = bbox_of_points(seed.hull)
        low = low - cfg.local_roi_margin
        high = high + cfg.local_roi_margin
        box = (BOX_NORMALS.copy(), np.array([high[0], -low[0], high[1], -low[1]]))
        rectangles = None
        points = np.zeros((0, 2))
        if obstacles is not None:
            rectangles = obstacles.local(low, high, obstacles.clearance)
            points = obstacles.local_points(low, high,
                                            obstacles.clearance + cfg.firi_obstacle_margin)
        try:
            return firi_2d(seed.hull, points, box, cfg, rectangles=rectangles), scale
        except CorridorError as error:
            if error.code is not FailureCode.SEED_HULL_COLLIDES_WITH_OBSTACLE:
                raise
            last_error = error
            scale *= cfg.anchor_shrink_ratio
    raise CorridorError(FailureCode.BRIDGE_INTERSECTION_INVALID,
                        "the bridge failed after every anchor shrink",
                        attempts=cfg.anchor_max_shrinks + 1) from last_error


def _intersection(left, right) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Normalised halfspaces and vertices of the intersection, or None."""
    A = np.vstack([np.asarray(left.A, dtype=np.float64), np.asarray(right.A, dtype=np.float64)])
    bias = np.concatenate([np.asarray(left.bias, dtype=np.float64),
                           np.asarray(right.bias, dtype=np.float64)])
    try:
        normals, offsets = as_halfspaces(A, bias)
    except GeometryError:
        return None
    vertices = polygon_from_halfspaces(normals, offsets, min_area=AREA_EPS)
    if vertices is None:
        return None
    return normals, offsets, vertices


def _connector(left, right, index: int, config: CorridorConfig) -> CorridorPiece:
    """The intersection of a local region and the bridge, as a delivered piece."""
    overlap = _intersection(left, right)
    if overlap is None:
        raise CorridorError(FailureCode.BRIDGE_INTERSECTION_INVALID,
                            "the bridge does not intersect its local region in a polygon",
                            index=index)
    inradius = chebyshev_inradius(overlap[0], overlap[1])
    if inradius < config.validated().minimum_corridor_inradius:
        raise CorridorError(FailureCode.BRIDGE_INTERSECTION_INVALID,
                            "the bridge intersection has no usable inradius",
                            index=index, inradius=inradius)
    return CorridorPiece(index=index, A=overlap[0], bias=overlap[1], vertices=overlap[2],
                         kind="bridge", inradius=inradius)


def _piece_of_local(region: LocalRegion, index: int, kind: str,
                    config: CorridorConfig) -> CorridorPiece:
    return CorridorPiece(index=index, A=region.A, bias=region.bias,
                         vertices=region.vertices, kind=kind,
                         inradius=region.inradius)


def _adjacency(left: CorridorPiece, right: CorridorPiece, support, label: str) -> Adjacency:
    """Check that both pieces sit inside one convex support region."""
    A = np.asarray(support.A, dtype=np.float64)
    bias = np.asarray(support.bias, dtype=np.float64)
    vertices = np.vstack([left.vertices, right.vertices])
    clearance = float(np.min(bias - vertices @ A.T))
    if clearance < -ADJACENCY_TOL:
        raise CorridorError(FailureCode.CORRIDOR_ADJACENCY_INVALID,
                            f"pieces {left.index} and {right.index} are not contained in the {label} support",
                            clearance=clearance)
    return Adjacency(left=left.index, right=right.index, support=label,
                     min_clearance=clearance)


def _check_terminal(piece: CorridorPiece, station: np.ndarray, label: str) -> None:
    """Plan section 11: the start station sits in C_1, the goal station in C_160."""
    clearance = float(np.min(piece.bias - piece.A @ np.asarray(station, dtype=np.float64)))
    if clearance < -ADJACENCY_TOL:
        raise CorridorError(FailureCode.CORRIDOR_ADJACENCY_INVALID,
                            f"the {label} station lies outside piece {piece.index}",
                            which=label, index=piece.index, clearance=clearance)


def _validate_piece(piece: CorridorPiece, obstacles: Optional[_Obstacles],
                    config: CorridorConfig, code: FailureCode) -> None:
    """Positive inradius and no overlap with the inflated obstacles."""
    cfg = config.validated()
    inradius = chebyshev_inradius(piece.A, piece.bias)
    if inradius < cfg.minimum_corridor_inradius:
        raise CorridorError(code, f"piece {piece.index} has no usable inradius",
                            index=piece.index, inradius=inradius)
    if obstacles is not None:
        inherited = piece.kind in INHERITED_KINDS
        # rects_hitting_polygon treats a negative tolerance as slack, so a piece
        # may reach this far into a wall cell before it counts as a collision.
        tol = -cfg.inherited_obstacle_tolerance if inherited else -cfg.geometry_eps
        hits = obstacles.hits(piece.vertices, tol=tol, inflated=not inherited)
        if hits:
            raise CorridorError(code, f"piece {piece.index} overlaps {hits} obstacle cells",
                                index=piece.index, overlapping=hits, tolerance=tol)
