"""Assemble the 160 point-wise convex regions of one trajectory.

Input: the 80 ordered regions returned by the project's Neural-IRIS adapter.
Output: `A_1, O_1, A_2, O_2, ..., O_79, A_80, A_80` with halfspaces, centres,
edge masks and region types, padded to a rectangular batch of arrays.

The default Gauge centre is the area centroid of the polygon, for original
regions and overlaps alike, so the reference point of the Gauge map is a
property of the polygon alone. The centroid of a convex polygon is strictly
inside it, so every offset `b_j - a_j . centre` stays positive; the margin it
reports, `min_j (b_j - a_j . centre)`, is the real boundary distance at that
point and is smaller than the largest inscribed radius unless the polygon is
symmetric.

`centre_rule="chebyshev_guide"` is the V1 alternative. Stage 1 maximises the
inscribed circle radius `max r s.t. a_j . c + r <= b_j` (unit normals), stage 2
takes the centre of that largest circle closest to the guide point `q`:

* an original region uses its own station as `q`;
* an overlap uses the midpoint of the two stations it joins.

The guide point is only the tie break of stage 2: it never enters the polygon,
so every centre keeps the maximum boundary margin `r*`. `centre_rule="adapter"`
keeps whatever centre Neural-IRIS returned (the predicted ellipse centre and the
overlap centroid). No rule changes the polygon itself, which is defined by the
halfspaces, so the safe set stays the same; only the reference point of the Gauge
map moves.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .chebyshev import chebyshev_centre
from .halfspaces import (
    AREA_EPS,
    GeometryError,
    area,
    centroid,
    halfspaces_from_vertices,
    intersect_halfspaces,
    intersect_polygons,
    normalise_halfspaces,
)

REGION_LENGTH = 160
ORIGINAL_REGION_COUNT = 80
CENTRE_RULES = ("centroid", "chebyshev_guide", "adapter")
"""Where a region's Gauge centre comes from.

`centroid` is the default: the area centroid of the polygon. `chebyshev_guide`
is the V1 two-stage rule (largest inscribed circle, guide point as the stage-2
tie break, needs the stations). `adapter` keeps whatever centre Neural-IRIS
returned.
"""


class RegionValidityError(RuntimeError):
    """Raised when a region or an intersection cannot be used as a 2D convex set."""


@dataclass
class Region:
    """One convex region with unit-norm halfspaces and its Gauge centre."""

    A: np.ndarray            # (m, 2) unit outward normals
    bias: np.ndarray         # (m,)
    centre: np.ndarray       # (2,)
    vertices: np.ndarray     # (k, 2)
    kind: str                # "original" | "overlap" | "terminal_copy"
    radius: float = 0.0      # r* of the Chebyshev centre, 0.0 without the rule

    @property
    def area(self) -> float:
        return area(self.vertices)

    def offsets(self) -> np.ndarray:
        """Centred boundary distances d_j = b_j - a_j . centre, all positive."""
        return self.bias - self.A @ self.centre


@dataclass
class RegionSequence:
    """160 padded regions plus the diagnostics of one sample."""

    regions: List[Region]
    A: np.ndarray            # (160, M, 2)
    bias: np.ndarray         # (160, M)
    mask: np.ndarray         # (160, M) bool, True for a real edge
    centre: np.ndarray       # (160, 2)
    offsets: np.ndarray      # (160, M) d_j, zero where masked out
    radius: np.ndarray       # (160,) r*, zero where the Chebyshev rule was not used
    kinds: List[str] = field(default_factory=list)
    diagnostics: Dict[str, Any] = field(default_factory=dict)
    valid: bool = True

    def __len__(self) -> int:
        return len(self.regions)

    @property
    def min_offset(self) -> float:
        return float(self.offsets[self.mask].min())


def _from_adapter_region(region: Any, kind: str) -> Region:
    """Wrap a Neural-IRIS region (A, bias, centre, vertices) with unit normals."""
    A = np.asarray(region.A, dtype=np.float64)
    bias = np.asarray(region.bias, dtype=np.float64)
    A, bias = normalise_halfspaces(A, bias)
    vertices = getattr(region, "vertices", None)
    if vertices is None or len(vertices) < 3:
        raise RegionValidityError(f"{kind} region has no usable vertices")
    vertices = np.asarray(vertices, dtype=np.float64)
    centre = np.asarray(region.centre, dtype=np.float64).reshape(2)
    offsets = bias - A @ centre
    if not np.all(offsets > 0.0):
        raise RegionValidityError(f"{kind} region does not contain its centre (min d = {offsets.min():.3e})")
    if area(vertices) <= AREA_EPS:
        raise RegionValidityError(f"{kind} region has zero area")
    return Region(A=A, bias=bias, centre=centre, vertices=vertices, kind=kind)


def _overlap_region(left: Region, right: Region, index: int) -> Region:
    vertices = intersect_halfspaces((left.A, left.bias), (right.A, right.bias))
    if vertices is None:
        # fall back to the polygon routine for a numerically awkward pair
        vertices = intersect_polygons(left.vertices, right.vertices)
    if vertices is None:
        raise RegionValidityError(f"overlap O_{index} is empty or degenerate")
    centre = centroid(vertices)
    A, bias = halfspaces_from_vertices(vertices)
    offsets = bias - A @ centre
    if not np.all(offsets > 0.0):
        raise RegionValidityError(f"overlap O_{index} centroid is not strictly inside (min d = {offsets.min():.3e})")
    return Region(A=A, bias=bias, centre=centre, vertices=vertices, kind="overlap")


def _with_chebyshev_centre(region: Region, guide_point: np.ndarray,
                           what: str) -> tuple[Region, bool]:
    """The same polygon with its two-stage Chebyshev centre as the Gauge centre.

    The polygon is untouched - only the reference point of the Gauge map moves -
    so the safe set is unchanged. The guide point only breaks the tie of stage 2
    and may lie outside the polygon; the returned centre always has every
    offset `b_j - a_j . centre` at least `r*`.
    """
    guide_point = np.asarray(guide_point, dtype=np.float64).reshape(2)
    try:
        centre, radius, moved = chebyshev_centre(region.A, region.bias, guide_point)
    except GeometryError as exc:
        raise RegionValidityError(f"{what}: {exc}") from exc
    offsets = region.bias - region.A @ centre
    if not np.all(offsets > 0.0):
        raise RegionValidityError(
            f"{what}: Chebyshev centre is not strictly inside (min d = {offsets.min():.3e})"
        )
    return (Region(A=region.A, bias=region.bias, centre=centre,
                   vertices=region.vertices, kind=region.kind, radius=radius),
            moved)


def _with_centroid(region: Region, what: str) -> Region:
    """The same polygon with its area centroid as the Gauge centre.

    The centroid of a convex polygon is strictly inside it, so every offset stays
    positive; `radius` then reports the real boundary margin `min_j (b_j - a_j c)`
    at that centre, which is smaller than the largest inscribed circle unless the
    polygon is symmetric.
    """
    try:
        centre = centroid(region.vertices)
    except GeometryError as exc:
        raise RegionValidityError(f"{what}: {exc}") from exc
    offsets = region.bias - region.A @ centre
    if not np.all(offsets > 0.0):
        raise RegionValidityError(
            f"{what}: centroid is not strictly inside (min d = {offsets.min():.3e})"
        )
    return Region(A=region.A, bias=region.bias, centre=centre, vertices=region.vertices,
                  kind=region.kind, radius=float(offsets.min()))


def _covers(region: Region, point: np.ndarray, tol: float = 1e-9) -> bool:
    return bool(np.all(region.A @ np.asarray(point, dtype=np.float64) <= region.bias + tol))


def _is_obstacle_free(region: Region, blocked: np.ndarray, resolution_m: float) -> bool:
    """True when no blocked cell intersects the polygon.

    Every grid cell whose square touches the polygon is tested, not just the
    vertices, edge midpoints and centre: an obstacle cell can sit strictly inside
    the polygon and miss all of those sample points. `blocked` is indexed from
    the map origin (0, 0), which is the frame the adapter returns regions in.
    """
    from shapely.geometry import Polygon, box

    polygon = Polygon(np.asarray(region.vertices, dtype=np.float64))
    if not polygon.is_valid:
        polygon = polygon.buffer(0)
    if polygon.is_empty:
        return False

    blocked = np.asarray(blocked)
    height, width = blocked.shape
    min_x, min_y, max_x, max_y = polygon.bounds
    if min_x < 0.0 or min_y < 0.0 or max_x > width * resolution_m or max_y > height * resolution_m:
        return False
    # One extra cell on every side: a polygon bound that lies exactly on a cell
    # boundary still touches the neighbouring cell, and intersects() counts that
    # as unsafe, so that neighbour has to be enumerated.
    c0 = max(int(np.floor(min_x / resolution_m)) - 1, 0)
    c1 = min(int(np.floor(max_x / resolution_m)) + 1, width - 1)
    r0 = max(int(np.floor(min_y / resolution_m)) - 1, 0)
    r1 = min(int(np.floor(max_y / resolution_m)) + 1, height - 1)
    for row in range(r0, r1 + 1):
        for col in range(c0, c1 + 1):
            if blocked[row, col] <= 0:
                continue
            cell = box(col * resolution_m, row * resolution_m,
                       (col + 1) * resolution_m, (row + 1) * resolution_m)
            if polygon.intersects(cell):
                return False
    return True


def build_region_sequence(regions: Sequence[Any], length: int = REGION_LENGTH,
                          on_invalid: str = "raise",
                          stations_m: Optional[np.ndarray] = None,
                          blocked: Optional[np.ndarray] = None,
                          resolution_m: float = 0.1,
                          centre_rule: Optional[str] = None) -> RegionSequence:
    """Build the padded 160-region sequence from 80 adapter regions.

    Every region - original and overlap - takes the area centroid of its polygon
    as the Gauge centre by default, and `diagnostics["centre_rule"]` is
    `"centroid"`. Without `stations_m` the adapter points are kept and
    `diagnostics["centre_rule"]` is `"adapter"`.

    `centre_rule` overrides that default. `"chebyshev_guide"` is the V1 two-stage
    rule: with the 80 guide points `stations_m` (in the map frame the adapter
    works in) stage 1 takes the largest inscribed circle and the guide point `q`
    breaks the tie of stage 2 - an original region uses its own station, an
    overlap the midpoint of the two stations it joins. It requires
    `stations_m`.

    `on_invalid="raise"` (the default) refuses a sample that contains a region
    without a usable interior, which is what the training data build uses.

    `on_invalid="copy_previous"` replaces the offending region with the previous
    valid one and records every replacement in `diagnostics`. A copied region is
    never accepted on its own: it must still cover the station it replaces and
    stay obstacle free on `blocked`. When that cannot be verified - no
    `stations_m`, no `blocked`, or a copied *overlap* region, which has no
    station of its own - the sequence comes back with `valid=False` and the
    offending indices listed in `diagnostics["unverified_regions"]`. Callers must
    then reject the sample instead of treating the copy as a safe region.
    """
    if on_invalid not in ("raise", "copy_previous"):
        raise ValueError(f"unknown on_invalid policy: {on_invalid}")
    if len(regions) != ORIGINAL_REGION_COUNT:
        raise RegionValidityError(f"expected {ORIGINAL_REGION_COUNT} Neural-IRIS regions, got {len(regions)}")
    stations = None if stations_m is None else np.asarray(stations_m, dtype=np.float64)
    if stations is not None and len(stations) != ORIGINAL_REGION_COUNT:
        raise RegionValidityError(
            f"expected {ORIGINAL_REGION_COUNT} stations, got {len(stations)}"
        )
    if centre_rule is None:
        centre_rule = "adapter" if stations is None else "centroid"
    if centre_rule not in CENTRE_RULES:
        raise ValueError(f"unknown centre_rule {centre_rule!r}; expected one of {CENTRE_RULES}")
    if centre_rule == "chebyshev_guide" and stations is None:
        raise RegionValidityError("centre_rule='chebyshev_guide' needs stations_m")
    radii: List[float] = []
    stage2_moved = 0
    guide_distances: List[float] = []

    def _copy(source: Region, kind: str) -> Region:
        return Region(A=source.A.copy(), bias=source.bias.copy(), centre=source.centre.copy(),
                      vertices=source.vertices.copy(), kind=kind, radius=source.radius)

    def _centre(region: Region, guide_point: np.ndarray, what: str) -> Region:
        nonlocal stage2_moved
        if centre_rule == "centroid":
            centred = _with_centroid(region, what)
            radii.append(centred.radius)
            return centred
        centred, moved = _with_chebyshev_centre(region, guide_point, what)
        radii.append(centred.radius)
        stage2_moved += int(moved)
        guide_distances.append(float(np.linalg.norm(centred.centre - guide_point)))
        return centred

    def _fill(slots: List[Optional[Region]], kinds: str, first_index_of) -> List[Region]:
        """Replace None slots with the nearest valid neighbour; index 0 falls forward."""
        valid = [i for i, slot in enumerate(slots) if slot is not None]
        if not valid:
            raise RegionValidityError(f"every {kinds} region is invalid")
        for i, slot in enumerate(slots):
            if slot is not None:
                continue
            previous = [j for j in valid if j < i]
            source = slots[previous[-1]] if previous else slots[min(j for j in valid if j > i)]
            slots[i] = _copy(source, f"copied_{kinds}")
        return [slot for slot in slots if slot is not None]

    failed: List[Dict[str, Any]] = []
    raw: List[Optional[Region]] = []
    for i, region in enumerate(regions):
        try:
            built = _from_adapter_region(region, "original")
            if centre_rule != "adapter":
                guide_point = stations[i] if stations is not None else built.centre
                built = _centre(built, guide_point, f"original region at station {i}")
            raw.append(built)
        except RegionValidityError as exc:
            if on_invalid == "raise":
                raise
            failed.append({"index": 2 * i, "reason": str(exc)})
            raw.append(None)
    raw_invalid = [i for i, slot in enumerate(raw) if slot is None]
    originals = raw if on_invalid == "raise" else _fill(raw, "original", None)

    overlaps_raw: List[Optional[Region]] = []
    for i in range(len(originals) - 1):
        try:
            built = _overlap_region(originals[i], originals[i + 1], i + 1)
            if centre_rule != "adapter":
                midpoint = 0.5 * (stations[i] + stations[i + 1]) if stations is not None else built.centre
                built = _centre(built, midpoint, f"overlap O_{i + 1}")
            overlaps_raw.append(built)
        except RegionValidityError as exc:
            if on_invalid == "raise":
                raise
            failed.append({"index": 2 * i + 1, "reason": str(exc)})
            overlaps_raw.append(None)
    overlap_invalid = [i for i, slot in enumerate(overlaps_raw) if slot is None]
    overlaps = overlaps_raw if on_invalid == "raise" else _fill(overlaps_raw, "overlap", None)

    unverified: List[Dict[str, Any]] = []
    for slot in raw_invalid:
        region = originals[slot]
        if stations_m is None:
            unverified.append({"index": 2 * slot,
                               "reason": "copied original region cannot be verified without stations_m"})
        elif not _covers(region, np.asarray(stations_m, dtype=np.float64)[slot]):
            unverified.append({"index": 2 * slot,
                               "reason": f"copied original region does not cover station {slot}"})
        elif blocked is None:
            unverified.append({"index": 2 * slot,
                               "reason": "copied original region cannot be verified without the occupancy map"})
        elif not _is_obstacle_free(region, blocked, resolution_m):
            unverified.append({"index": 2 * slot,
                               "reason": f"copied original region at station {slot} touches blocked cells"})
    for slot in overlap_invalid:
        unverified.append({"index": 2 * slot + 1,
                           "reason": "copied overlap region has no station to verify coverage against"})

    ordered: List[Region] = []
    for i, original in enumerate(originals):
        ordered.append(original)
        if i < len(overlaps):
            ordered.append(overlaps[i])

    if len(ordered) != 2 * ORIGINAL_REGION_COUNT - 1:
        raise RegionValidityError(f"expected {2 * ORIGINAL_REGION_COUNT - 1} regions, got {len(ordered)}")
    while len(ordered) < length:
        tail = ordered[-1]
        ordered.append(Region(A=tail.A.copy(), bias=tail.bias.copy(), centre=tail.centre.copy(),
                              vertices=tail.vertices.copy(), kind="terminal_copy", radius=tail.radius))
    if len(ordered) != length:
        raise RegionValidityError(f"expected {length} regions, got {len(ordered)}")

    m_max = max(len(r.A) for r in ordered)
    A = np.zeros((length, m_max, 2), dtype=np.float64)
    bias = np.zeros((length, m_max), dtype=np.float64)
    mask = np.zeros((length, m_max), dtype=bool)
    offsets = np.zeros((length, m_max), dtype=np.float64)
    centre = np.zeros((length, 2), dtype=np.float64)
    radius = np.zeros(length, dtype=np.float64)
    for i, region in enumerate(ordered):
        m = len(region.A)
        A[i, :m] = region.A
        bias[i, :m] = region.bias
        mask[i, :m] = True
        offsets[i, :m] = region.offsets()
        centre[i] = region.centre
        radius[i] = region.radius

    diagnostics = {
        "centre_rule": centre_rule,
        "radius_kind": {"chebyshev_guide": "chebyshev",
                        "centroid": "centroid_margin"}.get(centre_rule, "none"),
        "chebyshev_radius_min": float(np.min(radii)) if radii else None,
        "chebyshev_radius_median": float(np.median(radii)) if radii else None,
        "stage2_moved": int(stage2_moved),
        "guide_distance_median": float(np.median(guide_distances)) if guide_distances else None,
        "guide_distance_max": float(np.max(guide_distances)) if guide_distances else None,
        "edges_max": int(m_max),
        "failed_regions": failed,
        "unverified_regions": unverified,
        "copied_regions": int(sum(1 for r in ordered if r.kind.startswith("copied"))),
        "overlap_count": len(overlaps),
        "original_area_median": float(np.median([r.area for r in originals])),
        "overlap_area_median": float(np.median([r.area for r in overlaps])),
        "overlap_area_min": float(np.min([r.area for r in overlaps])),
        "min_offset": float(offsets[mask].min()),
    }
    return RegionSequence(
        regions=ordered, A=A, bias=bias, mask=mask, centre=centre,
        offsets=offsets, radius=radius, kinds=[r.kind for r in ordered],
        diagnostics=diagnostics, valid=not unverified,
    )
