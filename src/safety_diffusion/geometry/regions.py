"""Assemble the 180 point-wise convex regions of one trajectory.

Input: the 90 ordered regions returned by the project's Neural-IRIS adapter.
Output: `A_1, O_1, A_2, O_2, ..., O_89, A_90, A_90` with halfspaces, centres,
edge masks and region types, padded to a rectangular batch of arrays.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Sequence

import numpy as np

from .halfspaces import (
    AREA_EPS,
    GeometryError,
    area,
    centroid,
    halfspaces_from_vertices,
    intersect_polygons,
    normalise_halfspaces,
)

REGION_LENGTH = 180
ORIGINAL_REGION_COUNT = 90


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

    @property
    def area(self) -> float:
        return area(self.vertices)

    def offsets(self) -> np.ndarray:
        """Centred boundary distances d_j = b_j - a_j . centre, all positive."""
        return self.bias - self.A @ self.centre


@dataclass
class RegionSequence:
    """180 padded regions plus the diagnostics of one sample."""

    regions: List[Region]
    A: np.ndarray            # (180, M, 2)
    bias: np.ndarray         # (180, M)
    mask: np.ndarray         # (180, M) bool, True for a real edge
    centre: np.ndarray       # (180, 2)
    offsets: np.ndarray      # (180, M) d_j, zero where masked out
    kinds: List[str] = field(default_factory=list)
    diagnostics: Dict[str, Any] = field(default_factory=dict)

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
    vertices = intersect_polygons(left.vertices, right.vertices)
    if vertices is None:
        raise RegionValidityError(f"overlap O_{index} is empty or degenerate")
    centre = centroid(vertices)
    A, bias = halfspaces_from_vertices(vertices)
    offsets = bias - A @ centre
    if not np.all(offsets > 0.0):
        raise RegionValidityError(f"overlap O_{index} centroid is not strictly inside (min d = {offsets.min():.3e})")
    return Region(A=A, bias=bias, centre=centre, vertices=vertices, kind="overlap")


def build_region_sequence(regions: Sequence[Any], length: int = REGION_LENGTH,
                          on_invalid: str = "raise") -> RegionSequence:
    """Build the padded 180-region sequence from 90 adapter regions.

    `on_invalid="raise"` (the default) refuses a sample that contains a region
    without a usable interior. `on_invalid="copy_previous"` replaces the
    offending region with the previous valid one, exactly like the documented
    terminal copy, and records every replacement in `diagnostics`.
    """
    if on_invalid not in ("raise", "copy_previous"):
        raise ValueError(f"unknown on_invalid policy: {on_invalid}")
    if len(regions) != ORIGINAL_REGION_COUNT:
        raise RegionValidityError(f"expected {ORIGINAL_REGION_COUNT} Neural-IRIS regions, got {len(regions)}")

    def _copy(source: Region, kind: str) -> Region:
        return Region(A=source.A.copy(), bias=source.bias.copy(), centre=source.centre.copy(),
                      vertices=source.vertices.copy(), kind=kind)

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
            raw.append(_from_adapter_region(region, "original"))
        except RegionValidityError as exc:
            if on_invalid == "raise":
                raise
            failed.append({"index": 2 * i, "reason": str(exc)})
            raw.append(None)
    originals = raw if on_invalid == "raise" else _fill(raw, "original", None)

    overlaps_raw: List[Optional[Region]] = []
    for i in range(len(originals) - 1):
        try:
            overlaps_raw.append(_overlap_region(originals[i], originals[i + 1], i + 1))
        except RegionValidityError as exc:
            if on_invalid == "raise":
                raise
            failed.append({"index": 2 * i + 1, "reason": str(exc)})
            overlaps_raw.append(None)
    overlaps = overlaps_raw if on_invalid == "raise" else _fill(overlaps_raw, "overlap", None)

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
                              vertices=tail.vertices.copy(), kind="terminal_copy"))
    if len(ordered) != length:
        raise RegionValidityError(f"expected {length} regions, got {len(ordered)}")

    m_max = max(len(r.A) for r in ordered)
    A = np.zeros((length, m_max, 2), dtype=np.float64)
    bias = np.zeros((length, m_max), dtype=np.float64)
    mask = np.zeros((length, m_max), dtype=bool)
    offsets = np.zeros((length, m_max), dtype=np.float64)
    centre = np.zeros((length, 2), dtype=np.float64)
    for i, region in enumerate(ordered):
        m = len(region.A)
        A[i, :m] = region.A
        bias[i, :m] = region.bias
        mask[i, :m] = True
        offsets[i, :m] = region.offsets()
        centre[i] = region.centre

    diagnostics = {
        "edges_max": int(m_max),
        "failed_regions": failed,
        "copied_regions": int(sum(1 for r in ordered if r.kind.startswith("copied"))),
        "overlap_count": len(overlaps),
        "original_area_median": float(np.median([r.area for r in originals])),
        "overlap_area_median": float(np.median([r.area for r in overlaps])),
        "overlap_area_min": float(np.min([r.area for r in overlaps])),
        "min_offset": float(offsets[mask].min()),
    }
    return RegionSequence(
        regions=ordered, A=A, bias=bias, mask=mask, centre=centre,
        offsets=offsets, kinds=[r.kind for r in ordered], diagnostics=diagnostics,
    )