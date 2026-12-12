"""The single geometric output type of the library (contract section 4).

A ``Region`` carries the ellipse twice: in metres, which is what a planner consumes,
and in patch cells, which is what the network produced. Both are kept so no caller has
to convert by hand.

The half-space form is the authoritative boundary. ``halfspaces`` is ``(A, bias)`` with
``A @ x <= bias``, metres on both sides, so it feeds a QP directly. The ellipse fields
are the analytic shape the network regressed, and their ordered pair (major, minor) hides
the label convention, where the training label's first axis is the *minor* one.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np

from .common.halfspaces import (constraints_to_vertices, polygon_area,
                                polygon_areas_batch, vertices_from_halfspaces_batch)


class RegionError(RuntimeError):
    """Every failure raised by iris_region carries this type (contract section 3)."""


@dataclass
class Region:
    """One convex safe region around one station."""

    algorithm: str
    center_metres: np.ndarray
    semi_axis_major_metres: float
    semi_axis_minor_metres: float
    angle_rad: float
    halfspaces: Tuple[np.ndarray, np.ndarray]
    vertices_metres: Optional[np.ndarray]
    station_inside: bool
    area_square_metres: float
    center_cells: np.ndarray
    semi_axis_major_cells: float
    semi_axis_minor_cells: float

    def contains(self, points_metres, tolerance: float = 0.0):
        """Boolean mask: which of the (N, 2) points satisfy every half-space."""
        a_mat, b_vec = self.halfspaces
        points = np.atleast_2d(np.asarray(points_metres, dtype=float)).reshape(-1, 2)
        residuals = points @ np.asarray(a_mat, dtype=float).T - np.asarray(b_vec, dtype=float)
        return np.all(residuals <= float(tolerance), axis=1)

    def as_dict(self) -> dict:
        return {
            "algorithm": self.algorithm,
            "center_metres": np.asarray(self.center_metres, dtype=float).tolist(),
            "semi_axis_major_metres": float(self.semi_axis_major_metres),
            "semi_axis_minor_metres": float(self.semi_axis_minor_metres),
            "angle_rad": float(self.angle_rad),
            "area_square_metres": float(self.area_square_metres),
            "station_inside": bool(self.station_inside),
            "num_halfspaces": int(np.asarray(self.halfspaces[0]).shape[0]),
            "num_vertices": 0 if self.vertices_metres is None else int(len(self.vertices_metres)),
        }

    def __repr__(self) -> str:
        cx, cy = np.asarray(self.center_metres, dtype=float).reshape(2)
        return (
            "%s(center=(%.3f, %.3f) m, axes=(%.3f, %.3f) m, angle=%.4f rad, "
            "area=%.4f m2, station_inside=%s)" % (
                self.algorithm, cx, cy, self.semi_axis_major_metres,
                self.semi_axis_minor_metres, self.angle_rad,
                self.area_square_metres, bool(self.station_inside))
        )


def order_axes(semi_axis_a_cells: float, semi_axis_b_cells: float, angle_rad: float):
    """Sort the two semi-axes by length and put the angle on the longer one.

    The dataset label comes from an ascending eigen-decomposition, so its first axis is
    the *minor* one; the network keeps that convention. Sorting here is what lets a
    caller read ``semi_axis_major`` without knowing which label slot was which.
    If the first axis is already the longer one the angle is returned unchanged,
    otherwise it turns by a quarter turn onto the other axis.
    """
    a_cells = float(semi_axis_a_cells)
    b_cells = float(semi_axis_b_cells)
    if a_cells >= b_cells:
        return a_cells, b_cells, float(angle_rad)
    return b_cells, a_cells, float(angle_rad) + 0.5 * math.pi


def make_region(algorithm, center_cells, semi_axis_a_cells, semi_axis_b_cells, angle_rad,
                a_mat_cells, b_vec_cells, patch_size=128, metres_per_cell=1.0,
                origin_metres=(0.0, 0.0), station_metres=None) -> Region:
    """Build a ``Region`` from a patch-frame fit.

    Mapping: ``x_metres = origin_metres + x_cells * metres_per_cell``, where
    ``origin_metres`` is the world position of patch cell (0, 0). The half-space
    normals stay unit length in metres because the map is a similarity, so only the
    offset changes: ``A @ x_metres <= s * b_cells + A @ origin_metres``.

    station_metres is the probe point the caller cares about; it defaults to the patch
    centre, which is the point both algorithms are trained to keep inside the ellipse.
    """
    scale = float(metres_per_cell)
    if not np.isfinite(scale) or scale <= 0.0:
        raise RegionError("metres_per_cell must be positive and finite, got %r" % (metres_per_cell,))

    center_cells = np.asarray(center_cells, dtype=float).reshape(2)
    origin = np.asarray(origin_metres, dtype=float).reshape(2)
    a_mat = np.asarray(a_mat_cells, dtype=float).reshape(-1, 2)
    b_vec = np.asarray(b_vec_cells, dtype=float).reshape(-1)
    if a_mat.shape[0] != b_vec.shape[0]:
        raise RegionError("half-space normal and offset counts differ: %d vs %d"
                          % (a_mat.shape[0], b_vec.shape[0]))

    major_cells, minor_cells, major_angle = order_axes(semi_axis_a_cells, semi_axis_b_cells, angle_rad)
    center_metres = origin + center_cells * scale
    b_metres = scale * b_vec + a_mat @ origin

    vertices = constraints_to_vertices(a_mat, b_metres, center_metres)
    area = polygon_area(vertices) if vertices is not None else 0.0

    if station_metres is None:
        station = origin + 0.5 * float(patch_size) * scale
    else:
        station = np.asarray(station_metres, dtype=float).reshape(2)
    residuals = a_mat @ station - b_metres
    inside = bool(np.all(residuals <= 1e-9))

    return Region(
        algorithm=algorithm,
        center_metres=center_metres,
        semi_axis_major_metres=major_cells * scale,
        semi_axis_minor_metres=minor_cells * scale,
        angle_rad=float(major_angle),
        halfspaces=(a_mat.copy(), b_metres.copy()),
        vertices_metres=None if vertices is None else np.asarray(vertices, dtype=float),
        station_inside=inside,
        area_square_metres=float(area),
        center_cells=center_cells,
        semi_axis_major_cells=float(major_cells),
        semi_axis_minor_cells=float(minor_cells),
    )

def build_regions(algorithm, centers_cells, semi_axis_a_cells, semi_axis_b_cells, angles_rad,
                  a_stack, b_stack, face_counts, patch_size=128, metres_per_cell=1.0,
                  origins_metres=None, stations_metres=None):
    """The batch form of make_region: same result, one vectorised vertex pass.

    Inputs are padded stacks: a_stack is (N, F, 2), b_stack is (N, F) and face_counts
    says how many of the F rows each sample owns. Vertices and areas are computed for
    the whole batch instead of calling scipy once per region, which is where the
    single-sample path spends most of its time on a large call.
    """
    scale = float(metres_per_cell)
    if not np.isfinite(scale) or scale <= 0.0:
        raise RegionError("metres_per_cell must be positive and finite, got %r" % (metres_per_cell,))

    centers = np.asarray(centers_cells, dtype=float).reshape(-1, 2)
    a_pad = np.asarray(a_stack, dtype=float)
    b_pad = np.asarray(b_stack, dtype=float)
    counts = np.asarray(face_counts, dtype=np.int64).reshape(-1)
    total = centers.shape[0]
    if total == 0:
        return []
    if a_pad.ndim != 3 or a_pad.shape[2] != 2 or a_pad.shape[0] != total:
        raise RegionError("a_stack must be (N, F, 2) with N=%d, got shape %r"
                          % (total, a_pad.shape))
    if b_pad.shape != a_pad.shape[:2]:
        raise RegionError("b_stack must be (N, F) matching a_stack, got shape %r"
                          % (b_pad.shape,))
    if counts.shape[0] != total:
        raise RegionError("face_counts must have one entry per sample, got %r" % (counts.shape,))

    major_cells = np.maximum(np.asarray(semi_axis_a_cells, dtype=float).reshape(-1),
                             np.asarray(semi_axis_b_cells, dtype=float).reshape(-1))
    minor_cells = np.minimum(np.asarray(semi_axis_a_cells, dtype=float).reshape(-1),
                             np.asarray(semi_axis_b_cells, dtype=float).reshape(-1))
    angles = np.asarray(angles_rad, dtype=float).reshape(-1)
    major_angles = np.where(np.asarray(semi_axis_a_cells, dtype=float).reshape(-1)
                            >= np.asarray(semi_axis_b_cells, dtype=float).reshape(-1),
                            angles, angles + 0.5 * math.pi)

    if origins_metres is None:
        origins = np.zeros((total, 2), dtype=float)
    else:
        origins = np.asarray(origins_metres, dtype=float).reshape(total, 2)
    centers_metres = origins + centers * scale
    b_metres = scale * b_pad + np.einsum("nfk,nk->nf", a_pad, origins)

    vertices, kept = vertices_from_halfspaces_batch(a_pad, b_metres, counts)
    areas = polygon_areas_batch(vertices, kept)

    if stations_metres is None:
        stations = origins + 0.5 * float(patch_size) * scale
    else:
        stations = np.asarray(stations_metres, dtype=float).reshape(total, 2)
    residuals = np.einsum("nfk,nk->nf", a_pad, stations) - b_metres
    slots = np.arange(a_pad.shape[1])[None, :]
    residuals = np.where(slots < counts[:, None], residuals, -np.inf)
    inside = np.all(residuals <= 1e-9, axis=1)

    regions = []
    for index in range(total):
        faces = int(counts[index])
        has_polygon = int(kept[index]) >= 3
        regions.append(Region(
            algorithm=algorithm,
            center_metres=centers_metres[index],
            semi_axis_major_metres=float(major_cells[index] * scale),
            semi_axis_minor_metres=float(minor_cells[index] * scale),
            angle_rad=float(major_angles[index]),
            halfspaces=(a_pad[index, :faces].copy(), b_metres[index, :faces].copy()),
            vertices_metres=vertices[index, :int(kept[index])].copy() if has_polygon else None,
            station_inside=bool(inside[index]),
            area_square_metres=float(areas[index]),
            center_cells=centers[index],
            semi_axis_major_cells=float(major_cells[index]),
            semi_axis_minor_cells=float(minor_cells[index]),
        ))
    return regions
