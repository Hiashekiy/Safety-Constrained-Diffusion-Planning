"""Convex halfspace geometry, polygon intersections and the 180-region sequence."""

from .halfspaces import (
    area,
    centroid,
    halfspaces_from_vertices,
    intersect_polygons,
    normalise_halfspaces,
    vertices_from_halfspaces,
)
from .regions import Region, RegionSequence, RegionValidityError, build_region_sequence

__all__ = [
    "Region",
    "RegionSequence",
    "RegionValidityError",
    "build_region_sequence",
    "area",
    "centroid",
    "halfspaces_from_vertices",
    "intersect_polygons",
    "normalise_halfspaces",
    "vertices_from_halfspaces",
]
