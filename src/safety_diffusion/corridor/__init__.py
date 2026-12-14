"""Two-dimensional FIRI and convex safe-corridor construction (plan sections 3-7).

The package replaces the naive pairwise overlap construction of
``safety_diffusion.geometry.regions`` with the two-branch corridor of the plan:
when two consecutive local regions overlap with a usable inradius the corridor
keeps the plain intersection, otherwise it grows a FIRI bridge that is guaranteed
to intersect both neighbours with positive area.
"""

from .anchors import AnchorSeed, anchor_vertices, build_anchor_seed
from .config import DEFAULT_CONFIG, CorridorConfig, CorridorError, FailureCode
from .corridor import (Adjacency, CorridorPiece, CorridorResult, LocalRegion,
                       PairDiagnostics, build_corridor, make_local_region)
from .firi2d import FiriResult, firi_2d
from .geometry2d import (chebyshev_ball, chebyshev_inradius, polygon_from_halfspaces,
                         rects_from_mask, separating_plane_through)
from .mvie2d import Ellipse2D, max_volume_inscribed_ellipse

__all__ = [
    "Adjacency",
    "AnchorSeed",
    "CorridorConfig",
    "CorridorPiece",
    "CorridorResult",
    "CorridorError",
    "DEFAULT_CONFIG",
    "Ellipse2D",
    "FailureCode",
    "FiriResult",
    "LocalRegion",
    "PairDiagnostics",
    "anchor_vertices",
    "build_anchor_seed",
    "build_corridor",
    "chebyshev_ball",
    "chebyshev_inradius",
    "firi_2d",
    "make_local_region",
    "max_volume_inscribed_ellipse",
    "polygon_from_halfspaces",
    "rects_from_mask",
    "separating_plane_through",
]
