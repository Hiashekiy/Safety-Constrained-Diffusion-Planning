"""Configuration and failure taxonomy for the 2D FIRI safe-corridor builder."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict


class FailureCode(str, Enum):
    """Every way the corridor construction may refuse to produce a region."""

    INVALID_LOCAL_REGION = "INVALID_LOCAL_REGION"
    INVALID_SEED_POINT = "INVALID_SEED_POINT"
    EMPTY_OR_DEGENERATE_INTERSECTION = "EMPTY_OR_DEGENERATE_INTERSECTION"
    ANCHOR_CONSTRUCTION_FAILED = "ANCHOR_CONSTRUCTION_FAILED"
    SEED_HULL_COLLIDES_WITH_OBSTACLE = "SEED_HULL_COLLIDES_WITH_OBSTACLE"
    FIRI_INITIALIZATION_FAILED = "FIRI_INITIALIZATION_FAILED"
    FIRI_OPTIMIZATION_FAILED = "FIRI_OPTIMIZATION_FAILED"
    FIRI_SEED_NOT_CONTAINED = "FIRI_SEED_NOT_CONTAINED"
    FIRI_OUTPUT_UNBOUNDED = "FIRI_OUTPUT_UNBOUNDED"
    FIRI_OUTPUT_DEGENERATE = "FIRI_OUTPUT_DEGENERATE"
    FIRI_OUTPUT_COLLISION = "FIRI_OUTPUT_COLLISION"
    BRIDGE_INTERSECTION_INVALID = "BRIDGE_INTERSECTION_INVALID"
    CORRIDOR_ADJACENCY_INVALID = "CORRIDOR_ADJACENCY_INVALID"
    CORRIDOR_COUNT_MISMATCH = "CORRIDOR_COUNT_MISMATCH"

    __str__ = str.__str__


class CorridorError(RuntimeError):
    """A construction step refused to produce a region, with a machine-readable code."""

    def __init__(self, code: FailureCode, message: str, **details: Any) -> None:
        super().__init__(f"{code.value}: {message}")
        self.code = code
        self.message = message
        self.details: Dict[str, Any] = dict(details)


@dataclass(frozen=True)
class CorridorConfig:
    """All tunable numbers of the 2D FIRI corridor, in metres unless stated."""

    # Section 3: geometry and adjacency.
    overlap_inradius_eps: float = 1e-3
    geometry_eps: float = 1e-9
    resolution_m: float = 0.1
    collision_clearance: float = 0.02
    minimum_corridor_inradius: float = 1e-3
    # Slack allowed for pieces inherited unchanged from an input local region. The
    # region adapter certifies its polygons on a 1.56 cm patch grid, so an inherited
    # polygon reaches into a wall cell by up to a quarter of a map cell: 640 regions
    # over eight dataset maps need at most 2.5 cm. Bridges that this module grows are
    # always checked against the inflated cells with no slack.
    inherited_obstacle_tolerance: float = 0.03

    # Section 5: anchors.
    anchor_radius_max: float = 0.25
    anchor_radius_ratio: float = 0.5
    anchor_polygon_vertices: int = 8
    minimum_anchor_area: float = 1e-3
    anchor_shrink_ratio: float = 0.5
    anchor_max_shrinks: int = 3

    # Section 4: FIRI.
    firi_max_iterations: int = 10
    firi_convergence_eps: float = 1e-3
    firi_max_collision_refinements: int = 8
    firi_obstacle_margin: float = 0.02
    local_roi_margin: float = 0.5

    # Section 4.3: MVIE and its L-BFGS. The penalty and smoothing values follow the
    # vendored GCOPTER implementation (third_party/gcopter).
    mvie_penalty: float = 1e3
    mvie_smooth_mu: float = 1e-2
    mvie_lambda_eps: float = 1e-3
    lbfgs_memory: int = 18
    lbfgs_max_iterations: int = 200
    lbfgs_gtol: float = 1e-7

    def validated(self) -> "CorridorConfig":
        """Reject configurations that would make the construction meaningless."""
        if self.overlap_inradius_eps <= 0.0:
            raise CorridorError(FailureCode.INVALID_LOCAL_REGION,
                                "overlap_inradius_eps must be positive")
        if self.minimum_corridor_inradius <= 0.0:
            raise CorridorError(FailureCode.INVALID_LOCAL_REGION,
                                "minimum_corridor_inradius must be positive")
        if self.anchor_polygon_vertices < 3:
            raise CorridorError(FailureCode.ANCHOR_CONSTRUCTION_FAILED,
                                "an anchor polygon needs at least 3 vertices")
        if self.firi_max_iterations < 1:
            raise CorridorError(FailureCode.FIRI_OPTIMIZATION_FAILED,
                                "firi_max_iterations must be at least 1")
        if self.inherited_obstacle_tolerance < 0.0:
            raise CorridorError(FailureCode.INVALID_LOCAL_REGION,
                                "inherited_obstacle_tolerance must not be negative")
        if not 0.0 < self.anchor_radius_ratio <= 1.0:
            raise CorridorError(FailureCode.ANCHOR_CONSTRUCTION_FAILED,
                                "anchor_radius_ratio must lie in (0, 1]")
        return self


DEFAULT_CONFIG = CorridorConfig()