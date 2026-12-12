"""Gauge-constrained convex-corridor planner for 2D occupancy maps.

    from gauge_planner import GaugePlanner

    planner = GaugePlanner(device="cuda")
    result = planner.plan_file("maze_occu_200.png", start=(-2.45, 1.05), goal=(2.90, -2.30))
    result.trajectory_m        # (160, 2) metres
    result.corridor.polygons() # 160 convex polygons, metres
    result.save("outputs/plan_maze200")
"""

from .corridor import Corridor, CorridorRegion
from .mapio import BLOCKED_COST, OccupancyMap, load_occupancy
from .paths import WeightsNotFound, doctor, weight_search_dirs
from .planner import (CENTRE_RULES, DEFAULT_MODEL, MODEL_PRESETS, GaugePlanner, PlanError,
                      PlanResult, wall_hits)

__version__ = "0.1.0"

__all__ = [
    "BLOCKED_COST",
    "CENTRE_RULES",
    "Corridor",
    "CorridorRegion",
    "DEFAULT_MODEL",
    "GaugePlanner",
    "MODEL_PRESETS",
    "OccupancyMap",
    "PlanError",
    "PlanResult",
    "WeightsNotFound",
    "__version__",
    "doctor",
    "load_occupancy",
    "wall_hits",
    "weight_search_dirs",
]
