"""Gauge-constrained convex-corridor planner, MPCC tracking and a real-time session.

Planning:

    from gauge_planner import GaugePlanner

    planner = GaugePlanner(device="cuda")
    result = planner.plan_file("maze_occu_200.png", start=(-2.45, 1.05), goal=(2.90, -2.30))
    result.trajectory_m        # (160, 2) metres
    result.corridor.polygons() # 160 convex polygons, metres
    result.save("outputs/plan_maze200")

Offline tracking of a saved plan through the MPCC controller:

    from gauge_planner import load_plan, replay_plan

    replay = replay_plan(load_plan("outputs/plan_maze200"), speed=0.4)
    replay.summary["finished"]

Closed-loop real-time tracking, where the planner replans while the controller runs:

    from gauge_planner import GaugeRealtimeSession, run_closed_loop

    session = GaugeRealtimeSession(planner, occupancy, speed=0.4)
    session.start(start_m, goal_m)
    run = run_closed_loop(session, max_seconds=60.0)

The browser panel lives in `gauge_planner.panel` and is imported on demand:

    from gauge_planner.panel import serve
"""

from .closed_loop import GaugeRealtimeSession, run_closed_loop
from .control import ControlFault, PlanCandidate, ReplayResult, load_plan, replay_plan
from .corridor import Corridor, CorridorRegion
from .mapio import BLOCKED_COST, OccupancyMap, load_occupancy
from .paths import WeightsNotFound, doctor, weight_search_dirs
from .planner import (DEFAULT_MODEL, MODEL_PRESETS, GaugePlanner, PlanError, PlanResult,
                      wall_hits)

__version__ = "0.2.0"

__all__ = [
    "BLOCKED_COST",
    "ControlFault",
    "Corridor",
    "CorridorRegion",
    "DEFAULT_MODEL",
    "GaugePlanner",
    "GaugeRealtimeSession",
    "MODEL_PRESETS",
    "OccupancyMap",
    "PlanCandidate",
    "PlanError",
    "PlanResult",
    "ReplayResult",
    "WeightsNotFound",
    "__version__",
    "doctor",
    "load_occupancy",
    "load_plan",
    "replay_plan",
    "run_closed_loop",
    "wall_hits",
    "weight_search_dirs",
]


def __getattr__(name: str):
    """Import the panel only when asked for, so `import gauge_planner` stays torch-free."""
    if name in {"PanelCore", "LiveSession", "serve"}:
        from . import panel

        return getattr(panel, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

