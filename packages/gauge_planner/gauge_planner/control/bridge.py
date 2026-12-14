"""The seam between a planned trajectory and the MPCC controller.

A plan is a trajectory of N points plus N convex regions, the point of index i
constrained to the region of index i. This module turns that plan into the corridor
and the control request the controller consumes, steps the controller, and integrates
the first-order velocity lag that stands in for how a real vehicle follows a setpoint.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from ..mpcc import (Command, ControlRequest, ControllerConfig, Corridor, ControlResult,
                    MPCCController, Polyline, VehicleState)

LIVE_RATE_HZ = 10.0
"""Default control rate of a replay and of a real-time session."""
TRACK_LAG_TAU = 0.15
"""Time constant of the first-order lag between the command and the measured velocity."""
DEFAULT_SPEED = 0.4
"""Cruise speed of a replay when the caller does not ask for one, in m/s."""
DEFAULT_HORIZON = 30
"""Prediction horizon, in control steps."""
DEFAULT_ACCEL_MAX = 4.0
"""Acceleration and jerk bound handed to the solver, in m/s^2 and m/s^3."""
SPEED_LIMIT = 10.0
"""Upper bound on cruise, corridor and command speed, in m/s."""
CONSTRAINT_MARGIN_DEFAULT = 0.10
"""Uniform inward offset applied to every corridor facet, in metres."""
REPLAN_INTERVAL_DEFAULT = 0.0
"""Seconds between replans during a replay; 0 disables them."""


class ControlFault(RuntimeError):
    """Raised when the controller returns no usable command."""


def controller_config(cruise: float, horizon: int = DEFAULT_HORIZON,
                      accel_max: Optional[float] = None, *,
                      rate_hz: float = LIVE_RATE_HZ) -> ControllerConfig:
    """The controller settings a plan is tracked with, at one control rate."""
    accel = DEFAULT_ACCEL_MAX if accel_max is None else float(accel_max)
    return ControllerConfig(horizon=int(horizon), dt=1.0 / float(rate_hz),
                            v_cruise=float(cruise), tau=TRACK_LAG_TAU,
                            v_max=SPEED_LIMIT, c_max=SPEED_LIMIT, nu_max=SPEED_LIMIT,
                            a_max=accel)


def corridor_from_plan(plan: Dict[str, Any],
                       margin: float = CONSTRAINT_MARGIN_DEFAULT) -> Corridor:
    """The tube a plan is tracked inside: its arc length, its regions, and their offset."""
    return Corridor(plan["arc_length"], plan["regions"], float(margin))


def update_request(plan: Dict[str, Any], margin: float,
                   identifier: int) -> ControlRequest:
    """A Command.UPDATE request that swaps the tracked trajectory and corridor."""
    return ControlRequest(Command.UPDATE, np.asarray(plan["trajectory_m"], dtype=np.float64),
                          corridor_from_plan(plan, margin), identifier)


def step(controller: MPCCController, position, velocity, yaw,
         request: ControlRequest) -> ControlResult:
    """One controller step; raises ControlFault when the command is not usable."""
    state = VehicleState(np.r_[position, 0.0], np.r_[velocity, 0.0], yaw)
    result = controller.step(state, request)
    if not result.command_valid:
        raise ControlFault(f"MPCC 无有效指令 {result.reason} {result.debug.detail}")
    return result


def advance(position, velocity, yaw, result: ControlResult, config: ControllerConfig):
    """Integrate the first-order velocity lag one step forward."""
    command = result.velocity[:2]
    return (position + config.d * velocity + config.e * command,
            config.alpha * velocity + config.b * command,
            yaw + config.dt * result.yaw_rate)


def contour_error(path: Polyline, position, progress: float) -> float:
    """Signed normal distance from the vehicle to its reference point on the path."""
    point, _, normal = path.pose(progress)
    return float(normal @ (position - point))


def switch_overlay(debug) -> Optional[Dict[str, Any]]:
    """Where a switch is stopping, before display decimation."""
    if debug.mode != "BRAKING":
        return None
    xy = debug.predicted_positions.T.round(4)
    return {"stop": xy[-1].tolist(), "cause": debug.direct_reject_reason,
            "left": None if debug.remaining_old_path_length is None
            else round(float(debug.remaining_old_path_length), 3),
            "need": None if debug.estimated_stopping_distance is None
            else round(float(debug.estimated_stopping_distance), 3)}


def jsonable(value: Any) -> Any:
    """numpy to plain python; non-finite floats become null (JSON has no NaN)."""
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, (np.floating, float)):
        return None if not np.isfinite(float(value)) else round(float(value), 6)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    return value


def arc_length_of(trajectory) -> np.ndarray:
    """Cumulative arc length of a polyline, starting at 0."""
    points = np.asarray(trajectory, dtype=np.float64)
    return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])


def plan_from_result(result) -> Dict[str, Any]:
    """The control plan of a `PlanResult`: trajectory, arc length, corridor halfspaces."""
    trajectory = np.asarray(result.trajectory_m, dtype=np.float64)
    regions = [{"A": np.asarray(region.A, dtype=np.float64),
                "bias": np.asarray(region.bias, dtype=np.float64)}
               for region in result.corridor.regions]
    return {"trajectory_m": trajectory, "arc_length": arc_length_of(trajectory),
            "regions": regions}


def load_plan(directory: str | Path) -> Dict[str, Any]:
    """Rebuild a control plan from what `PlanResult.save` wrote.

    `trajectory.npy` (or `trajectory.csv`) holds the points and `corridor.json` holds
    one halfspace block per station, which is exactly what the controller needs.
    """
    directory = Path(directory)
    points_path = directory / "trajectory.npy"
    if points_path.is_file():
        trajectory = np.load(points_path)
    else:
        csv_path = directory / "trajectory.csv"
        if not csv_path.is_file():
            raise FileNotFoundError(
                f"{directory} has neither trajectory.npy nor trajectory.csv")
        rows = csv_path.read_text(encoding="utf-8").strip().splitlines()[1:]
        trajectory = np.array([[float(part) for part in row.split(",")[1:3]]
                               for row in rows if row.strip()], dtype=np.float64)
    corridor_path = directory / "corridor.json"
    if not corridor_path.is_file():
        raise FileNotFoundError(f"{corridor_path} is missing; a plan needs its corridor")
    payload = json.loads(corridor_path.read_text(encoding="utf-8"))
    regions = [{"A": np.asarray(region["halfspaces"]["A"], dtype=np.float64),
                "bias": np.asarray(region["halfspaces"]["bias"], dtype=np.float64)}
               for region in payload["regions"]]
    if len(regions) != len(trajectory):
        raise ValueError(f"{directory} has {len(regions)} regions for "
                         f"{len(trajectory)} points")
    return {"trajectory_m": trajectory, "arc_length": arc_length_of(trajectory),
            "regions": regions}


@dataclass
class PlanCandidate:
    """A plan offered to a replay or a live session, with what the planner reported.

    `wall_hits` and `inside_fraction` are the plan's own safety checks. A session
    refuses a candidate whose points sit in a blocked cell or whose last point stops
    short of the goal, so a bad replan never replaces a good path.
    """

    trajectory_m: np.ndarray
    arc_length: np.ndarray
    regions: Sequence[Any]
    wall_hits: int = 0
    inside_fraction: Optional[float] = None
    end_m: Optional[np.ndarray] = None
    payload: Dict[str, Any] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)

    @classmethod
    def from_plan(cls, plan: Dict[str, Any], **extra) -> "PlanCandidate":
        """Wrap a control plan; `extra` carries the reported checks and payload."""
        trajectory = np.asarray(plan["trajectory_m"], dtype=np.float64)
        return cls(trajectory_m=trajectory,
                   arc_length=np.asarray(plan["arc_length"], dtype=np.float64),
                   regions=list(plan["regions"]),
                   end_m=trajectory[-1].copy() if len(trajectory) else None, **extra)

    def to_plan(self) -> Dict[str, Any]:
        return {"trajectory_m": np.asarray(self.trajectory_m, dtype=np.float64),
                "arc_length": np.asarray(self.arc_length, dtype=np.float64),
                "regions": list(self.regions)}
