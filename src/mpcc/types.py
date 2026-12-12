"""Pure data types, configuration and reason codes for the MPCC module.

This module deliberately has no dependency on HPIPM.  Geometry, model and
cost code can therefore be imported and unit-tested without the native
solver being installed.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, replace
from enum import IntEnum
from typing import Any, Mapping, Optional, Sequence, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# reason codes (section 7.3 of the specification)
# ---------------------------------------------------------------------------


class Reason:
    """Fixed reason codes.  Additional codes are never invented on the fly."""

    OK = "OK"
    HOLDING = "HOLDING"
    FINISHED = "FINISHED"
    NO_PATH = "NO_PATH"
    INVALID_PLAN = "INVALID_PLAN"
    STALE_UPDATE = "STALE_UPDATE"
    ID_CONFLICT = "ID_CONFLICT"
    AMBIGUOUS_PROJECTION = "AMBIGUOUS_PROJECTION"
    OUTSIDE_NEW_CORRIDOR = "OUTSIDE_NEW_CORRIDOR"
    GOAL_OUTSIDE_CORRIDOR = "GOAL_OUTSIDE_CORRIDOR"
    NO_CORRIDOR_CHAIN = "NO_CORRIDOR_CHAIN"
    QP_FAILED = "QP_FAILED"
    TIMEOUT = "TIMEOUT"
    HARD_VIOLATION = "HARD_VIOLATION"
    INVALID_STATE = "INVALID_STATE"
    NO_VALID_COMMAND = "NO_VALID_COMMAND"
    BRAKING = "BRAKING"
    WAITING_REPLAN = "WAITING_REPLAN"
    BRAKE_INFEASIBLE = "BRAKE_INFEASIBLE"

    ALL = (
        OK,
        HOLDING,
        FINISHED,
        NO_PATH,
        INVALID_PLAN,
        STALE_UPDATE,
        ID_CONFLICT,
        AMBIGUOUS_PROJECTION,
        OUTSIDE_NEW_CORRIDOR,
        GOAL_OUTSIDE_CORRIDOR,
        NO_CORRIDOR_CHAIN,
        QP_FAILED,
        TIMEOUT,
        HARD_VIOLATION,
        INVALID_STATE,
        NO_VALID_COMMAND,
        BRAKING,
        WAITING_REPLAN,
        BRAKE_INFEASIBLE,
    )


class Command(IntEnum):
    """The three externally visible instructions."""

    UPDATE = 1
    CONTINUE = 0
    HOVER = 2


class Mode(IntEnum):
    """Running mode of the controller (section 2 of the rework plan)."""

    TRACKING = 0
    BRAKING = 1
    HOVERING = 2
    REPLANNING = 3


class HoldReason:
    """Why the controller stopped holding the trajectory it was tracking."""

    USER_HOVER = "USER_HOVER"
    SWITCH_STOPPED = "SWITCH_STOPPED"
    GOAL_FINISHED = "GOAL_FINISHED"
    WAIT_REPLAN = "WAIT_REPLAN"


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------


def wrap_angle(angle: float) -> float:
    """Wrap an angle to ``(-pi, pi]``."""

    return float(math.atan2(math.sin(angle), math.cos(angle)))


def as_float_array(value: Any, shape: Tuple[int, ...], name: str) -> np.ndarray:
    """Return a finite float64 copy of ``value`` with an exact shape."""

    arr = np.array(value, dtype=float, copy=True)
    if arr.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")
    return arr


# ---------------------------------------------------------------------------
# geometry containers
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Region:
    """Half-space description ``A p <= bias`` of one convex region."""

    A: np.ndarray
    bias: np.ndarray

    def __post_init__(self) -> None:
        A = np.array(self.A, dtype=float, copy=True)
        bias = np.array(self.bias, dtype=float, copy=True)
        if A.ndim != 2 or A.shape[1] != 2 or A.shape[0] < 1:
            raise ValueError("Region.A must have shape (mi, 2) with mi >= 1")
        if bias.shape != (A.shape[0],):
            raise ValueError("Region.bias must have one entry per row of A")
        if not np.all(np.isfinite(A)) or not np.all(np.isfinite(bias)):
            raise ValueError("Region contains non-finite values")
        object.__setattr__(self, "A", A)
        object.__setattr__(self, "bias", bias)

    @property
    def size(self) -> int:
        return int(self.A.shape[0])

    def clearance(self, point: np.ndarray) -> float:
        """Signed distance to the nearest face (positive inside)."""

        p = np.asarray(point, dtype=float).reshape(2)
        return float(np.min(self.bias - self.A @ p))


@dataclass(frozen=True, eq=False)
class Corridor:
    """Ordered convex corridor attached to a path arc length coordinate."""

    arc_length: np.ndarray
    regions: Tuple[Region, ...]
    margin_m: float = 0.0

    def __post_init__(self) -> None:
        arc = np.array(self.arc_length, dtype=float, copy=True)
        if arc.ndim != 1:
            raise ValueError("Corridor.arc_length must be one-dimensional")
        if not np.all(np.isfinite(arc)):
            raise ValueError("Corridor.arc_length contains non-finite values")
        regions = tuple(self.region_from_any(r) for r in self.regions)
        for region in regions:
            if not isinstance(region, Region):
                raise ValueError("Corridor.regions must contain Region objects")
        if not math.isfinite(float(self.margin_m)):
            raise ValueError("Corridor.margin_m must be finite")
        object.__setattr__(self, "arc_length", arc)
        object.__setattr__(self, "regions", regions)

    # -- construction helpers -------------------------------------------------

    @staticmethod
    def region_from_any(item: Any) -> Region:
        if isinstance(item, Region):
            return item
        if isinstance(item, Mapping):
            A = item["A"]
            bias = item["bias"] if "bias" in item else item["b"]
            return Region(A=A, bias=bias)
        if hasattr(item, "A") and (hasattr(item, "bias") or hasattr(item, "b")):
            bias = getattr(item, "bias") if hasattr(item, "bias") else getattr(item, "b")
            return Region(A=getattr(item, "A"), bias=bias)
        raise ValueError(f"cannot interpret corridor region of type {type(item)!r}")

    @classmethod
    def from_payload(cls, payload: Any) -> "Corridor":
        """Accept a ``Corridor``, a mapping or an object with the same fields."""

        if isinstance(payload, Corridor):
            return payload
        if isinstance(payload, Mapping):
            arc = payload["arc_length"]
            regions = payload["regions"]
            margin = payload.get("margin_m", 0.0)
        else:
            arc = getattr(payload, "arc_length")
            regions = getattr(payload, "regions")
            margin = getattr(payload, "margin_m", 0.0)
        return cls(
            arc_length=arc,
            regions=tuple(cls.region_from_any(item) for item in regions),
            margin_m=float(margin),
        )

    def digest(self) -> bytes:
        """Stable digest used for payload de-duplication."""

        h = hashlib.sha256()
        h.update(np.asarray(self.arc_length, dtype="<f8").tobytes())
        h.update(np.array([self.margin_m], dtype="<f8").tobytes())
        for region in self.regions:
            h.update(np.asarray(region.A, dtype="<f8").tobytes())
            h.update(np.asarray(region.bias, dtype="<f8").tobytes())
        return h.digest()


def trajectory_digest(trajectory: Any) -> bytes:
    """Stable digest of a raw trajectory array."""

    arr = np.array(trajectory, dtype="<f8", copy=True)
    return hashlib.sha256(arr.tobytes()).digest()


# ---------------------------------------------------------------------------
# controller configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ControllerConfig:
    """All tunables of the controller (section 8 table plus fixed details)."""

    # timing and model
    dt: float = 0.1
    horizon: int = 30
    tau: float = 0.15
    # speed and actuator limits
    v_cruise: float = 2.0
    v_max: float = 3.0
    c_max: float = 3.0
    nu_max: float = 3.0
    a_max: float = 4.0
    r_max: float = 4.0
    a_s_max: float = 3.0
    a_lat: float = 2.0
    a_dec: float = 1.5
    # stage weights
    q_c: float = 10.0
    q_l: float = 4.0
    q_nu: float = 2.0
    q_t: float = 3.0
    q_a: float = 0.08
    q_u: float = 0.04
    q_s: float = 0.1
    # terminal weights
    q_f: float = 3.0
    q_g: float = 20.0
    q_gv: float = 8.0
    q_gc: float = 3.0
    q_gs: float = 4.0
    q_gnu: float = 4.0
    # hold / brake weights
    w_v: float = 8.0
    w_c: float = 2.0
    w_d: float = 0.04
    w_terminal_scale: float = 5.0
    w_hold_p: float = 4.0
    w_hold_c: float = 4.0
    # geometry and progress
    polygon_facets: int = 16
    progress_trust_region: float = 0.8
    progress_sync_window: float = 0.4
    curvature_window_m: float = 0.4
    terminal_window_m: float = 0.5
    corridor_margin_tol_m: float = 1e-3
    region_overlap_m: float = 0.02
    region_search_stations: int = 2
    # goal detection
    goal_slack_m: float = 0.15
    goal_position_tol_m: float = 0.15
    goal_speed_tol: float = 0.10
    goal_command_tol: float = 0.10
    goal_confirm_steps: int = 5
    # hover
    hover_gain: float = 1.0
    hover_speed: float = 0.5
    # altitude and yaw
    z_ref: Optional[float] = None
    k_z: float = 1.0
    v_z_max: float = 0.5
    k_psi: float = 1.5
    omega_max: float = 1.0
    yaw_lookahead_m: float = 1.5
    min_heading_speed: float = 0.1
    # projection
    project_ahead_m: float = 2.0
    project_back_m: float = 1.0
    initial_project_offset_m: float = 5.0
    projection_tie_m: float = 0.05
    projection_branch_gap_m: float = 0.5
    # solver
    solver_iter_max: int = 60
    solver_tol: float = 1e-6
    residual_tol: float = 1e-5
    budget_ms: float = 90.0
    brake_reserve_ms: float = 20.0
    warm_start: bool = True
    linearization_tolerance_m: float = 0.25
    brake_speed_profile_ds_m: float = 0.1
    max_tracking_solves: int = 2
    # switch recovery
    brake_decel: float = 2.0
    brake_margin_m: float = 0.5
    stop_speed_threshold: float = 0.10
    stop_confirm_cycles: int = 5

    def __post_init__(self) -> None:
        def positive(name: str) -> None:
            if not (isinstance(getattr(self, name), (int, float)) and getattr(self, name) > 0):
                raise ValueError(f"{name} must be positive")

        def non_negative(name: str) -> None:
            value = getattr(self, name)
            if not (isinstance(value, (int, float)) and value >= 0):
                raise ValueError(f"{name} must be non-negative")

        for name, value in vars(self).items():
            if value is not None and not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
        for name in ("horizon", "polygon_facets", "solver_iter_max", "goal_confirm_steps",
                     "region_search_stations", "max_tracking_solves"):
            if not isinstance(getattr(self, name), (int, np.integer)):
                raise ValueError(f"{name} must be an integer")
        positive("brake_decel")
        positive("stop_speed_threshold")
        non_negative("brake_margin_m")
        if not isinstance(self.stop_confirm_cycles, (int, np.integer)) or self.stop_confirm_cycles < 1:
            raise ValueError("stop_confirm_cycles must be an integer >= 1")
        positive("dt")
        positive("tau")
        positive("v_cruise")
        positive("v_max")
        positive("c_max")
        positive("nu_max")
        positive("a_max")
        positive("r_max")
        positive("a_s_max")
        positive("a_lat")
        positive("a_dec")
        positive("progress_trust_region")
        positive("progress_sync_window")
        positive("curvature_window_m")
        positive("terminal_window_m")
        positive("project_ahead_m")
        positive("budget_ms")
        positive("solver_tol")
        positive("residual_tol")
        positive("linearization_tolerance_m")
        positive("brake_speed_profile_ds_m")
        positive("hover_speed")
        positive("k_psi")
        positive("omega_max")
        positive("yaw_lookahead_m")
        positive("v_z_max")
        positive("k_z")
        positive("hover_gain")
        non_negative("region_overlap_m")
        non_negative("project_back_m")
        non_negative("initial_project_offset_m")
        non_negative("projection_tie_m")
        non_negative("projection_branch_gap_m")
        non_negative("corridor_margin_tol_m")
        non_negative("min_heading_speed")
        non_negative("brake_reserve_ms")
        if int(self.horizon) < 5:
            raise ValueError("horizon must be at least 5")
        if int(self.polygon_facets) < 8 or int(self.polygon_facets) % 2 != 0:
            raise ValueError("polygon_facets must be an even integer >= 8")
        if int(self.solver_iter_max) < 5:
            raise ValueError("solver_iter_max must be >= 5")
        if int(self.goal_confirm_steps) < 1:
            raise ValueError("goal_confirm_steps must be >= 1")
        if int(self.region_search_stations) < 0:
            raise ValueError("region_search_stations must be >= 0")
        if int(self.max_tracking_solves) < 1:
            raise ValueError("max_tracking_solves must be >= 1")
        if not 0.0 <= self.v_cruise <= self.v_max:
            raise ValueError("v_cruise must be within (0, v_max]")
        if self.brake_reserve_ms >= self.budget_ms:
            raise ValueError("brake_reserve_ms must be smaller than budget_ms")
        if self.z_ref is not None and not math.isfinite(float(self.z_ref)):
            raise ValueError("z_ref must be finite when given")
        if self.q_f <= 0 or self.w_terminal_scale <= 0:
            raise ValueError("terminal weights must be positive")
        for name in (
            "q_c",
            "q_l",
            "q_nu",
            "q_t",
            "q_a",
            "q_u",
            "q_s",
            "q_g",
            "q_gv",
            "q_gc",
            "q_gs",
            "q_gnu",
            "w_v",
            "w_c",
            "w_d",
            "w_hold_p",
            "w_hold_c",
            "goal_slack_m",
            "goal_position_tol_m",
            "goal_speed_tol",
            "goal_command_tol",
        ):
            non_negative(name)

    def replace(self, **changes: Any) -> "ControllerConfig":
        return replace(self, **changes)

    @property
    def alpha(self) -> float:
        return math.exp(-self.dt / self.tau)

    @property
    def b(self) -> float:
        return -math.expm1(-self.dt / self.tau)

    @property
    def d(self) -> float:
        return self.tau * self.b

    @property
    def e(self) -> float:
        return self.dt - self.d


# ---------------------------------------------------------------------------
# request / result
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ControllerState:
    """One measurement.  Altitude and yaw are optional."""

    position: np.ndarray
    velocity: np.ndarray
    yaw: Optional[float] = None
    z: Optional[float] = None
    z_rate: Optional[float] = None
    stamp: Optional[float] = None

    def validated(self) -> "ControllerState":
        position = as_float_array(self.position, (2,), "position")
        velocity = as_float_array(self.velocity, (2,), "velocity")
        yaw = self.yaw
        if yaw is not None:
            yaw = float(yaw)
            if not math.isfinite(yaw):
                raise ValueError("yaw must be finite")
        z = self.z
        if z is not None:
            z = float(z)
            if not math.isfinite(z):
                raise ValueError("z must be finite")
        z_rate = self.z_rate
        if z_rate is not None:
            z_rate = float(z_rate)
            if not math.isfinite(z_rate):
                raise ValueError("z_rate must be finite")
        return ControllerState(
            position=position,
            velocity=velocity,
            yaw=yaw,
            z=z,
            z_rate=z_rate,
            stamp=self.stamp,
        )


@dataclass(frozen=True)
class MPCCRequest:
    """One instruction for the controller."""

    command: Command = Command.CONTINUE
    trajectory: Optional[np.ndarray] = None
    corridor: Optional[Any] = None
    trajectory_id: Optional[int] = None
    config: Optional[ControllerConfig] = None

    def resolved_command(self) -> Command:
        if isinstance(self.command, Command):
            return self.command
        return Command[self.command.upper()] if isinstance(self.command, str) else Command(self.command)


@dataclass(frozen=True)
class ReplanRequest:
    """Event asking the upper layer for a new trajectory from rest (section 6)."""

    required: bool
    request_id: str
    rejected_trajectory_id: Optional[int]
    reason: str
    current_position: np.ndarray
    current_velocity: np.ndarray
    current_yaw: Optional[float] = None
    goal_position: Optional[np.ndarray] = None

    def as_dict(self) -> dict:
        return {
            "required": self.required,
            "request_id": self.request_id,
            "rejected_trajectory_id": self.rejected_trajectory_id,
            "reason": self.reason,
            "current_position": np.array(self.current_position, copy=True).tolist(),
            "current_velocity": np.array(self.current_velocity, copy=True).tolist(),
            "current_yaw": self.current_yaw,
            "goal_position": (None if self.goal_position is None
                              else np.array(self.goal_position, copy=True).tolist()),
        }


@dataclass(frozen=True)
class StepDebug:
    """Diagnostics of one controller cycle.  Missing values are ``None``."""

    detail: str = ""
    assumed_previous: bool = False
    mode: str = "TRACKING"
    hold_reason: Optional[str] = None
    stopping_for_update: bool = False
    pending_path_id: Optional[int] = None
    stopped_cycles: int = 0
    retried_from_stop: bool = False
    update_attempt_stage: str = ""
    direct_reject_reason: Optional[str] = None
    stopped_retry_reason: Optional[str] = None
    braking_start_speed: Optional[float] = None
    measured_speed: Optional[float] = None
    brake_acceleration_limit: Optional[float] = None
    estimated_stopping_distance: Optional[float] = None
    remaining_old_path_length: Optional[float] = None
    stop_confirm_count: int = 0
    replan_request_id: Optional[str] = None
    replan_request_reason: Optional[str] = None
    corridor_path_id: Optional[int] = None
    predicted_states: Optional[np.ndarray] = None
    reason: str = ""
    command: str = ""
    active_path_id: Optional[int] = None
    measured_progress: Optional[float] = None
    virtual_progress: Optional[float] = None
    nominal_progress: Optional[np.ndarray] = None
    predicted_positions: Optional[np.ndarray] = None
    predicted_velocities: Optional[np.ndarray] = None
    predicted_commands: Optional[np.ndarray] = None
    predicted_inputs: Optional[np.ndarray] = None
    corridor_regions: Optional[np.ndarray] = None
    interval_regions: Optional[np.ndarray] = None
    solver_status: Optional[int] = None
    solver_iterations: Optional[int] = None
    solve_ms: Optional[float] = None
    step_ms: Optional[float] = None
    max_dynamics_residual: Optional[float] = None
    max_hard_residual: Optional[float] = None
    min_corridor_margin: Optional[float] = None
    fallback: str = "none"
    geometry_verified: bool = False
    warm_start_enabled: bool = False
    finished: bool = False
    goal_confirm_count: int = 0

    def as_dict(self) -> dict:
        out = {}
        for key, value in self.__dict__.items():
            if isinstance(value, np.ndarray):
                out[key] = np.array(value, copy=True)
            else:
                out[key] = value
        return out


@dataclass(frozen=True)
class ControlResult:
    """Result of one controller cycle."""

    velocity: Optional[np.ndarray]
    yaw_rate: Optional[float]
    success: bool
    finished: bool
    remaining_distance: Optional[float]
    command_valid: bool
    reason: str
    debug: Optional[StepDebug] = None
    mode: str = "TRACKING"
    replan_request: Optional["ReplanRequest"] = None

    def as_dict(self) -> dict:
        return {
            "velocity": None if self.velocity is None else np.array(self.velocity, copy=True),
            "yaw_rate": self.yaw_rate,
            "success": self.success,
            "finished": self.finished,
            "remaining_distance": self.remaining_distance,
            "command_valid": self.command_valid,
            "reason": self.reason,
            "debug": None if self.debug is None else self.debug.as_dict(),
            "mode": self.mode,
            "replan_request": None if self.replan_request is None else self.replan_request.as_dict(),
        }


@dataclass(frozen=True)
class VehicleState:
    position: np.ndarray
    velocity: np.ndarray
    yaw: float

    def validated(self):
        p = as_float_array(self.position, (3,), "position")
        v = as_float_array(self.velocity, (3,), "velocity")
        return ControllerState(p[:2], v[:2], float(self.yaw), p[2], v[2]).validated()


ControlRequest = MPCCRequest
