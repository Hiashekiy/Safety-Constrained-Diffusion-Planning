"""Three command MPCC controller (``UPDATE`` / ``CONTINUE`` / ``HOVER``).

The controller owns one accepted path at a time.  Every accepted path is
normalised, planned against its corridor, tracked with a warm-started horizon
QP and verified before its command is published.  ``HOVER`` and every rejected
update fall back to the brake-only hold QP on the same state model.
"""

from __future__ import annotations

import math
import os
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .path import (
    InvalidPlan,
    NormalizedCorridor,
    Polyline,
    RegionPlan,
    normalise_corridor,
    plan_regions,
    speed_profile,
)
from .solver import (
    SolveOutcome,
    TrackingReference,
    prepare_backend,
    solve_hold,
    solve_tracking,
    warm_start_supported,
)
from .types import (
    Command,
    ControlResult,
    ControllerConfig,
    ControllerState,
    MPCCRequest,
    Reason,
    StepDebug,
    trajectory_digest,
    wrap_angle,
)


@dataclass(frozen=True)
class ActivePlan:
    """Accepted path with its normalised corridor and comfort profile."""

    path: Polyline
    corridor: NormalizedCorridor
    stations: np.ndarray
    speeds: np.ndarray
    goal_position: np.ndarray
    goal_progress: float
    fingerprint: str
    path_id: int


@dataclass(frozen=True)
class _TrackResult:
    """Result of one tracking attempt (success or rejection)."""

    ok: bool
    reason: str = Reason.OK
    detail: str = ""
    velocity: Optional[np.ndarray] = None
    command: Optional[np.ndarray] = None
    measured_s: Optional[float] = None
    nominal_s: Optional[np.ndarray] = None
    interval_regions: Tuple[int, ...] = ()
    region_plan: Optional[RegionPlan] = None
    outcome: Optional[SolveOutcome] = None
    solver_ms: float = 0.0
    geometry_verified: bool = False


class MPCCController:
    """Command driven MPCC controller.

    State survives between calls: the last published command, the active path,
    the warm start and the region selection of the last successful solve.  An
    accepted plan is never mutated in place.
    """

    def __init__(self, config: Optional[ControllerConfig] = None) -> None:
        self.config = config if config is not None else ControllerConfig()
        prepare_backend()
        self.state: Optional[ControllerState] = None
        self.last_command: Optional[np.ndarray] = None
        self.assumption = False
        self.plan: Optional[ActivePlan] = None
        self.progress: float = 0.0
        self.progress_valid = False
        self.warm8: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self.warm6: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self.last_solution: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self.hover = False
        self.hover_anchor: Optional[np.ndarray] = None
        self.settle = 0
        self.goal_count = 0
        self.finished = False
        self.tracking_active = False
        self.path_id = 0
        self.last_update_id: Optional[int] = None
        self.last_update_digest: Optional[str] = None
        self.rejected_updates: Dict[int, Tuple[str, str]] = {}
        self.last_debug: Optional[StepDebug] = None
        self._warm_ok = warm_start_supported()

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------

    def reset(self) -> None:
        """Drop every piece of state, keeping the configuration."""

        self.__init__(self.config)

    def sync(
        self,
        command: Command,
        state: ControllerState,
        request: Optional[MPCCRequest] = None,
    ) -> ControlResult:
        """Run one cycle; diagnostics are attached to the returned result.

        ``command`` is ``UPDATE``, ``CONTINUE`` or ``HOVER``; ``request`` carries
        the trajectory/corridor payload for ``UPDATE`` and the update id for the
        other two commands.  A request whose embedded command differs from
        ``command`` is rebuilt so the explicit command always wins.
        """

        started = time.perf_counter()
        try:
            name = command if isinstance(command, Command) else Command(str(command).strip().upper())
        except (TypeError, ValueError):
            return self._fail(Reason.INVALID_STATE, f"unknown command: {command!r}")
        if request is None:
            request = MPCCRequest(command=name)
        elif request.resolved_command() != name:
            request = MPCCRequest(
                command=name,
                trajectory=request.trajectory,
                corridor=request.corridor,
                trajectory_id=request.trajectory_id,
                config=request.config,
            )
        try:
            result = self._cycle(request, state, started)
        except Exception as exc:  # defensive guard, never publish garbage
            if os.environ.get("MPCC_TRACE"):
                import traceback

                traceback.print_exc()
            result = self._fail(Reason.QP_FAILED, f"controller exception: {exc}")
        return result

    # ------------------------------------------------------------------
    # cycle driver
    # ------------------------------------------------------------------

    def _cycle(self, request: MPCCRequest, state: ControllerState, started: float) -> ControlResult:
        try:
            command = request.resolved_command()
        except ValueError as exc:
            return self._fail(Reason.INVALID_STATE, f"unknown command: {exc}")
        try:
            measurement = state.validated()
        except ValueError as exc:
            return self._fail(Reason.INVALID_STATE, str(exc))

        self.state = measurement
        if self.last_command is None:
            z_rate = 0.0 if measurement.z_rate is None else float(measurement.z_rate)
            self.last_command = np.array(
                [measurement.velocity[0], measurement.velocity[1], z_rate], dtype=float
            )
            self.assumption = True
        if not self._command_valid(self.last_command):
            self.last_command = np.zeros(3)
            self.assumption = True

        if command == Command.UPDATE:
            return self._update(request, measurement, started)
        if command == Command.HOVER:
            return self._start_hover(measurement, started)
        return self._continue(request, measurement, started)

    # ------------------------------------------------------------------
    # CONTINUE
    # ------------------------------------------------------------------

    def _continue(self, request: MPCCRequest, measurement: ControllerState, started: float) -> ControlResult:
        stale = self._stale(request)
        if stale is not None:
            return stale
        if self.hover:
            return self._hold(
                measurement,
                Reason.HOLDING,
                fallback="hover",
                anchor=self.hover_anchor,
                box=None,
                started=started,
                command_name="CONTINUE",
            )
        if self.plan is None:
            return self._hold(
                measurement,
                Reason.NO_PATH,
                fallback="brake",
                anchor=None,
                box=self._brake_box(),
                started=started,
                command_name="CONTINUE",
            )
        if self.finished:
            return self._hold(
                measurement,
                Reason.FINISHED,
                fallback="goal",
                anchor=self.plan.goal_position,
                box=None,
                started=started,
                command_name="CONTINUE",
                goal_hold=True,
            )
        return self._track_once(measurement, started, init=not self.tracking_active, command_name="CONTINUE")

    def _stale(self, request: MPCCRequest) -> Optional[ControlResult]:
        update_id = request.trajectory_id
        if update_id is None or self.last_update_id is None:
            return None
        if update_id >= self.last_update_id:
            return None
        return self._stale_result(update_id)

    # ------------------------------------------------------------------
    # UPDATE
    # ------------------------------------------------------------------

    def _update(self, request: MPCCRequest, measurement: ControllerState, started: float) -> ControlResult:
        if request.trajectory is None or request.corridor is None:
            return self._fail(Reason.INVALID_PLAN, "UPDATE without trajectory or corridor")
        update_id = request.trajectory_id
        digest = self._digest(request.trajectory)
        if update_id is not None:
            if self.last_update_id is not None and update_id < self.last_update_id:
                return self._stale_result(update_id)
            if (
                self.last_update_id is not None
                and update_id == self.last_update_id
                and digest
                and digest == self.last_update_digest
            ):
                # Repeated identical update: execute the current behaviour once.
                return self._continue(request, measurement, started)
            memo = self.rejected_updates.get(update_id)
            if memo is not None and memo[0] == digest:
                return self._fail(memo[1], f"update {update_id} rejected earlier")

        candidate = self._build_plan(request, digest)
        if isinstance(candidate, ControlResult):
            if update_id is not None:
                self.rejected_updates[update_id] = (digest, candidate.reason)
                self.last_update_id = update_id
                self.last_update_digest = digest
            return candidate

        result = self._track_plan(candidate, measurement, started, init=True)
        if result.ok and result.velocity is not None:
            self._commit(candidate, result)
            if update_id is not None:
                self.rejected_updates.pop(update_id, None)
                self.last_update_id = update_id
                self.last_update_digest = digest
            self.assumption = False
            return self._publish(result, Reason.OK, finished=False, command_name="UPDATE", step_ms=self._elapsed(started))
        if update_id is not None:
            self.rejected_updates[update_id] = (digest, result.reason)
            self.last_update_id = update_id
            self.last_update_digest = digest
        settled = self._fallback_hold(measurement, result, started, command_name="UPDATE")
        if settled is not None:
            return settled
        return self._fail(result.reason, result.detail or "update rejected")

    def _build_plan(self, request: MPCCRequest, digest: str) -> Any:
        cfg = self.config
        try:
            path = Polyline(request.trajectory)
        except (TypeError, ValueError, np.linalg.LinAlgError) as exc:
            return self._fail(Reason.INVALID_PLAN, f"trajectory: {exc}")
        if path.length < 1e-6:
            return self._fail(Reason.INVALID_PLAN, "trajectory is degenerate")
        margin = _corridor_margin(request.corridor)
        try:
            corridor = normalise_corridor(
                request.corridor,
                path.length,
                cfg.corridor_margin_tol_m,
                margin,
            )
        except InvalidPlan as exc:
            return self._fail(exc.reason, exc.detail)
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            return self._fail(Reason.INVALID_PLAN, f"corridor: {exc}")
        stations, speeds = speed_profile(path, cfg)
        goal, _, _ = path.pose(path.length)
        corridor_goal = getattr(request.corridor, "goal_position", None)
        if corridor_goal is None and isinstance(request.corridor, Mapping):
            corridor_goal = request.corridor.get("goal_position")
        if corridor_goal is not None:
            goal = np.asarray(corridor_goal, dtype=float).reshape(2)
        fingerprint = digest + "|" + str(getattr(corridor, "digest", ""))
        self.path_id += 1
        return ActivePlan(
            path=path,
            corridor=corridor,
            stations=stations,
            speeds=speeds,
            goal_position=np.asarray(goal, dtype=float),
            goal_progress=float(path.length),
            fingerprint=fingerprint,
            path_id=self.path_id,
        )

    def _commit(self, plan: ActivePlan, result: _TrackResult) -> None:
        self.plan = plan
        self.progress = float(result.measured_s if result.measured_s is not None else 0.0)
        self.progress_valid = True
        self.tracking_active = True
        self.finished = False
        self.goal_count = 0
        self.hover = False
        self.hover_anchor = None
        self.settle = 0

    # ------------------------------------------------------------------
    # HOVER
    # ------------------------------------------------------------------

    def _start_hover(self, measurement: ControllerState, started: float) -> ControlResult:
        self.hover = True
        self.hover_anchor = np.array(measurement.position, dtype=float)
        self.tracking_active = False
        self.settle = 0
        return self._hold(
            measurement,
            Reason.HOLDING,
            fallback="hover",
            anchor=self.hover_anchor,
            box=None,
            started=started,
            command_name="HOVER",
        )

    # ------------------------------------------------------------------
    # tracking
    # ------------------------------------------------------------------

    def _track_once(
        self,
        measurement: ControllerState,
        started: float,
        init: bool,
        command_name: str,
    ) -> ControlResult:
        assert self.plan is not None
        result = self._track_plan(self.plan, measurement, started, init=init)
        if result.ok and result.velocity is not None:
            self.tracking_active = True
            return self._publish(result, Reason.OK, finished=False, command_name=command_name, step_ms=self._elapsed(started))
        self.tracking_active = False
        settled = self._fallback_hold(measurement, result, started, command_name=command_name)
        if settled is not None:
            return settled
        return self._fail(result.reason, result.detail or "tracking rejected")

    def _track_plan(
        self,
        plan: ActivePlan,
        measurement: ControllerState,
        started: float,
        init: bool,
    ) -> _TrackResult:
        cfg = self.config
        N = int(cfg.horizon)
        dt = float(cfg.dt)
        command = self.last_command
        if command is None:
            return _TrackResult(ok=False, reason=Reason.INVALID_STATE, detail="no last command")
        budget_ms = float(cfg.budget_ms) - float(cfg.brake_reserve_ms)
        window_ms = self._window(started, budget_ms)
        if window_ms <= 2.0:
            return _TrackResult(ok=False, reason=Reason.TIMEOUT, detail="budget exhausted before tracking")

        if init:
            # The start of a new path may sit anywhere along it, so the global
            # nearest projection is used once; later cycles stay in the window.
            measured_s, _ = plan.path.nearest_global(measurement.position)
        else:
            hint = self.progress if self.progress_valid else 0.0
            projection = plan.path.project(
                measurement.position,
                hint=hint,
                ahead=cfg.project_ahead_m,
                back=cfg.project_back_m,
                travel_dir=measurement.velocity,
                tie_m=cfg.projection_tie_m,
                branch_gap_m=cfg.projection_branch_gap_m,
            )
            measured_s = float(projection.s)
        if init:
            s0_bounds = (measured_s, min(plan.path.length, measured_s + cfg.progress_sync_window))
        else:
            advance = max(0.0, float(self._profile_speed(plan, self.progress))) * dt
            lo = measured_s - cfg.progress_sync_window
            hi = measured_s + advance + cfg.progress_sync_window
            s0_bounds = (max(0.0, lo), min(plan.path.length, hi))
        if s0_bounds[1] - s0_bounds[0] < 1e-6:
            s0_bounds = (s0_bounds[0], min(plan.path.length, s0_bounds[0] + 1e-3))

        nominal = self._nominal(plan, measured_s, measurement.velocity)
        reference = TrackingReference.build(plan.path, nominal, plan.stations, plan.speeds)
        nominal_p = np.stack(
            [np.asarray(plan.path.pose(float(s))[0], dtype=float) for s in reference.s]
        )
        region_plan = plan_regions(
            plan.corridor,
            measurement.position,
            nominal_p,
            np.asarray(reference.s, dtype=float),
            cfg,
            is_new_path=init,
        )
        if not region_plan.ok:
            return _TrackResult(
                ok=False,
                reason=region_plan.reason,
                detail=region_plan.detail,
                measured_s=measured_s,
                nominal_s=np.asarray(reference.s, dtype=float),
            )

        x_init = self._initial_state(measurement, measured_s, command, init)
        nu0_bounds = self._nu0_bounds(plan, measured_s, x_init, cfg)
        box = self._track_box(command)

        attempts: List[Optional[Tuple[np.ndarray, np.ndarray]]] = [None]
        if self._warm_ok and cfg.warm_start and self.warm8 is not None and not init:
            attempts = [self.warm8, None]

        last: Optional[_TrackResult] = None
        for warm in attempts:
            if self._window(started, budget_ms) <= 2.0:
                last = _TrackResult(
                    ok=False,
                    reason=Reason.TIMEOUT,
                    detail="budget exhausted during tracking",
                    measured_s=measured_s,
                    nominal_s=np.asarray(reference.s, dtype=float),
                )
                break
            remaining = max(0.0, self._window(started, budget_ms))
            outcome = solve_tracking(
                x_init,
                reference,
                region_plan,
                plan.corridor,
                plan.path,
                plan.goal_position,
                plan.goal_progress,
                s0_bounds,
                nu0_bounds,
                warm[0] if warm is not None else None,
                warm[1] if warm is not None else None,
                cfg,
                remaining,
            )
            last = self._evaluate(outcome, reference, measured_s, region_plan, measurement)
            if last.ok:
                self.warm8 = (outcome.states.copy(), outcome.inputs.copy())
                self.last_solution = (outcome.states.copy(), outcome.inputs.copy())
                self.progress = measured_s
                self.progress_valid = True
                return last
            if last.reason == Reason.TIMEOUT:
                break
        if last is None:
            return _TrackResult(ok=False, reason=Reason.NO_VALID_COMMAND, detail="no tracking attempt")
        return last

    def _evaluate(
        self,
        outcome: SolveOutcome,
        reference: TrackingReference,
        measured_s: float,
        region_plan: RegionPlan,
        measurement: Optional[ControllerState] = None,
    ) -> _TrackResult:
        nominal = np.asarray(reference.s, dtype=float)
        if not outcome.ok or outcome.states is None or outcome.inputs is None:
            if os.environ.get("MPCC_TRACE"):
                print("track-fail", outcome.reason, "|", outcome.detail, "| status", outcome.status,
                      "| iter", outcome.iterations)
            return _TrackResult(
                ok=False,
                reason=outcome.reason,
                detail=outcome.detail,
                measured_s=measured_s,
                nominal_s=nominal,
                interval_regions=tuple(int(x) for x in region_plan.interval_regions),
                region_plan=region_plan,
                outcome=outcome,
            )
        c1 = np.asarray(outcome.states[4:6, 1], dtype=float)
        yaw_rate = self._yaw_rate(measurement, c1)
        velocity = np.array([float(c1[0]), float(c1[1]), yaw_rate], dtype=float)
        return _TrackResult(
            ok=True,
            reason=Reason.OK,
            velocity=velocity,
            command=velocity.copy(),
            measured_s=measured_s,
            nominal_s=nominal,
            interval_regions=tuple(int(x) for x in region_plan.interval_regions),
            region_plan=region_plan,
            outcome=outcome,
            solver_ms=float(outcome.elapsed_ms or 0.0),
            geometry_verified=True,
        )

    def _nominal(self, plan: ActivePlan, measured_s: float, velocity: np.ndarray) -> np.ndarray:
        cfg = self.config
        N = int(cfg.horizon)
        dt = float(cfg.dt)
        count = N + 1
        s0 = max(0.0, float(measured_s))
        speed = min(float(cfg.v_max), max(0.0, float(np.linalg.norm(velocity))))
        if self.last_command is not None:
            command_speed = float(np.linalg.norm(self.last_command))
        else:
            command_speed = speed
        # The schedule must stay reachable: a reference that already cruises
        # while the vehicle stands still would force unreachable corridor
        # regions.  The ramp follows the model used by the QP (first order lag
        # on the velocity command), not a plain constant acceleration.
        alpha = math.exp(-dt / float(cfg.tau))
        b = 1.0 - alpha
        d = float(cfg.tau) * (1.0 - alpha)
        e = dt - d
        facets = float(max(3, int(getattr(cfg, "polygon_facets", 16))))
        accel_cap = float(cfg.tau) * float(cfg.a_max) * math.cos(math.pi / facets)
        rate_cap = float(cfg.dt) * float(cfg.r_max)
        out = np.empty(count, dtype=float)
        out[0] = s0
        for idx in range(1, count):
            profile = self._profile_speed(plan, out[idx - 1])
            next_command = min(
                command_speed + rate_cap,
                speed + accel_cap,
                float(cfg.c_max),
                float(cfg.v_cruise),
                max(0.0, profile),
            )
            advance = e * next_command + d * speed
            out[idx] = min(plan.path.length, out[idx - 1] + max(0.0, advance))
            speed = alpha * speed + b * next_command
            command_speed = next_command
            if out[idx] >= plan.path.length:
                out[idx:] = plan.path.length
                break
        out[0] = s0
        out = np.minimum(out, plan.path.length)
        return out

    def _profile_speed(self, plan: ActivePlan, s: float) -> float:
        if plan.stations.size == 0:
            return 0.0
        return float(np.interp(float(s), plan.stations, plan.speeds))

    def _initial_state(
        self,
        measurement: ControllerState,
        measured_s: float,
        command: np.ndarray,
        init: bool,
    ) -> np.ndarray:
        cfg = self.config
        N = int(cfg.horizon)
        out = np.zeros((8, N + 1))
        if not init and self.last_solution is not None:
            states = self.last_solution[0]
            if states.shape[1] >= 2:
                out[:, 0] = states[:, 1]
        out[0:2, 0] = measurement.position
        out[2:4, 0] = measurement.velocity
        out[4:6, 0] = np.asarray(command, dtype=float).reshape(-1)[0:2]
        out[6, 0] = measured_s
        if init:
            out[7, 0] = min(float(cfg.nu_max), float(np.linalg.norm(measurement.velocity)))
        return out[:, 0].copy()

    def _nu0_bounds(self, plan: ActivePlan, measured_s: float, x_init: np.ndarray, cfg: ControllerConfig) -> Tuple[float, float]:
        profile = self._profile_speed(plan, measured_s)
        speed = float(np.linalg.norm(x_init[2:4]))
        lo = max(0.0, min(speed, profile) - cfg.progress_sync_window / max(cfg.dt, 1e-6))
        hi = min(float(cfg.nu_max), max(speed, profile) + cfg.progress_sync_window / max(cfg.dt, 1e-6))
        if hi <= lo:
            hi = min(float(cfg.nu_max), lo + 1e-3)
        return (lo, hi)

    def _track_box(self, command: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        cfg = self.config
        step = float(cfg.dt) * float(cfg.r_max)
        lo = np.array([command[0] - step, command[1] - step, command[2] - float(cfg.dt) * float(cfg.omega_max)])
        hi = np.array([command[0] + step, command[1] + step, command[2] + float(cfg.dt) * float(cfg.omega_max)])
        return lo, hi

    # ------------------------------------------------------------------
    # hold / fallback
    # ------------------------------------------------------------------

    def _fallback_hold(
        self,
        measurement: ControllerState,
        result: _TrackResult,
        started: float,
        command_name: str,
    ) -> Optional[ControlResult]:
        return self._hold(
            measurement,
            result.reason,
            fallback="brake",
            anchor=None,
            box=self._brake_box(),
            started=started,
            command_name=command_name,
            cause=result.detail,
        )

    def _brake_box(self) -> Tuple[np.ndarray, np.ndarray]:
        cfg = self.config
        step = float(cfg.dt) * float(cfg.r_max)
        command = self.last_command if self.last_command is not None else np.zeros(3)
        speed = float(np.linalg.norm(command[0:2]))
        scale = 0.0
        if speed > 1e-9:
            scale = max(0.0, (speed - float(cfg.a_dec) * float(cfg.dt)) / speed)
        brake = command * scale
        lo = brake - np.array([step, step, float(cfg.dt) * float(cfg.omega_max)])
        hi = brake + np.array([step, step, float(cfg.dt) * float(cfg.omega_max)])
        return lo, hi

    def _hold(
        self,
        measurement: ControllerState,
        reason: str,
        fallback: str,
        anchor: Optional[np.ndarray],
        box: Optional[Tuple[np.ndarray, np.ndarray]],
        started: float,
        command_name: str,
        cause: str = "",
        goal_hold: bool = False,
    ) -> ControlResult:
        cfg = self.config
        budget_ms = float(cfg.budget_ms)
        command = self.last_command if self.last_command is not None else np.zeros(3)
        x_init = np.zeros(6)
        x_init[0:2] = measurement.position
        x_init[2:4] = measurement.velocity
        command2 = np.asarray(command, dtype=float).reshape(-1)[0:2]
        x_init[4:6] = command2
        target = anchor if anchor is not None else np.array(measurement.position, dtype=float)
        if box is None:
            box = self._hover_box(target, measurement.position)
        box2 = (
            np.asarray(box[0], dtype=float).reshape(-1)[0:2],
            np.asarray(box[1], dtype=float).reshape(-1)[0:2],
        )
        warm: Optional[Tuple[np.ndarray, np.ndarray]] = None
        if self._warm_ok and cfg.warm_start and self.warm6 is not None:
            warm = self.warm6
        remaining = max(0.0, self._window(started, budget_ms))
        outcome = solve_hold(
            x_init,
            None,
            None,
            warm[0] if warm is not None else None,
            warm[1] if warm is not None else None,
            np.asarray(target, dtype=float),
            command2,
            box2,
            cfg,
            remaining,
            False,
        )
        if outcome.ok and outcome.states is not None and outcome.inputs is not None:
            self.warm6 = (outcome.states.copy(), outcome.inputs.copy())
            c1 = np.asarray(outcome.states[4:6, 1], dtype=float)
            velocity = np.array([float(c1[0]), float(c1[1]), 0.0], dtype=float)
            self.last_command = np.array(velocity, copy=True)
            self.assumption = False
            self._check_goal(measurement)
            if fallback == "hover" and not goal_hold:
                self._update_hover(measurement, velocity)
            debug = self._make_debug(
                reason=reason,
                command_name=command_name,
                step_ms=self._elapsed(started),
                solve_ms=float(outcome.elapsed_ms or 0.0),
                status=outcome.status,
                iterations=outcome.iterations,
                dynamics=outcome.max_dynamics_residual,
                hard=outcome.max_hard_residual,
                margin=outcome.min_corridor_margin,
                fallback=fallback,
            )
            return self._result(
                velocity,
                success=True,
                reason=reason,
                debug=debug,
                command_valid=self._command_valid(velocity),
            )

        debug = self._make_debug(
            reason=outcome.reason or Reason.NO_VALID_COMMAND,
            command_name=command_name,
            step_ms=self._elapsed(started),
            solve_ms=float(outcome.elapsed_ms or 0.0),
            status=outcome.status,
            iterations=outcome.iterations,
            dynamics=outcome.max_dynamics_residual,
            hard=outcome.max_hard_residual,
            margin=outcome.min_corridor_margin,
            fallback="zero_command",
        )
        self.last_command = np.zeros(3)
        return self._result(
            np.zeros(3),
            success=False,
            reason=outcome.reason or Reason.NO_VALID_COMMAND,
            debug=debug,
            command_valid=False,
        )

    def _update_hover(self, measurement: ControllerState, velocity: np.ndarray) -> None:
        cfg = self.config
        speed = float(np.linalg.norm(measurement.velocity))
        command = float(np.linalg.norm(velocity[0:2]))
        if speed <= float(cfg.hover_speed) and command <= float(cfg.goal_command_tol):
            self.settle += 1
            if self.settle >= int(cfg.goal_confirm_steps):
                self.hover = False
                self.settle = 0
        else:
            self.settle = 0

    def _hover_box(
        self,
        anchor: np.ndarray,
        position: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        cfg = self.config
        gain = float(cfg.hover_gain)
        target = np.zeros(3)
        delta = np.asarray(position, dtype=float) - np.asarray(anchor, dtype=float)
        target[0:2] = -gain * delta
        limit = float(cfg.hover_speed)
        target[0:2] = np.clip(target[0:2], -limit, limit)
        target[2] = 0.0
        step = float(cfg.dt) * float(cfg.r_max)
        lo = target - np.array([step, step, float(cfg.dt) * float(cfg.omega_max)])
        hi = target + np.array([step, step, float(cfg.dt) * float(cfg.omega_max)])
        return lo, hi

    # ------------------------------------------------------------------
    # goal handling
    # ------------------------------------------------------------------

    def _check_goal(self, measurement: ControllerState) -> None:
        cfg = self.config
        if self.plan is None or self.last_command is None:
            return
        distance = float(np.linalg.norm(measurement.position - self.plan.goal_position))
        speed = float(np.linalg.norm(measurement.velocity))
        command = float(np.linalg.norm(self.last_command[0:2]))
        remaining = max(0.0, float(self.plan.goal_progress - self.progress))
        near = (
            distance <= float(cfg.goal_position_tol_m)
            and speed <= float(cfg.goal_speed_tol)
            and command <= float(cfg.goal_command_tol)
            and remaining <= max(float(cfg.goal_slack_m), float(cfg.goal_position_tol_m))
        )
        if near:
            self.goal_count += 1
            if self.goal_count >= int(cfg.goal_confirm_steps):
                self.finished = True
        else:
            self.goal_count = 0
            self.finished = False

    def goal_point(self) -> np.ndarray:
        if self.plan is not None:
            return self.plan.goal_position
        if self.state is not None:
            return np.asarray(self.state.position, dtype=float)
        return np.zeros(2)

    # ------------------------------------------------------------------
    # publishing helpers
    # ------------------------------------------------------------------

    def _publish(
        self,
        result: _TrackResult,
        reason: str,
        finished: bool,
        command_name: str,
        step_ms: Optional[float] = None,
    ) -> ControlResult:
        cfg = self.config
        velocity = result.velocity if result.velocity is not None else np.zeros(3)
        self.last_command = np.array(velocity, copy=True)
        self._check_goal(self.state) if self.state is not None else None
        debug = self._make_debug(
            reason=reason,
            command_name=command_name,
            step_ms=step_ms,
            measured=self.progress if self.progress_valid else None,
            nominal=result.nominal_s,
            regions=result.interval_regions,
            solve_ms=result.solver_ms,
            status=result.outcome.status if result.outcome is not None else None,
            iterations=result.outcome.iterations if result.outcome is not None else None,
            dynamics=result.outcome.max_dynamics_residual if result.outcome is not None else None,
            hard=result.outcome.max_hard_residual if result.outcome is not None else None,
            margin=result.outcome.min_corridor_margin if result.outcome is not None else None,
            predicted=result.outcome.states if result.outcome is not None else None,
            geometry=result.geometry_verified,
            warm_started=bool(cfg.warm_start and self._warm_ok and self.warm8 is not None),
        )
        return self._result(
            velocity,
            success=True,
            reason=reason,
            debug=debug,
            command_valid=self._command_valid(velocity),
        )

    def _result(
        self,
        velocity: np.ndarray,
        success: bool,
        reason: str,
        debug: Optional[StepDebug],
        command_valid: bool,
    ) -> ControlResult:
        self.last_debug = debug
        command = np.asarray(velocity, dtype=float).reshape(-1)
        if command.size >= 3:
            yaw_rate = float(command[2])
            command = command[0:2]
        else:
            yaw_rate = 0.0
        return ControlResult(
            velocity=np.array(command, dtype=float),
            yaw_rate=float(yaw_rate),
            success=bool(success),
            finished=self.finished,
            remaining_distance=self._remaining(),
            command_valid=bool(command_valid),
            reason=reason,
            debug=debug,
        )

    def _stale_result(self, update_id: Optional[int]) -> ControlResult:
        debug = self._make_debug(
            reason=Reason.STALE_UPDATE,
            command_name="CONTINUE",
            fallback="none",
        )
        return self._result(
            np.zeros(3),
            success=False,
            reason=Reason.STALE_UPDATE,
            debug=debug,
            command_valid=False,
        )

    def _fail(self, reason: str, detail: str = "") -> ControlResult:
        debug = self._make_debug(reason=reason, command_name="", fallback="zero_command", cause=detail)
        return self._result(np.zeros(3), success=False, reason=reason, debug=debug, command_valid=False)

    def _make_debug(
        self,
        reason: str,
        command_name: str,
        step_ms: Optional[float] = None,
        measured: Optional[float] = None,
        nominal: Optional[np.ndarray] = None,
        regions: Tuple[int, ...] = (),
        solve_ms: Optional[float] = None,
        status: Optional[int] = None,
        iterations: Optional[int] = None,
        dynamics: Optional[float] = None,
        hard: Optional[float] = None,
        margin: Optional[float] = None,
        predicted: Optional[np.ndarray] = None,
        fallback: str = "none",
        cause: str = "",
        geometry: bool = False,
        warm_started: bool = False,
    ) -> StepDebug:
        return StepDebug(
            reason=reason,
            command=command_name,
            active_path_id=self.plan.path_id if self.plan is not None else None,
            measured_progress=measured if measured is not None else (self.progress if self.progress_valid else None),
            nominal_progress=None if nominal is None else np.asarray(nominal, dtype=float),
            predicted_positions=None if predicted is None else np.asarray(predicted[0:2, :], dtype=float),
            predicted_velocities=None if predicted is None else np.asarray(predicted[2:4, :], dtype=float),
            predicted_commands=None if predicted is None else np.asarray(predicted[4:6, :], dtype=float),
            corridor_regions=len(regions),
            interval_regions=np.asarray(regions, dtype=int) if regions else None,
            solver_status=status,
            solver_iterations=iterations,
            solve_ms=solve_ms,
            step_ms=step_ms,
            max_dynamics_residual=dynamics,
            max_hard_residual=hard,
            min_corridor_margin=margin,
            fallback=fallback,
            geometry_verified=bool(geometry),
            warm_start_enabled=bool(warm_started),
            finished=self.finished,
            goal_confirm_count=self.goal_count,
        )

    # ------------------------------------------------------------------
    # small helpers
    # ------------------------------------------------------------------

    def _remaining(self) -> Optional[float]:
        if self.plan is None:
            return None
        return max(0.0, float(self.plan.goal_progress - self.progress))

    def _command_valid(self, command: Optional[np.ndarray]) -> bool:
        if command is None:
            return False
        command = np.asarray(command, dtype=float).reshape(-1)
        if command.size < 2 or not np.all(np.isfinite(command)):
            return False
        cfg = self.config
        return float(np.linalg.norm(command[0:2])) <= float(cfg.c_max) + 1e-9

    def _yaw_rate(self, measurement: Optional[ControllerState], command: np.ndarray) -> float:
        """Heading rate that turns the current heading towards the command."""

        cfg = self.config
        command = np.asarray(command, dtype=float).reshape(-1)
        if command.size < 2:
            return 0.0
        if float(np.linalg.norm(command[0:2])) < 1e-6:
            return 0.0
        target = math.atan2(float(command[1]), float(command[0]))
        current = target
        if measurement is not None:
            if measurement.yaw is not None:
                current = float(measurement.yaw)
            else:
                velocity = np.asarray(measurement.velocity, dtype=float)
                if float(np.linalg.norm(velocity)) > 1e-6:
                    current = math.atan2(float(velocity[1]), float(velocity[0]))
        delta = float(wrap_angle(target - current))
        limit = float(cfg.omega_max)
        return float(np.clip(delta / max(float(cfg.dt), 1e-6), -limit, limit))

    @staticmethod
    def _digest(trajectory: Any) -> str:
        try:
            value = trajectory_digest(trajectory)
            return value if isinstance(value, str) else bytes(value).hex()
        except Exception:
            try:
                points = np.asarray(trajectory, dtype=float).reshape(-1, 2)
                return f"{points.shape}:{float(np.sum(points)):.9f}"
            except Exception:
                return ""

    @staticmethod
    def _elapsed(started: float) -> float:
        return 1000.0 * (time.perf_counter() - started)

    @staticmethod
    def _window(started: float, budget_ms: float) -> float:
        return float(budget_ms) - 1000.0 * (time.perf_counter() - started)


def _corridor_margin(corridor: Any) -> float:
    """Hard margin carried by the corridor payload or object."""

    if corridor is None:
        return 0.0
    if isinstance(corridor, Mapping):
        value = corridor.get("margin_m", 0.0)
    else:
        value = getattr(corridor, "margin_m", 0.0)
    try:
        margin = float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0
    return margin if np.isfinite(margin) and margin > 0.0 else 0.0
