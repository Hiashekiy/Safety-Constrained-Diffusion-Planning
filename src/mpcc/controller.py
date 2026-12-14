"""One synchronous control cycle with transactional path adoption.

A new trajectory is only committed after a full attach check.  When the current
state cannot take it over, the controller keeps the committed trajectory, brakes
along it, stops, retries from rest and finally asks the upper layer for a new
trajectory instead of hovering forever.
"""
from copy import deepcopy
from dataclasses import dataclass
import math
from time import perf_counter

import numpy as np

from .path import (InvalidPlan, NormalizedCorridor, Polyline, normalise_corridor,
                   plan_regions, speed_profile)
from .solver import (SolveOutcome, TrackingReference, _model, _model6, _verify_hold,
                     solve_hold, solve_tracking, warm_start_supported)
from .types import (Command, ControllerConfig, ControlResult, Corridor, HoldReason, Mode,
                    Reason, ReplanRequest, StepDebug, as_float_array, trajectory_digest,
                    wrap_angle)

# Failures that say "not from this state", never "this trajectory is wrong".
RECOVERABLE = (Reason.OUTSIDE_NEW_CORRIDOR, Reason.NO_CORRIDOR_CHAIN,
               Reason.AMBIGUOUS_PROJECTION, Reason.QP_FAILED, Reason.HARD_VIOLATION,
               Reason.TIMEOUT)


@dataclass
class _Plan:
    path: Polyline
    tube: NormalizedCorridor
    profile: tuple
    identifier: int
    digest: bytes
    observed: float = 0.0


def _roll(x, inputs, model):
    A, B = model
    states = np.empty((len(x), inputs.shape[1] + 1))
    states[:, 0] = x
    for k, u in enumerate(inputs.T):
        states[:, k + 1] = A @ states[:, k] + B @ u
    return states


class MPCCController:
    """TRACKING / BRAKING / HOVERING / REPLANNING around one MPC core."""

    def __init__(self, config=None, c_prev=None):
        self.cfg = config or ControllerConfig()
        self._cache = {}
        # _plan is the committed trajectory.  _pending waits for a later attempt.
        self._plan = self._pending = None
        self._mode = Mode.TRACKING
        self._hold_reason = None
        self._pending_reason = None
        self._stage = ""
        self._brake_speed = 0.
        self._retry_used = self._accepted = False
        self._stop_distance = self._remaining = self._measured = None
        self._stop_count = 0
        self._replan = self._replan_event = None
        self._replan_seq = 0
        self._warm = self._anchor = self._debug = None
        self._last_id = None
        self._yaw = None
        self._z = self.cfg.z_ref
        self._finished = self._holding = False
        self._goal_count = self._settled = 0
        self._prev = None
        if c_prev is not None:
            self.sync_command(c_prev)
        warm_start_supported()

    def set_cruise_speed(self, speed):
        """Retain the active path and command when the cruise setting changes."""
        cfg = self.cfg.replace(v_cruise=float(speed))
        if self._plan:
            self._plan.profile = speed_profile(self._plan.path, cfg)
        if self._pending:
            self._pending.profile = speed_profile(self._pending.path, cfg)
        self.cfg = cfg
        self._warm = None
        self._cache.clear()

    def sync_command(self, c_prev):
        self._prev = as_float_array(c_prev, (2,), "c_prev")
        self._stop_count = 0
        self._warm = None

    @property
    def last_debug(self):
        return deepcopy(self._debug)

    @property
    def mode(self):
        return self._mode

    def _elapsed(self):
        return (perf_counter() - self._start) * 1000

    def _solve(self, fn, *args):
        start = perf_counter()
        try:
            out = fn(*args, cache=self._cache)
        except Exception as exc:
            out = SolveOutcome(False, Reason.QP_FAILED, str(exc))
        self._solve_ms += (perf_counter() - start) * 1000
        if out.ok and (out.status != 0 or out.states is None or out.inputs is None
                       or not np.isfinite(out.states).all()
                       or not np.isfinite(out.inputs).all()):
            return SolveOutcome(False, Reason.QP_FAILED, status=out.status)
        if out.ok and any(v is None or not np.isfinite(v) or v > self.cfg.residual_tol
                          for v in (out.max_dynamics_residual, out.max_hard_residual)):
            return SolveOutcome(False, Reason.HARD_VIOLATION)
        return out

    def _candidate(self, request):
        cfg = self.cfg
        i = request.trajectory_id
        if i is not None:
            if not isinstance(i, (int, np.integer)):
                raise InvalidPlan(Reason.INVALID_PLAN)
            if self._last_id is not None and i < self._last_id:
                return None, Reason.STALE_UPDATE
            if self._pending is not None and i == self._pending.identifier:
                digest = trajectory_digest(request.trajectory) + Corridor.from_payload(request.corridor).digest()
                return None, None if digest == self._pending.digest else Reason.ID_CONFLICT
        tube = Corridor.from_payload(request.corridor)
        path = Polyline(request.trajectory)
        digest = trajectory_digest(request.trajectory) + tube.digest()
        if i is not None and i == self._last_id:
            if self._plan is None or self._plan.identifier != i:
                return None, Reason.STALE_UPDATE
            return None, None if digest == self._plan.digest else Reason.ID_CONFLICT
        tube = normalise_corridor(tube, path.length, cfg.corridor_margin_tol_m, tube.margin_m)
        if not any(tube.regions[j].clearance(path.points[-1]) >= 0
                   for j in tube.station_regions[-1]):
            raise InvalidPlan(Reason.GOAL_OUTSIDE_CORRIDOR)
        return _Plan(path, tube, speed_profile(path, cfg), i, digest), None

    def _brake_limit(self):
        cfg = self.cfg
        return min(cfg.r_max, cfg.a_max * cfg.d / cfg.dt) * math.cos(math.pi / cfg.polygon_facets)

    def _track(self, plan, m, new, brake=None):
        cfg, path = self.cfg, plan.path
        proj = path.project(m.position, plan.observed,
                            cfg.initial_project_offset_m if new else cfg.project_ahead_m,
                            cfg.project_back_m, m.velocity, cfg.projection_tie_m,
                            cfg.projection_branch_gap_m)
        if proj.ambiguous:
            return SolveOutcome(False, Reason.AMBIGUOUS_PROJECTION)
        s = plan.observed = proj.s
        left = path.length - s
        nu = np.clip(path.tangent(s) @ m.velocity, 0,
                     min(cfg.nu_max, math.sqrt(2 * cfg.a_s_max * left)))
        # With ZOH acceleration, the last fractional braking step takes a
        # whole cycle. Invert the piecewise linear discrete stopping distance.
        h, a = cfg.dt, cfg.a_s_max
        n = math.floor(math.sqrt(2 * left / a) / h)
        nu = min(nu, (left + .5 * a * h*h * n*(n+1)) / ((n+.5)*h))
        if brake is not None:
            return self._brake_along(plan, m, brake, s, left, nu)
        warm = None if new else self._warm
        if warm is not None and abs(warm.states[6, 1] - s) <= cfg.progress_sync_window:
            s, nu = warm.states[6:, 1]
        else:
            warm = None
        x = np.r_[m.position, m.velocity, self._prev, s, nu]
        X = U = None
        if warm is not None:
            U = np.zeros_like(warm.inputs)
            U[:, :-1] = warm.inputs[:, 1:]
            X = _roll(x, U, _model(cfg))
            nominal = X[6].clip(0, path.length)
        else:
            nominal = [s]
            for _ in range(cfg.horizon):
                target = np.interp(nominal[-1], *plan.profile)
                change = np.clip(target - nu, -cfg.dt * cfg.a_s_max, cfg.dt * cfg.a_s_max)
                nominal.append(min(path.length, nominal[-1] + cfg.dt * (nu + change / 2)))
                nu += change
            nominal = np.array(nominal)

        for attempt in range(min(2, cfg.max_tracking_solves)):
            ref = TrackingReference.build(path, nominal, *plan.profile)
            chain = plan_regions(plan.tube, m.position, ref.r, nominal, cfg, new)
            if not chain.ok:
                out = SolveOutcome(False, chain.reason, chain.detail)
                nominal = s + (nominal - s) * 0.5
                continue
            budget = cfg.budget_ms - cfg.brake_reserve_ms - self._elapsed()
            out = self._solve(solve_tracking, x, ref, chain, plan.tube, path,
                              path.points[-1], path.length, None, None, X, U, cfg, budget)
            if not out.ok:
                return out
            if not out.branch_jump and out.linearization_distortion <= cfg.linearization_tolerance_m:
                self._chain = chain
                return out
            nominal = out.states[6].clip(0, path.length)
            out = SolveOutcome(False, Reason.HARD_VIOLATION, "linearisation or branch")
        return out

    def _brake_along(self, plan, m, v0, s, left, nu):
        """Constrained braking: the reference speed ramps to zero along the old path."""
        cfg, path = self.cfg, plan.path
        a = min(cfg.brake_decel, self._brake_limit())
        # The reference is anchored on the measured speed, so every cycle asks
        # for one more cycle of deceleration instead of re-offering the entry
        # speed (which makes the QP settle on a non-zero crawl).
        v_meas = float(np.linalg.norm(m.velocity))
        v_entry = max(v0, v_meas)
        self._stop_distance = v_meas * v_meas / (2 * a) + cfg.brake_margin_m
        self._remaining = left
        if left + cfg.residual_tol < v_entry * v_entry / (2 * a) + cfg.brake_margin_m:
            return SolveOutcome(False, Reason.BRAKE_INFEASIBLE,
                                f"old path leaves {left:.2f} m, stopping needs {self._stop_distance:.2f} m")
        if v_meas > a * cfg.horizon * cfg.dt:
            return SolveOutcome(False, Reason.BRAKE_INFEASIBLE,
                                f"horizon {cfg.horizon * cfg.dt:.2f} s cannot stop from {v_meas:.2f} m/s")
        v_ref = np.maximum(0., v_meas - a * cfg.dt * np.arange(cfg.horizon + 1))
        stations = s + np.concatenate(([0.], np.cumsum(v_ref[:-1] * cfg.dt)))
        stations = np.minimum(stations, path.length)
        ref = TrackingReference.build(path, stations, stations, v_ref)
        chain = plan_regions(plan.tube, m.position, ref.r, stations, cfg, False)
        if not chain.ok:
            return SolveOutcome(False, chain.reason, chain.detail)
        x = np.r_[m.position, m.velocity, self._prev, s, nu]
        budget = cfg.budget_ms - cfg.brake_reserve_ms - self._elapsed()
        out = self._solve(solve_tracking, x, ref, chain, plan.tube, path, path.points[-1],
                          path.length, None, None, None, None, cfg, budget)
        if not out.ok:
            return out
        if out.branch_jump or out.linearization_distortion > cfg.linearization_tolerance_m:
            return SolveOutcome(False, Reason.HARD_VIOLATION, "linearisation or branch")
        self._chain = chain
        return out

    def _hold(self, m):
        cfg = self.cfg
        self._warm = None
        self._goal_count = 0
        self._holding = True
        if self._finished and self._plan is not None:
            self._anchor = self._plan.path.points[-1].copy()
        if self._anchor is None:
            self._settled = self._settled + 1 if self._slow(m) else 0
            if self._settled >= cfg.goal_confirm_steps:
                self._anchor = m.position.copy()
        target = None
        if self._anchor is not None:
            target = cfg.hover_gain * (self._anchor - m.position)
            target /= max(1, np.linalg.norm(target) / cfg.hover_speed)

        x = np.r_[m.position, m.velocity, self._prev]
        # Nominal braking rollout also provides an independently verifiable backup.
        rate = min(cfg.r_max, cfg.a_max * cfg.d / cfg.dt) * math.cos(math.pi / cfg.polygon_facets)
        speed = np.linalg.norm(self._prev)
        scale = np.maximum(0, 1 - np.arange(cfg.horizon + 1) * rate * cfg.dt / max(speed, 1e-12))
        U = self._prev[:, None] * np.diff(scale)
        A, B = _model6(cfg)
        X = _roll(x, U, (A, B))
        tube = self._chain = None
        if self._plan is not None:
            source, tube = self._plan, self._plan.tube
            s = source.path.project(m.position, source.observed, cfg.project_ahead_m,
                                    cfg.project_back_m, m.velocity).s
            stations = [s]
            for p in X[:2].T[1:]:
                s = source.path.project(p, s, cfg.project_ahead_m, cfg.project_back_m).s
                stations.append(s)
            self._chain = plan_regions(tube, m.position, X[:2].T, np.array(stations),
                                       cfg.replace(region_overlap_m=0), False)
            if not self._chain.ok:
                return SolveOutcome(False, self._chain.reason, self._chain.detail)
        out = self._solve(solve_hold, x, self._chain, tube, None, None, self._anchor,
                          target, None, cfg, cfg.budget_ms - self._elapsed(), tube is not None)
        if not out.ok and np.linalg.norm(X[2:6, -1]) <= min(cfg.goal_speed_tol, cfg.goal_command_tol):
            backup = _verify_hold(X, U, x, self._chain, tube, cfg, A, B, tube is not None)
            if backup.ok:
                self._fallback = "rollout"
                backup.status = out.status
                backup.detail = out.detail
                return backup
        return out

    def _slow(self, m):
        return (np.linalg.norm(m.velocity) <= self.cfg.goal_speed_tol
                and np.linalg.norm(self._prev) <= self.cfg.goal_command_tol)

    def _retry_due(self):
        """One stopped retry per candidate, only after the stop is confirmed (5.1)."""
        return (self._pending is not None and not self._retry_used
                and self._stop_count >= self.cfg.stop_confirm_cycles)

    def _stopped(self, m):
        """Measured speed only: the plant, not the command, decides (section 4.4)."""
        return float(np.linalg.norm(m.velocity)) <= self.cfg.stop_speed_threshold

    def _try_accept(self, plan, m):
        """Full attach check from the latest measurement (sections 3.2 and 5.1)."""
        plan.observed = 0.
        out = self._track(plan, m, True)
        if out.ok and self._elapsed() > self.cfg.budget_ms - self.cfg.brake_reserve_ms:
            out = SolveOutcome(False, Reason.TIMEOUT)
        return out

    def _commit(self, plan, out):
        self._plan = plan
        self._pending = None
        self._pending_reason = None
        self._replan = None
        self._mode = Mode.TRACKING
        self._hold_reason = None
        self._holding = False
        self._finished = False
        self._goal_count = 0
        self._settled = 0
        self._stop_count = 0
        self._anchor = None
        self._warm = out
        self._accepted = True
        if plan.identifier is not None and (self._last_id is None or plan.identifier > self._last_id):
            self._last_id = plan.identifier

    def _enter_hover(self, m, reason):
        if self._mode is not Mode.HOVERING:
            self._settled = 0
            if reason is not HoldReason.SWITCH_STOPPED:
                self._anchor = None
        self._mode = Mode.HOVERING
        self._hold_reason = reason
        self._holding = True

    def _resume(self):
        """CONTINUE from a user hover: drop the hold anchor and track again."""
        self._mode = Mode.TRACKING
        self._hold_reason = None
        self._holding = False
        self._settled = self._goal_count = 0
        self._anchor = None
        self._warm = None

    def _enter_braking(self, m, reason):
        self._mode = Mode.BRAKING
        self._brake_speed = float(np.linalg.norm(m.velocity))
        self._pending_reason = self._pending_reason or reason
        self._hold_reason = None
        self._holding = False
        self._settled = 0
        self._stop_count = 0
        self._anchor = None
        self._replan = None

    def _cancel_pending(self):
        self._pending = None
        self._pending_reason = None
        self._replan = None
        self._stop_count = 0
        if self._mode is Mode.REPLANNING:
            self._mode = Mode.HOVERING

    def _build_replan(self, m, reason):
        pending = self._pending
        if pending is None:
            return None
        if (self._replan is not None
                and self._replan.rejected_trajectory_id == pending.identifier
                and self._replan.reason == reason):
            return None
        self._replan_seq += 1
        return ReplanRequest(
            required=True,
            request_id=f"replan-{self._replan_seq}-{pending.identifier}",
            rejected_trajectory_id=pending.identifier,
            reason=reason,
            current_position=np.array(m.position, copy=True),
            current_velocity=np.array(m.velocity, copy=True),
            current_yaw=m.yaw,
            goal_position=np.array(pending.path.points[-1], copy=True),
        )

    def _enter_replanning(self, m, reason):
        self._mode = Mode.REPLANNING
        self._hold_reason = HoldReason.WAIT_REPLAN
        self._holding = True
        self._warm = None
        self._stop_count = 0
        event = self._build_replan(m, reason)
        if event is not None:
            self._replan_event = self._replan = event

    def _stop_hover(self, m):
        self._enter_hover(m, HoldReason.SWITCH_STOPPED)
        self._anchor = m.position.copy()
        if m.yaw is not None:
            self._yaw = float(m.yaw)
        self._warm = None

    def _braking_step(self, m):
        """BRAKING: keep the old corridor, decelerate, stop, then retry once."""
        cfg = self.cfg
        out = self._track(self._plan, m, False, brake=self._brake_speed) if self._plan else SolveOutcome(
            False, Reason.BRAKE_INFEASIBLE, "no committed trajectory to brake along")
        if not out.ok:
            # Nothing feasible left to brake with: hold inside the old corridor and
            # report the failure.  The corridor is never dropped.
            self._fallback = "brake"
            hold = self._hold(m)
            hold.detail = out.detail or hold.detail
            hold.status = out.status
            if self._stop_count >= cfg.stop_confirm_cycles:
                self._stop_hover(m)
            if hold.ok and out.reason not in (Reason.BRAKE_INFEASIBLE, Reason.TIMEOUT):
                # The delivered command is a verified hold inside the old corridor:
                # a discarded solve failure is not what this cycle reports.
                return hold, Reason.BRAKING
            return hold, out.reason
        self._warm, self._holding = out, False
        if self._stop_count < cfg.stop_confirm_cycles:
            return out, None
        self._stop_hover(m)
        if self._pending is None:
            return out, None
        self._retry_used = True
        return self._stopped_retry(m)

    def _stopped_retry(self, m):
        pending = self._pending
        self._stage = "STOPPED_RETRY"
        out = self._try_accept(pending, m)
        if out.ok:
            self._commit(pending, out)
            return out, None
        self._pending_reason = out.reason
        if out.reason in RECOVERABLE:
            self._enter_replanning(m, out.reason)
            return self._hold(m), None
        self._pending = None
        return self._hold(m), out.reason

    def _tracking_step(self, m, error=None):
        cfg = self.cfg
        if self._plan is None:
            self._enter_hover(m, HoldReason.USER_HOVER)
            return self._hold(m), error or Reason.NO_PATH
        if self._finished:
            return self._hold(m), error
        out = self._track(self._plan, m, False)
        if self._elapsed() > cfg.budget_ms - cfg.brake_reserve_ms:
            out = SolveOutcome(False, Reason.TIMEOUT)
        if not out.ok:
            self._fallback = "brake"
            hold = self._hold(m)
            if hold.ok and out.detail and not error:
                hold.detail = out.detail
            return hold, error or out.reason
        self._warm, self._holding = out, False
        self._accepted = True
        plan = self._plan
        near = (plan.path.length - plan.observed <= cfg.goal_slack_m
                and np.linalg.norm(m.position - plan.path.points[-1]) <= cfg.goal_position_tol_m)
        self._goal_count = self._goal_count + 1 if near and self._slow(m) else 0
        if self._goal_count >= cfg.goal_confirm_steps:
            self._finished = True
        return out, error

    def _dispatch_candidate(self, plan, m, request):
        cfg = self.cfg
        if self._mode is Mode.BRAKING:
            # A newer candidate only replaces the queued one; braking restarts never.
            self._pending, self._pending_reason = plan, None
            self._replan = None
            self._retry_used = False
            out, error = self._braking_step(m)
            return self._emit(m, request, out, error)
        from_rest = self._mode in (Mode.HOVERING, Mode.REPLANNING)
        self._stage = "STOPPED_RETRY" if from_rest else "DIRECT"
        self._pending, self._pending_reason = plan, None
        self._replan = None
        self._retry_used = False
        out = self._try_accept(plan, m)
        if out.ok:
            self._commit(plan, out)
            return self._emit(m, request, out, None)
        self._pending_reason = out.reason
        if out.reason not in RECOVERABLE:
            # Input or protocol failure: never a reason to leave the current plan.
            self._pending = None
            out, error = self._tracking_step(m, out.reason) if not from_rest else (self._hold(m), out.reason)
            return self._emit(m, request, out, error)
        if self._plan is not None and not from_rest:
            self._fallback = "brake"
            self._enter_braking(m, out.reason)
            out, error = self._braking_step(m)
            return self._emit(m, request, out, error)
        # Already hovering: this attempt was the stopped retry, so do not repeat it.
        self._enter_hover(m, HoldReason.SWITCH_STOPPED)
        hold = self._hold(m)
        if self._stop_count >= cfg.stop_confirm_cycles:
            self._retry_used = True
        return self._emit(m, request, hold, out.reason)

    def step(self, state, request):
        self._start = perf_counter()
        self._chain = None
        self._stage = ""
        self._fallback = "none"
        self._solve_ms = 0.
        self._assumed = False
        self._accepted = False
        self._replan_event = None
        self._stop_distance = self._remaining = self._measured = None
        cfg = self.cfg
        try:
            m = state.validated()
        except (TypeError, AttributeError, ValueError, OverflowError):
            self._goal_count = self._settled = self._stop_count = 0
            return self._emit(None, None, SolveOutcome(False, Reason.INVALID_STATE), None)
        self._measured = float(np.linalg.norm(m.velocity))
        self._stop_count = self._stop_count + 1 if self._stopped(m) else 0
        if self._prev is None:
            self._assumed = True
            self.sync_command(m.velocity)
        if self._z is None:
            self._z = m.z
        if self._yaw is None:
            self._yaw = m.yaw
        candidate = error = None
        try:
            cmd = request.resolved_command()
            if cmd == Command.HOVER:
                self._cancel_pending()
            if cmd == Command.UPDATE:
                candidate, error = self._candidate(request)
        except (InvalidPlan, TypeError, AttributeError, ValueError, KeyError, OverflowError) as exc:
            error = getattr(exc, "reason", Reason.INVALID_PLAN)
            candidate = None
            cmd = Command.CONTINUE
        if cmd == Command.HOVER:
            self._enter_hover(m, HoldReason.GOAL_FINISHED if self._finished else HoldReason.USER_HOVER)
            self._accepted = True
            return self._emit(m, request, self._hold(m), None)
        if candidate is not None:
            return self._dispatch_candidate(candidate, m, request)
        if self._mode is Mode.BRAKING:
            out, error = self._braking_step(m)
            return self._emit(m, request, out, error)
        if self._mode is Mode.REPLANNING:
            return self._emit(m, request, self._hold(m), error)
        if self._mode is Mode.HOVERING:
            if self._retry_due():
                self._retry_used = True
                out, error = self._stopped_retry(m)
                return self._emit(m, request, out, error)
            if cmd == Command.CONTINUE and self._plan is not None and not self._finished:
                self._resume()
                out, error = self._tracking_step(m, error)
                return self._emit(m, request, out, error)
            return self._emit(m, request, self._hold(m), error)
        out, error = self._tracking_step(m, error)
        return self._emit(m, request, out, error)

    def _emit(self, m, request, out, error):
        cfg, plan = self.cfg, self._plan
        ids = np.array(self._chain.interval_regions) if self._chain else None
        velocity = yaw_rate = None
        if m is not None and self._elapsed() >= cfg.budget_ms:
            self._warm = None
            out = SolveOutcome(False, Reason.TIMEOUT)
        if out.ok:
            self._prev = out.states[4:6, 1].copy()
            if (not self._holding and plan is not None
                    and np.linalg.norm(m.velocity) >= cfg.min_heading_speed):
                t = plan.path.tangent(plan.observed + cfg.yaw_lookahead_m)
                if np.linalg.norm(t) > 1e-6:
                    self._yaw = math.atan2(t[1], t[0])
            dz = 0 if m.z is None else self._z - m.z
            velocity = np.r_[self._prev, np.clip(cfg.k_z * dz, -cfg.v_z_max, cfg.v_z_max)]
            delta = 0 if m.yaw is None or self._yaw is None else wrap_angle(self._yaw - m.yaw)
            yaw_rate = float(np.clip(cfg.k_psi * delta, -cfg.omega_max, cfg.omega_max))
        if error:
            reason = error
        elif not out.ok:
            reason = out.reason
        elif self._finished:
            reason = Reason.FINISHED
        elif self._mode is Mode.BRAKING:
            reason = Reason.BRAKING
        elif self._mode is Mode.REPLANNING:
            reason = Reason.WAITING_REPLAN
        elif self._holding:
            reason = Reason.HOLDING
        else:
            reason = Reason.OK
        X = out.states if out.ok else None
        self._debug = StepDebug(
            command=str(getattr(getattr(request, "command", None), "name", "")),
            reason=reason, detail=out.detail, assumed_previous=self._assumed,
            mode=self._mode.name, hold_reason=self._hold_reason,
            active_path_id=plan.identifier if plan else None,
            measured_progress=plan.observed if plan else None,
            virtual_progress=float(X[6, 0]) if out.ok and len(X) == 8 else None,
            predicted_states=X, predicted_inputs=out.inputs if out.ok else None,
            predicted_positions=X[:2] if out.ok else None,
            predicted_velocities=X[2:4] if out.ok else None,
            predicted_commands=X[4:6, 1:] if out.ok else None,
            nominal_progress=out.nominal_s, solver_status=out.status, solver_iterations=out.iterations,
            interval_regions=ids, corridor_path_id=plan.identifier if plan else None,
            stopping_for_update=self._pending is not None,
            pending_path_id=self._pending.identifier if self._pending else None,
            stopped_cycles=self._stop_count, retried_from_stop=self._stage == "STOPPED_RETRY",
            update_attempt_stage=self._stage,
            direct_reject_reason=self._pending_reason,
            stopped_retry_reason=self._pending_reason if self._stage == "STOPPED_RETRY" else None,
            braking_start_speed=self._brake_speed if self._mode is Mode.BRAKING else None,
            measured_speed=self._measured,
            brake_acceleration_limit=min(cfg.brake_decel, self._brake_limit()),
            estimated_stopping_distance=self._stop_distance,
            remaining_old_path_length=self._remaining,
            stop_confirm_count=self._stop_count,
            replan_request_id=self._replan.request_id if self._replan else None,
            replan_request_reason=self._replan.reason if self._replan else None,
            max_dynamics_residual=out.max_dynamics_residual, max_hard_residual=out.max_hard_residual,
            min_corridor_margin=out.min_corridor_margin, geometry_verified=out.ok and self._chain is not None,
            solve_ms=self._solve_ms or None, step_ms=self._elapsed(), fallback=self._fallback,
            warm_start_enabled=out.warm_started, finished=self._finished, goal_confirm_count=self._goal_count)
        return ControlResult(velocity, yaw_rate, out.ok and not error and self._accepted, self._finished,
                             plan.path.length - plan.observed if plan else None, out.ok,
                             reason, self.last_debug, mode=self._mode.name,
                             replan_request=self._replan_event)
