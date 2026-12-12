"""One synchronous control cycle with transactional path adoption."""
from copy import deepcopy
from dataclasses import dataclass
import math
from time import perf_counter

import numpy as np

from .path import (InvalidPlan, NormalizedCorridor, Polyline, normalise_corridor,
                   plan_regions, speed_profile)
from .solver import (SolveOutcome, TrackingReference, _model, _model6, _verify_hold,
                     solve_hold, solve_tracking, warm_start_supported)
from .transition import prepare_transition
from .types import (Command, ControllerConfig, ControlResult, Corridor, Reason,
                    StepDebug, as_float_array, trajectory_digest, wrap_angle)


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
    def __init__(self, config=None, c_prev=None):
        self.cfg = config or ControllerConfig()
        self._cache = {}
        # _plan is the accepted destination. _source owns the current braking tube.
        self._source = self._bridge = None
        self._pending = None
        self._stopped_cycles = 0
        self._retry_failed = False
        self._plan = self._warm = self._anchor = self._debug = None
        self._last_id = self._rejected = self._yaw = None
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
        if self._bridge:
            self._bridge = None
        self.cfg = cfg
        self._warm = None
        self._cache.clear()

    def sync_command(self, c_prev):
        self._prev = as_float_array(c_prev, (2,), "c_prev")
        self._stopped_cycles = 0
        self._warm = None

    @property
    def last_debug(self):
        return deepcopy(self._debug)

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
            if i == self._last_id and self._rejected:
                return None, self._rejected
        tube = Corridor.from_payload(request.corridor)
        path = Polyline(request.trajectory)
        digest = trajectory_digest(request.trajectory) + tube.digest()
        if i is not None and i == self._last_id:
            if self._plan.identifier != i:
                return None, Reason.STALE_UPDATE
            return None, None if digest == self._plan.digest else Reason.ID_CONFLICT
        tube = normalise_corridor(tube, path.length, cfg.corridor_margin_tol_m, tube.margin_m)
        if not any(tube.regions[j].clearance(path.points[-1]) >= 0
                   for j in tube.station_regions[-1]):
            raise InvalidPlan(Reason.GOAL_OUTSIDE_CORRIDOR)
        return _Plan(path, tube, speed_profile(path, cfg), i, digest), None

    def _track(self, plan, m, new):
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

    def _handover(self, bridge, m):
        cfg = self.cfg
        chain = bridge.chain()
        first = bridge.tube.regions[chain.interval_regions[0]]
        if first.clearance(m.position) < -cfg.residual_tol:
            return SolveOutcome(False, Reason.HARD_VIOLATION, "outside transition cell")
        remaining = cfg.budget_ms - cfg.brake_reserve_ms - self._elapsed()
        if remaining <= 0:
            return SolveOutcome(False, Reason.TIMEOUT)
        x = np.r_[m.position, m.velocity, self._prev]
        out = self._solve(solve_hold, x, chain, bridge.tube, None, None, None, None,
                          None, cfg, remaining, True, bridge.goal)
        if out.ok:
            self._chain = chain
        return out

    def _hold(self, m):
        cfg = self.cfg
        if not self._holding:
            self._yaw = m.yaw
            self._anchor = None
            self._settled = 0
        self._bridge = None
        self._holding = True
        self._warm = None
        self._goal_count = 0
        if self._finished:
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
        if self._source:
            tube = self._source.tube
            s = self._source.path.project(m.position, self._source.observed, cfg.project_ahead_m,
                                          cfg.project_back_m, m.velocity).s
            stations = [s]
            for p in X[:2].T[1:]:
                s = self._source.path.project(p, s, cfg.project_ahead_m, cfg.project_back_m).s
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

    def _at_rest(self, m):
        tol = self.cfg.stop_retry_speed_tol
        return max(np.linalg.norm(m.velocity), np.linalg.norm(self._prev)) <= tol

    def step(self, state, request):
        self._start = perf_counter()
        self._chain = None
        self._executing = None
        self._retrying = False
        self._fallback = "none"
        self._solve_ms = 0.
        self._assumed = False
        cfg = self.cfg
        try:
            m = state.validated()
        except (TypeError, AttributeError, ValueError, OverflowError):
            self._goal_count = self._settled = self._stopped_cycles = 0
            return self._emit(None, None, SolveOutcome(False, Reason.INVALID_STATE), None)
        if self._prev is None:
            self._assumed = True
            self.sync_command(m.velocity)
        if self._z is None:
            self._z = m.z
        if self._yaw is None:
            self._yaw = m.yaw
        candidate = error = cmd = None
        try:
            cmd = request.resolved_command()
            if cmd == Command.HOVER:
                # Explicit pause cancels a queued switch. Never launch on a hover cycle.
                self._pending = None
                self._stopped_cycles = 0
            if cmd == Command.UPDATE:
                candidate, error = self._candidate(request)
                if candidate is not None:
                    self._pending = None
                    self._stopped_cycles = 0
                    self._retry_failed = False
                if error not in (None, Reason.STALE_UPDATE) or (not candidate and self._holding):
                    cmd = Command.HOVER
                else:
                    cmd = Command.CONTINUE
        except (InvalidPlan, TypeError, AttributeError, ValueError, KeyError, OverflowError) as exc:
            error = getattr(exc, "reason", Reason.INVALID_PLAN)
            cmd = Command.HOVER
        if self._pending is not None:
            # The controller, not the sender, owns this single retry. A duplicate
            # UPDATE may brake but never consumes the retry or starts a new one.
            if self._at_rest(m):
                self._stopped_cycles += 1
            else:
                self._stopped_cycles = 0
            if (cmd == Command.CONTINUE and error is None
                    and self._stopped_cycles >= cfg.goal_confirm_steps):
                candidate, self._pending = self._pending, None
                self._retrying = True
            else:
                self._fallback = "brake"
                return self._emit(m, request, self._hold(m), error)
        if self._retry_failed and not candidate:
            cmd = Command.HOVER
        plan = candidate or self._plan
        failure = None
        if cmd != Command.HOVER and plan and (candidate or not self._finished):
            bridge = None if candidate else self._bridge
            if bridge is not None:
                out = self._handover(bridge, m)
            else:
                out = self._track(plan, m, candidate is not None)
                eligible = (Reason.OUTSIDE_NEW_CORRIDOR, Reason.NO_CORRIDOR_CHAIN,
                            Reason.QP_FAILED, Reason.HARD_VIOLATION)
                if (cfg.transition_enabled and not out.ok and out.reason in eligible
                        and self._source is not None and self._source is not plan
                        and self._elapsed() < cfg.budget_ms - cfg.brake_reserve_ms):
                    trial = prepare_transition(self._source, plan, m, cfg, out.reason)
                    if trial is not None:
                        transition = self._handover(trial, m)
                        if transition.ok:
                            bridge, out = trial, transition
                        else:
                            out.detail += f" | transition {transition.reason} {transition.detail}"
            if self._elapsed() > cfg.budget_ms - cfg.brake_reserve_ms:
                out = SolveOutcome(False, Reason.TIMEOUT)
            if out.ok:
                if candidate:
                    self._retry_failed = False
                    self._finished = False
                    self._goal_count = 0
                    if plan.identifier is not None:
                        self._last_id, self._rejected = plan.identifier, None
                self._plan, self._holding = plan, False
                if bridge is not None:
                    self._goal_count = 0
                    self._warm = None
                    self._executing = bridge
                    self._bridge = bridge.shifted()
                    if bridge.old_count:
                        old = bridge.source
                        old.observed = old.path.project(m.position, old.observed, cfg.project_ahead_m,
                                                        cfg.project_back_m, m.velocity).s
                    if self._bridge is None or not self._bridge.old_count:
                        self._source = plan
                    if not bridge.old_count:
                        plan.observed = plan.path.project(m.position, plan.observed,
                                                         cfg.project_ahead_m, cfg.project_back_m).s
                    return self._emit(m, request, out, error)
                self._bridge = None
                self._source, self._warm = plan, out
                near = (plan.path.length - plan.observed <= cfg.goal_slack_m
                        and np.linalg.norm(m.position - plan.path.points[-1]) <= cfg.goal_position_tol_m)
                self._goal_count = self._goal_count + 1 if near and self._slow(m) else 0
                if self._goal_count < cfg.goal_confirm_steps:
                    return self._emit(m, request, out, error)
                self._finished = True
            else:
                failure = out
                error = error or out.reason
                if self._retrying:
                    self._retry_failed = True
                    if candidate.identifier is not None:
                        self._rejected = error
                elif (self._source is not None and (candidate or bridge)
                      and not self._at_rest(m) and out.reason in (
                          Reason.OUTSIDE_NEW_CORRIDOR, Reason.NO_CORRIDOR_CHAIN,
                          Reason.QP_FAILED, Reason.HARD_VIOLATION, Reason.TIMEOUT)):
                    self._pending = plan
                    self._stopped_cycles = 0
        elif plan is None and cmd == Command.CONTINUE:
            error = error or Reason.NO_PATH
        if (error and getattr(request, "command", None) in (Command.UPDATE, "UPDATE")
                and getattr(request, "trajectory_id", None) is not None):
            i = request.trajectory_id
            if isinstance(i, (int, np.integer)) and (self._last_id is None or i > self._last_id):
                self._last_id, self._rejected = i, error
        if error and error != Reason.NO_PATH:
            self._fallback = "brake"
        out = self._hold(m)
        if failure:
            out.detail = failure.detail or out.detail
            out.status = failure.status
        return self._emit(m, request, out, error)

    def _emit(self, m, request, out, error):
        cfg, plan = self.cfg, self._plan
        bridge = self._executing
        owner = bridge.source if bridge and bridge.old_count else self._source
        ids = np.array(self._chain.interval_regions) if self._chain else None
        if bridge and bridge.old_count:
            ids[:bridge.old_count] -= len(plan.tube.regions)
        velocity = yaw_rate = None
        if m is not None and self._elapsed() >= cfg.budget_ms:
            self._warm = None
            out = SolveOutcome(False, Reason.TIMEOUT)
        if not out.ok:
            self._stopped_cycles = 0
        if out.ok:
            self._prev = out.states[4:6, 1].copy()
            if not self._holding and np.linalg.norm(m.velocity) >= cfg.min_heading_speed:
                t = plan.path.tangent(plan.observed + cfg.yaw_lookahead_m)
                if bridge:
                    t = out.states[2:4, min(out.states.shape[1]-1, 3)]
                if np.linalg.norm(t) > 1e-6:
                    self._yaw = math.atan2(t[1], t[0])
            dz = 0 if m.z is None else self._z - m.z
            velocity = np.r_[self._prev, np.clip(cfg.k_z * dz, -cfg.v_z_max, cfg.v_z_max)]
            delta = 0 if m.yaw is None or self._yaw is None else wrap_angle(self._yaw - m.yaw)
            yaw_rate = float(np.clip(cfg.k_psi * delta, -cfg.omega_max, cfg.omega_max))
        reason = error or (out.reason if not out.ok else Reason.FINISHED if self._finished
                           else Reason.HOLDING if self._holding else Reason.OK)
        X = out.states if out.ok else None
        self._debug = StepDebug(
            command=str(getattr(getattr(request, "command", None), "name", "")),
            reason=reason, detail=out.detail, assumed_previous=self._assumed,
            active_path_id=plan.identifier if plan else None,
            measured_progress=plan.observed if plan else None,
            virtual_progress=float(X[6, 0]) if out.ok and len(X) == 8 else None,
            predicted_states=X, predicted_inputs=out.inputs if out.ok else None,
            predicted_positions=X[:2] if out.ok else None,
            predicted_velocities=X[2:4] if out.ok else None,
            predicted_commands=X[4:6, 1:] if out.ok else None,
            nominal_progress=out.nominal_s, solver_status=out.status, solver_iterations=out.iterations,
            interval_regions=ids, corridor_path_id=owner.identifier if owner else None,
            stopping_for_update=self._pending is not None,
            pending_path_id=self._pending.identifier if self._pending else None,
            stopped_cycles=self._stopped_cycles, retried_from_stop=self._retrying,
            transitioning=bridge is not None,
            transition_steps=len(bridge.intervals) if bridge else 0,
            join_progress=bridge.join_s if bridge else None,
            direct_failure=bridge.direct_failure if bridge else None,
            previous_intervals=bridge.old_count if bridge else 0,
            max_dynamics_residual=out.max_dynamics_residual, max_hard_residual=out.max_hard_residual,
            min_corridor_margin=out.min_corridor_margin, geometry_verified=out.ok and plan is not None,
            solve_ms=self._solve_ms or None, step_ms=self._elapsed(), fallback=self._fallback,
            warm_start_enabled=out.warm_started, finished=self._finished, goal_confirm_count=self._goal_count)
        return ControlResult(velocity, yaw_rate, out.ok and not error, self._finished,
                             plan.path.length - plan.observed if plan else None, out.ok,
                             reason, self.last_debug)
