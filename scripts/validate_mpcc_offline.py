r"""Offline closed-loop validation for the ``mpcc`` controller.

The runner drives the controller with a fixed set of synthetic paths,
corridors and command schedules.  It never touches the training stack and it
does not reuse the solver's predicted states: the returned velocity setpoint
is applied to an independent first-order velocity-loop simulator.

Usage (repository root, ``src`` on ``PYTHONPATH``)::

    set PYTHONPATH=%CD%\\src
    python -m scripts.validate_mpcc_offline --suite all --seed 42

The script prints one table row per scenario and writes the full record to
``--out`` (JSON).  A non-zero exit code means at least one hard check failed.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from mpcc.controller import MPCCController  # noqa: E402
from mpcc.path import Polyline, interval_violation, normalise_corridor  # noqa: E402
from mpcc.types import (  # noqa: E402
    Command,
    ControllerConfig,
    ControllerState,
    Corridor,
    MPCCRequest,
    Reason,
    Region,
)

# Reasons a trajectory switch may legitimately report on its own update cycle.
SWITCH_REASONS = {
    Reason.OUTSIDE_NEW_CORRIDOR,
    Reason.NO_CORRIDOR_CHAIN,
    Reason.AMBIGUOUS_PROJECTION,
    Reason.BRAKING,
    Reason.QP_FAILED,
    Reason.HARD_VIOLATION,
}

# ---------------------------------------------------------------------------
# independent simulator
# ---------------------------------------------------------------------------


class VelocityLoopSim:
    """First-order velocity loop with optional one-step input delay.

    The controller's returned velocity setpoint is the input; the simulated
    velocity relaxes towards it with time constant ``tau`` and the position is
    integrated with the *actual* velocity, never with a prediction.
    """

    def __init__(self, position, velocity=None, yaw: float = 0.0, tau: float = 0.15, delay: int = 0) -> None:
        self.position = np.array(position, dtype=float)
        self.velocity = np.zeros(2) if velocity is None else np.array(velocity, dtype=float)
        self.yaw = float(yaw)
        self.tau = float(tau)
        self.delay = max(0, int(delay))
        self.queue: List[np.ndarray] = [np.zeros(2) for _ in range(self.delay)]

    def state(self) -> ControllerState:
        return ControllerState(
            position=self.position.copy(),
            velocity=self.velocity.copy(),
            yaw=float(self.yaw),
        )

    def advance(self, setpoint, dt: float) -> np.ndarray:
        u = np.array(setpoint, dtype=float)[0:2]
        if self.delay:
            self.queue.append(u)
            u = self.queue.pop(0)
        self.position += u * dt + (self.velocity - u) * self.tau * (1 - math.exp(-dt/self.tau))
        self.velocity = u + (self.velocity - u) * math.exp(-dt/self.tau)
        return u


def _arc_points(waypoints: Sequence[Sequence[float]], step: float = 0.25) -> np.ndarray:
    """Splits a polyline into points spaced at most ``step`` apart."""
    pts = np.asarray(waypoints, dtype=float)
    out = [pts[0]]
    for a, b in zip(pts[:-1], pts[1:]):
        length = float(np.linalg.norm(b - a))
        count = max(1, int(math.ceil(length / step)))
        for i in range(1, count + 1):
            out.append(a + (b - a) * (i / count))
    return np.asarray(out)


def _corridor(
    points: np.ndarray,
    half_width: float = 0.5,
    margin: float = 0.1,
) -> Corridor:
    path = Polyline(points)
    length = float(path.length)
    # Stations every 0.5 m: an interval of 0.2 m (the reference step at
    # walking speed) then always fits inside one convex square region.
    stations = max(2, int(math.ceil(length / 0.5)) + 1)
    arc = np.linspace(0.0, length, stations)
    half = float(half_width)
    squares = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]])
    regions = []
    for station in arc:
        point, _, _ = path.pose(float(station))
        x, y = float(point[0]), float(point[1])
        bias = np.array([x + half, y + half, half - x, half - y])
        regions.append(Region(A=squares, bias=bias))
    return Corridor(arc_length=arc, regions=regions, margin_m=float(margin))


def _trimmed(points: np.ndarray, s0: float) -> np.ndarray:
    """Returns the path from arc length ``s0`` onwards, resampled at 0.1 m."""
    dense = _arc_points(points, 0.1)
    path = Polyline(dense)
    s = np.linspace(0.0, path.length, len(dense))
    keep = dense[s > s0 + 1e-9]
    head = path.pose(min(s0, path.length))[0]
    return np.vstack([head[None, :], keep])


def _straight(length: float) -> np.ndarray:
    return _arc_points([(0.0, 0.0), (length, 0.0)])


def _s_curve() -> np.ndarray:
    pts = [(0.0, 0.0), (3.0, 1.2), (6.0, -1.2), (9.0, 1.2), (12.0, 0.0)]
    return _arc_points(pts)


def _l_shape() -> np.ndarray:
    return _arc_points([(0.0, 0.0), (6.0, 0.0), (6.0, 6.0)])


def _hairpin() -> np.ndarray:
    return _arc_points([(0.0, 0.0), (8.0, 0.0), (8.6, 0.0), (8.6, 1.2), (0.0, 1.2)])


# ---------------------------------------------------------------------------
# scenarios
# ---------------------------------------------------------------------------


@dataclass
class Event:
    """Command switch at ``step`` (0-based)."""

    step: int
    command: Command
    points: Optional[np.ndarray] = None
    corridor: Optional[Corridor] = None


@dataclass
class Scenario:
    name: str
    start: Tuple[float, float]
    velocity: Tuple[float, float]
    initial_points: Optional[np.ndarray]
    half_width: float = 0.5
    margin: float = 0.1
    goal: Optional[Sequence[float]] = None
    events: List[Event] = field(default_factory=list)
    max_steps: int = 320
    tau: float = 0.15
    delay: int = 0
    expect_finish: bool = True
    expect_reason: Optional[str] = None
    mismatch: bool = False
    note: str = ""


def _build_scenarios() -> List[Scenario]:
    scenarios: List[Scenario] = []
    straight = _straight(20.0)
    goal = (20.0, 0.0)

    scenarios.append(Scenario("no_path_hold", (0.0, 0.0), (0.0, 0.0), None, max_steps=12, expect_finish=False, note="hover without a path"))
    scenarios.append(Scenario("static_start", (0.0, 0.0), (0.0, 0.0), straight, goal=goal))
    scenarios.append(Scenario("short_straight", (0.0, 0.0), (0.0, 0.0), _straight(5.0), goal=(5.0, 0.0)))
    scenarios.append(Scenario("long_straight", (0.0, 0.0), (0.0, 0.0), _straight(40.0), goal=(40.0, 0.0)))
    scenarios.append(Scenario("s_curve", (0.0, 0.0), (0.0, 0.0), _s_curve(), goal=(12.0, 0.0), max_steps=360))
    scenarios.append(Scenario("right_angle", (0.0, 0.0), (0.0, 0.0), _l_shape(), goal=(6.0, 6.0), max_steps=300))
    scenarios.append(Scenario("hairpin", (0.0, 0.0), (0.0, 0.0), _hairpin(), goal=(0.0, 1.2), max_steps=420))
    scenarios.append(Scenario("overlapping_corridor", (0.0, 0.0), (0.0, 0.0), _straight(15.0), half_width=3.0, goal=(15.0, 0.0), note="adjacent interval regions overlap"))

    # ---- handovers --------------------------------------------------------
    # At step 20 (about 3.2 m travelled) the controller receives a new
    # path.  The new corridor must contain the current position.
    x_now = 3.2

    same_start = np.array([x_now, 0.0])
    same = np.vstack([same_start[None, :], _arc_points([(x_now, 0.0), (x_now + 20.0, 0.0)])])
    sc = Scenario("handover_same_direction", (0.0, 0.0), (0.0, 0.0), straight, goal=goal, max_steps=260)
    sc.events.append(Event(20, Command.UPDATE, points=same, corridor=_corridor(same, 1.5)))
    sc.note = "same direction, full width handover"
    scenarios.append(sc)

    turn90 = np.vstack([same_start[None, :], _arc_points([(x_now, 0.0), (x_now, 10.0)])])
    sc = Scenario("handover_90deg", (0.0, 0.0), (0.0, 0.0), straight, goal=goal, max_steps=260)
    sc.events.append(Event(20, Command.UPDATE, points=turn90, corridor=_corridor(turn90, 2.0)))
    sc.note = "90 degree turn, wide corridor"
    scenarios.append(sc)

    back = np.vstack([same_start[None, :], _arc_points([(x_now, 0.0), (x_now - 10.0, 0.0)])])
    sc = Scenario("handover_180deg_wide", (0.0, 0.0), (0.0, 0.0), straight, goal=goal, max_steps=200)
    sc.events.append(Event(20, Command.UPDATE, points=back, corridor=_corridor(back, 3.0)))
    sc.note = "180 degree turn into a wide corridor"
    scenarios.append(sc)

    sc = Scenario("handover_180deg_narrow", (0.0, 0.0), (0.0, 0.0), straight, goal=goal, max_steps=60)
    sc.events.append(Event(20, Command.UPDATE, points=back, corridor=_corridor(back, 0.3)))
    sc.expect_finish = False
    sc.expect_reason = Reason.NO_CORRIDOR_CHAIN
    sc.note = "180 degree turn into a narrow corridor"
    scenarios.append(sc)

    # old path flown for 7 cycles before the new one arrives
    old = _straight(10.0)
    sc = Scenario("handover_after_7_cycles", (0.0, 0.0), (0.0, 0.0), old, goal=tuple(old[-1]), max_steps=260)
    theta = math.radians(45.0)
    rot = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
    diag = _arc_points([(0.0, 0.0), (10.0, 0.0)]) @ rot.T
    sc.events.append(Event(7, Command.UPDATE, points=diag, corridor=_corridor(diag, 2.0)))
    sc.note = "stale start must not reset progress to zero"
    scenarios.append(sc)

    # new region does not contain the current position
    sc = Scenario("new_region_rejected", (0.0, 0.0), (0.0, 0.0), straight, goal=goal, max_steps=60)
    far = _arc_points([(30.0, 10.0), (40.0, 10.0)])
    sc.events.append(Event(20, Command.UPDATE, points=far, corridor=_corridor(far, 0.5)))
    sc.expect_finish = False
    sc.expect_reason = str(Reason.OUTSIDE_NEW_CORRIDOR)
    sc.note = "outside_new_corridor must be reported, old plan kept"
    scenarios.append(sc)

    sc = Scenario("no_intersection", (0.0, 0.0), (0.0, 0.0), straight, goal=goal, max_steps=60)
    bad = _straight(10.)
    split = Corridor([0, 10], [Region([[1, 0]], [1.25]), Region([[-1, 0]], [-2.5])])
    sc.events.append(Event(10, Command.UPDATE, bad, split))
    sc.expect_finish = False
    sc.expect_reason = str(Reason.NO_CORRIDOR_CHAIN)
    sc.note = "disjoint corridor"
    scenarios.append(sc)

    # ---- command handling --------------------------------------------------
    sc = Scenario("repeated_update", (0.0, 0.0), (0.0, 0.0), straight, goal=goal, max_steps=160)
    sc.events.append(Event(5, Command.UPDATE, points=_trimmed(straight, 0.0), corridor=_corridor(straight, 0.5)))
    sc.events.append(Event(6, Command.UPDATE, points=_trimmed(straight, 0.0), corridor=_corridor(straight, 0.5)))
    sc.note = "duplicate digests may be deduplicated, not re-initialised"
    scenarios.append(sc)

    sc = Scenario("hover_while_moving", (0.0, 0.0), (0.0, 0.0), straight, goal=goal, max_steps=240)
    sc.events.append(Event(60, Command.HOVER))
    sc.events.append(Event(65, Command.CONTINUE))
    sc.note = "brake, hold, then resume from re-projection"
    scenarios.append(sc)

    sc = Scenario("persistent_hover", (0.0, 0.0), (0.0, 0.0), straight, goal=goal, max_steps=160)
    sc.events.append(Event(40, Command.HOVER))
    for step in (44, 48, 52, 56):
        sc.events.append(Event(step, Command.HOVER))
    sc.expect_finish = False
    sc.note = "anchor must stay fixed, no pull-back to the brake origin"
    scenarios.append(sc)

    sc = Scenario("continue_resume", (0.0, 0.0), (0.0, 0.0), straight, goal=goal, max_steps=260)
    sc.events.append(Event(50, Command.HOVER))
    sc.events.append(Event(75, Command.CONTINUE))
    sc.note = "continue resumes after hover"
    scenarios.append(sc)

    # ---- goal handling ------------------------------------------------------
    scenarios.append(Scenario("fast_through_goal", (0.9, 0.), (2., 0.), _straight(1.), half_width=3.))
    sc = Scenario("handover_near_goal", (0., 0.), (0., 0.), _straight(5.))
    repl = _arc_points([(5., 0.), (8., 4.)])
    sc.events.append(Event(40, Command.UPDATE, repl, _corridor(repl, 1.)))
    scenarios.append(sc)
    sc = Scenario("mismatched_length", (0., 0.), (0., 0.), straight, max_steps=60,
                  expect_finish=False, expect_reason=Reason.INVALID_PLAN)
    sc.events.append(Event(10, Command.UPDATE, straight, _corridor(_straight(10.))))
    scenarios.append(sc)

    # Wide departure tube followed by a turn too tight for direct takeover.
    # The corridor starts just past the braked stop point (about 1.4 m from a
    # 2 m/s switch), so the vehicle may stop inside it and retry from rest.
    for label, start, direction in (("forward", 1.8, (1., 0.)), ("90", 2.0, (0., 1.)),
                                    ("180", 2.6, (-1., 0.))):
        points = np.array([start, 0.]) + np.outer([0., 6.], direction)
        scenarios.append(Scenario("handover_transition_" + label, (0., 0.), (2., 0.),
                                  _straight(12.), half_width=3.,
                                  events=[Event(4, Command.UPDATE, points, _corridor(points, .55))]))

    # ---- velocity-loop mismatch, reported separately -----------------------
    for scale, delay in ((0.7, 0), (1.3, 0), (1.0, 1)):
        sc = Scenario(
            f"mismatch_tau_{scale:.1f}_delay_{delay}",
            (0.0, 0.0),
            (0.0, 0.0),
            _straight(30.0),
            goal=(30.0, 0.0),
            tau=0.15 * scale,
            delay=delay,
            max_steps=360,
            mismatch=True,
        )
        scenarios.append(sc)

    return scenarios


# ---------------------------------------------------------------------------
# runner
# ---------------------------------------------------------------------------


def _percentile(values: Sequence[float], q: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=float), q)) if values else math.nan


def run_scenario(sc: Scenario, cfg: ControllerConfig, seed: int, pace=False) -> Dict:
    ctrl = MPCCController(cfg)
    sim = VelocityLoopSim(sc.start, sc.velocity, tau=sc.tau, delay=sc.delay)
    events = {e.step: e for e in sc.events}
    if sc.initial_points is not None:
        events[0] = Event(0, Command.UPDATE, sc.initial_points,
                          _corridor(sc.initial_points, sc.half_width, sc.margin))
    path = finished_at = None
    candidate = None
    tubes = {}
    brake_steps = stop_retries = replan_requests = 0
    reasons, rejects, updates = {}, {}, []
    solve_ms, step_ms, jumps, margins, lateral, trace = [], [], [], [], [], []
    prev = sim.velocity.copy()
    command = Command.CONTINUE
    fallbacks = dropped_corridors = invalid = violations = 0
    for step in range(sc.max_steps):
        if pace and step:
            time.sleep(max(0, cfg.dt - (time.perf_counter() - start)))
        event = events.get(step)
        if event:
            command = event.command
        request = MPCCRequest(command)
        if command == Command.UPDATE:
            cid = 5 if sc.name == "repeated_update" and step == 6 else step
            request = MPCCRequest(command, event.points, event.corridor, cid)
            command = Command.CONTINUE
        state = sim.state()
        start = time.perf_counter()
        result = ctrl.step(state, request)
        step_ms.append((time.perf_counter() - start) * 1000)
        debug = result.debug
        brake_steps += int(debug.mode == "BRAKING")
        stop_retries += int(debug.retried_from_stop)
        replan_requests += int(result.replan_request is not None)
        reason = result.reason
        reasons[reason] = reasons.get(reason, 0) + 1
        for key in (debug.direct_reject_reason, debug.stopped_retry_reason):
            if key:
                rejects[key] = rejects.get(key, 0) + 1
        if debug.solve_ms is not None:
            solve_ms.append(debug.solve_ms)
        if debug.fallback != "none" and result.command_valid:
            fallbacks += 1
        if request.command == Command.UPDATE:
            updates.append(dict(step=step, reason=reason, active=debug.active_path_id,
                                direct_failure=debug.direct_reject_reason,
                                stopped_retry=debug.stopped_retry_reason, mode=debug.mode,
                                speed=float(np.linalg.norm(state.velocity)), progress=debug.measured_progress))
            candidate = (cid, event.points, event.corridor)
        trace.append(dict(step=step, position=state.position.tolist(), velocity=state.velocity.tolist(),
                          command=request.command.name, reason=reason, detail=debug.detail,
                          owner=debug.corridor_path_id, mode=debug.mode, hold=debug.hold_reason,
                          stopped_cycles=debug.stopped_cycles,
                          success=result.success, finished=result.finished, valid=result.command_valid,
                          yaw_rate=result.yaw_rate, setpoint=result.velocity.tolist() if result.command_valid else None))
        if candidate and debug.active_path_id == candidate[0]:
            path = Polyline(candidate[1])
            tubes[candidate[0]] = normalise_corridor(
                candidate[2], path.length, cfg.corridor_margin_tol_m, candidate[2].margin_m)
            finished_at = None
            candidate = None
        if not result.command_valid:
            invalid += 1
            break
        velocity = result.velocity[:2]
        jumps.append(float(np.linalg.norm(velocity - prev)))
        prev = velocity
        applied = sim.advance(velocity, cfg.dt)
        sim.yaw += result.yaw_rate * cfg.dt
        if path:
            if not debug.geometry_verified or debug.interval_regions is None:
                dropped_corridors += 1
                break
            region = tubes[debug.corridor_path_id].regions[debug.interval_regions[0]]
            margins.append(-interval_violation(region, state.position, state.velocity, applied, cfg.dt, sc.tau))
            projection = path.project(state.position, debug.measured_progress,
                                      cfg.project_ahead_m, cfg.project_back_m)
            point, _, n = path.pose(projection.s)
            lateral.append(abs(float(n @ (state.position - point))))
        if (debug.max_hard_residual is None or debug.max_hard_residual > cfg.residual_tol
                or jumps[-1] > cfg.r_max * cfg.dt + cfg.residual_tol
                or (debug.solver_status and debug.fallback == "none")):
            violations += 1
        if result.finished:
            if (not path or np.linalg.norm(state.velocity) > cfg.goal_speed_tol
                    or np.linalg.norm(state.position - path.points[-1]) > cfg.goal_position_tol_m
                    or np.linalg.norm(velocity) > cfg.goal_command_tol):
                violations += 1
            if finished_at is None:
                finished_at = step
            if step >= finished_at + math.ceil(2 / cfg.dt):
                break
    steps_run = step + 1
    timeouts = reasons.get(Reason.TIMEOUT, 0)
    goal_error = float(np.linalg.norm(sim.position - path.points[-1])) if path else math.nan
    return {
        "scenario": sc.name, "brake_steps": brake_steps, "stop_retries": stop_retries,
        "replan_requests": replan_requests,
        "steps": steps_run, "trace": trace, "updates": updates,
        "invalid": invalid, "violations": violations, "timeout_rate": timeouts / steps_run,
        "held": finished_at is not None and step - finished_at >= math.ceil(2 / cfg.dt),
        "finished": finished_at is not None,
        "finished_step": finished_at,
        "goal_error": goal_error,
        "final_position": sim.position.tolist(),
        "reasons": reasons, "rejects": rejects,
        "timeouts": timeouts,
        "fallbacks": fallbacks,
        "dropped_corridors": dropped_corridors,
        "solve_p50": _percentile(solve_ms, 50),
        "solve_p95": _percentile(solve_ms, 95),
        "solve_max": float(np.max(solve_ms)) if solve_ms else math.nan,
        "step_p50": _percentile(step_ms, 50),
        "step_p95": _percentile(step_ms, 95),
        "step_max": float(np.max(step_ms)) if step_ms else math.nan,
        "max_setpoint_jump": float(np.max(jumps)) if jumps else 0.0,
        "min_hard_margin": float(np.min(margins)) if margins else math.nan,
        "lateral_rms": float(np.sqrt(np.mean(np.square(lateral)))) if lateral else math.nan,
        "lateral_p95": _percentile(lateral, 95),
        "expect_finish": sc.expect_finish,
        "expect_reason": sc.expect_reason,
        "mismatch": sc.mismatch,
        "note": sc.note,
        "seed": seed,
    }


def _verdict(record: Dict) -> Tuple[bool, str]:
    ok = True
    problems = []
    for key in ("invalid", "violations", "dropped_corridors"):
        if record[key]:
            ok = False
            problems.append(key)
    if record["scenario"] == "no_path_hold" and (
            record["trace"][0]["reason"] != Reason.NO_PATH
            or any(step["mode"] != "HOVERING" for step in record["trace"])
            or np.linalg.norm(record["final_position"]) > 1e-6):
        ok = False
        problems.append("no-path drift or wrong reason")
    if record["scenario"] == "handover_after_7_cycles" and (
            len(record["updates"]) < 2 or not record["updates"][-1]["progress"]):
        ok = False
        problems.append("reset measured progress")
    if record["scenario"] == "handover_same_direction" and (
            len(record["updates"]) < 2 or record["updates"][-1]["speed"] < .1):
        ok = False
        problems.append("handover was not in motion")
    if record["min_hard_margin"] is not None and record["min_hard_margin"] < -1e-5:
        ok = False
        problems.append("actual corridor violation")
    for update in record["updates"]:
        expected = record["expect_reason"] if update["step"] else None
        allowed = {expected, Reason.OK, Reason.BRAKING} if expected else {Reason.OK} | SWITCH_REASONS
        if update["reason"] not in allowed or (
                expected and expected not in (update["reason"], update["direct_failure"])):
            ok = False
            problems.append(f"update {update}")
    if record["scenario"].startswith("handover_transition_") and not record["brake_steps"]:
        ok = False
        problems.append("missing braking handover")
    recoverable = {str(Reason.OUTSIDE_NEW_CORRIDOR), str(Reason.NO_CORRIDOR_CHAIN)}
    if record["expect_reason"] in recoverable and (
            not record["brake_steps"] or record["stop_retries"] != 1
            or record["replan_requests"] != 1
            or record["trace"][-1]["mode"] != "REPLANNING"):
        ok = False
        problems.append("stop-retry-replan chain incomplete")
    if record["expect_finish"] and not record["held"]:
        ok = False
        problems.append("not finished")
    if not record["expect_finish"] and record["finished"]:
        ok = False
        problems.append("unexpectedly finished")
    if record["reasons"].get(str(Reason.HARD_VIOLATION), 0):
        ok = False
        problems.append("hard_violation")
    if (record["expect_reason"] is not None
            and record["reasons"].get(record["expect_reason"], 0) == 0
            and record["rejects"].get(record["expect_reason"], 0) == 0):
        ok = False
        problems.append(f"missing {record['expect_reason']}")
    if record["timeouts"] and record["steps"] > 5 and record["expect_finish"]:
        ok = False
        problems.append(f"timeouts x{record['timeouts']}")
    return ok, "; ".join(problems)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", default="all", choices=["all", "nominal", "mismatch", "handover", "line"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default=str(_ROOT / "results" / "mpcc_offline.json"))
    parser.add_argument("--pace", action="store_true", help="pace simulator at the configured sample period")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)

    cfg = ControllerConfig()
    scenarios = _build_scenarios()
    if args.suite == "nominal":
        scenarios = [s for s in scenarios if not s.mismatch]
    elif args.suite == "mismatch":
        scenarios = [s for s in scenarios if s.mismatch]
    elif args.suite == "handover":
        scenarios = [s for s in scenarios if "handover" in s.name or s.name in {"new_region_rejected", "no_intersection"}]
    elif args.suite == "line":
        scenarios = [s for s in scenarios if any(k in s.name for k in ("straight", "start", "path_hold", "through_goal"))]

    from mpcc.solver import hpipm_module
    hpipm_module().hpipm_ocp_qp_dim(1)
    print(f"suite={args.suite} scenarios={len(scenarios)} seed={args.seed}")
    header = (
        f"{'scenario':<32}{'steps':>6}{'fin':>4}{'goalErr':>9}"
        f"{'latRMS':>8}{'latP95':>8}{'jump':>7}{'minMar':>8}"
        f"{'sol50':>7}{'sol95':>7}{'step50':>8}{'timeouts':>9}{'fbk':>4}"
    )
    print(header)
    print("-" * len(header))
    failed = 0
    out_records = []
    for sc in scenarios:
        record = run_scenario(sc, cfg, args.seed, args.pace)

        ok, problems = _verdict(record)
        record["passed"] = ok
        record["problems"] = problems
        out_records.append(record)
        if not ok:
            failed += 1
        print(
            f"{sc.name:<32}{record['steps']:>6}{'Y' if record['finished'] else 'N':>4}"
            f"{record['goal_error']:>9.3f}{record['lateral_rms']:>8.3f}{record['lateral_p95']:>8.3f}"
            f"{record['max_setpoint_jump']:>7.3f}{record['min_hard_margin']:>8.3f}"
            f"{record['solve_p50']:>7.2f}{record['solve_p95']:>7.2f}{record['step_p50']:>8.2f}"
            f"{record['timeouts']:>9}{record['fallbacks']:>4} {'!' if not ok else ''}{(' ' + problems) if args.verbose and problems else ''}"
        )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    traces = {r["scenario"]: r.pop("trace") for r in out_records}
    out.with_suffix(".trace.json").write_text(json.dumps(traces, allow_nan=False), encoding="utf-8")
    for r in out_records:
        for key, value in r.items():
            if isinstance(value, float) and not math.isfinite(value):
                r[key] = None
    out.write_text(json.dumps({"suite": args.suite, "seed": args.seed, "records": out_records}, indent=2), encoding="utf-8")
    print("-" * len(header))
    print(f"wrote {out}")
    if failed:
        print(f"FAILED {failed} scenario(s)")
        return 1
    print("all scenarios passed their hard checks")
    return 0


if __name__ == "__main__":
    sys.exit(main())
