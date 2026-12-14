"""Replay a plan through the MPCC controller and report what the tracking did.

The replay is the deterministic counterpart of a real-time session: the same lag model,
the same controller, the same corridor, but the clock is the step index. Replanning is a
callback the caller supplies, so a replay can stay a pure function of its plan.
"""

from __future__ import annotations

import csv
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from ..mpcc import Command, ControlRequest, MPCCController, Polyline
from .bridge import (CONSTRAINT_MARGIN_DEFAULT, DEFAULT_HORIZON, DEFAULT_SPEED,
                     LIVE_RATE_HZ, REPLAN_INTERVAL_DEFAULT, ControlFault,
                     PlanCandidate, advance, controller_config, contour_error,
                     jsonable, step, switch_overlay, update_request)

Replanner = Callable[[np.ndarray, np.ndarray], PlanCandidate]
"""A callback that plans from a start position to a goal, in metres."""

MAX_TICKS = 6000
"""Hard step cap, so a plan the controller never finishes cannot loop forever."""


@dataclass
class ReplayResult:
    """Everything a replay produced: frames, swaps, and the summary metrics."""

    rate_hz: float
    dt: float
    speed: float
    path_length_m: float
    margin_m: float
    trail: List[List[float]]
    swaps: List[Dict[str, Any]]
    regions: Optional[Any]
    steps: List[Dict[str, Any]]
    summary: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return jsonable({"rate_hz": self.rate_hz, "dt": self.dt, "speed": self.speed,
                         "path_length_m": self.path_length_m, "margin_m": self.margin_m,
                         "trail": self.trail, "swaps": self.swaps,
                         "regions": self.regions, "steps": self.steps,
                         "summary": self.summary})

    def save(self, directory: str | Path) -> List[Path]:
        """Write the trail, the frames and the summary as CSV and JSON."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        written = []
        trail_path = directory / "trail.csv"
        with trail_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["x_m", "y_m"])
            writer.writerows(self.trail)
        written.append(trail_path)
        steps_path = directory / "steps.csv"
        with steps_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["x_m", "y_m", "vx_mps", "vy_mps", "s_m",
                             "contour_m", "clearance_m", "inside_corridor", "mode"])
            for frame in self.steps:
                writer.writerow([*frame["p"], *frame["v"], frame["s"], frame["e"],
                                 frame["c"], frame["on"], frame["mode"]])
        written.append(steps_path)
        summary_path = directory / "track.json"
        summary_path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False),
                                encoding="utf-8")
        written.append(summary_path)
        return written


def replay_plan(plan: Dict[str, Any], *, speed: Optional[float] = None,
                accel_max: Optional[float] = None, horizon: Optional[int] = None,
                margin: Optional[float] = None, replan_every: Optional[float] = None,
                replan_goal: Optional[np.ndarray] = None,
                replanner: Optional[Replanner] = None,
                rate_hz: float = LIVE_RATE_HZ,
                max_ticks: int = MAX_TICKS) -> ReplayResult:
    """Track a plan with the MPCC controller and return every frame it produced.

    `replanner` is called with the current position and the goal every `replan_every`
    seconds while a replan is affordable; its candidate replaces the tracked path only
    when it reports no wall hits. Without a replanner the replay tracks one path.
    """
    trajectory = np.asarray(plan["trajectory_m"], dtype=np.float64)
    constraint_margin = float(CONSTRAINT_MARGIN_DEFAULT if margin is None else margin)
    cruise = float(DEFAULT_SPEED if speed is None else speed)
    config = controller_config(cruise, DEFAULT_HORIZON if horizon is None else horizon,
                               accel_max, rate_hz=rate_hz)
    update = update_request(plan, constraint_margin, 0)
    goal_m = (np.asarray(replan_goal, dtype=np.float64) if replan_goal is not None
              else trajectory[-1].copy())
    replan_interval = float(REPLAN_INTERVAL_DEFAULT if replan_every is None else replan_every)
    path = Polyline(trajectory)
    controller = MPCCController(config)

    position = trajectory[0].copy()
    velocity = np.zeros(2)
    progress = 0.0
    yaw = 0.0
    steps: List[Dict[str, Any]] = []
    trail = [position.round(4).tolist()]
    contours: List[float] = []
    solves: List[float] = []
    clearances: List[float] = []
    corridor_used: List[bool] = []
    holding = False
    failed_steps = 0
    pending = None
    stopping = False
    replan_requests = set()
    next_replan = replan_interval
    swaps: List[Dict[str, Any]] = []
    jumps: List[float] = []
    warnings: List[str] = []
    latest_regions = None
    pending_payload: Dict[str, Any] = {}
    previous_command = None
    result = None
    for index in range(int(max_ticks)):
        swapped = 0
        if (not stopping and replan_interval > 0.0 and replanner is not None
                and index * config.dt >= next_replan and index > 5
                and path.length - progress > 0.6):
            next_replan = index * config.dt + replan_interval
            try:
                candidate = replanner(position.copy(), goal_m.copy())
            except Exception as exc:
                warnings.append("重规划失败：%s" % exc)
            else:
                warnings.extend(candidate.warnings)
                if candidate.wall_hits > 0:
                    warnings.append("重规划结果穿墙 %d 点，继续跟旧路径" % candidate.wall_hits)
                else:
                    update = update_request(candidate.to_plan(), constraint_margin, index)
                    pending_payload = candidate.payload
        request = update or ControlRequest(Command.HOVER if holding else Command.CONTINUE)
        started = time.perf_counter()
        result = step(controller, position, velocity, yaw, request)
        solves.append(time.perf_counter() - started)
        debug = result.debug
        stopping = debug.mode == "BRAKING"
        attempt = update
        if update is not None:
            update = None
            if not result.success and debug.pending_path_id == attempt.trajectory_id:
                # The controller brakes, stops and retries the trajectory once (5.1).
                pending, attempt = attempt, None
                warnings.append(f"换路未接入，先沿旧轨迹停稳 {result.reason}")
            elif not result.success:
                attempt = None
                if not index:
                    raise ControlFault(f"MPCC 拒绝初始路径 {result.reason} {debug.detail}")
                warnings.append(f"换路被拒绝 {result.reason}")
        if pending is not None and result.success and debug.active_path_id == pending.trajectory_id:
            attempt, pending = pending, None
        if attempt is not None and index:
            path = Polyline(attempt.trajectory)
            holding = False
            swapped = 1
            latest_regions = pending_payload.get("regions")
            swaps.append({"step": index, "p": position.round(4).tolist(),
                          "s": round(debug.measured_progress, 4),
                          "points": len(attempt.trajectory)})
        if (result.replan_request is not None
                and result.replan_request.request_id not in replan_requests):
            replan_requests.add(result.replan_request.request_id)
            warnings.append(f"控制器停稳后请求重新规划 {result.replan_request.reason}")
        progress = debug.measured_progress
        error = contour_error(path, position, progress)
        contours.append(error)
        position, velocity, yaw = advance(position, velocity, yaw, result, config)
        trail.append(position.round(4).tolist())
        clearance = debug.min_corridor_margin
        clearances.append(clearance)
        corridor_used.append(bool(debug.geometry_verified))
        command = result.velocity[:2]
        if swapped and previous_command is not None:
            jumps.append(float(np.linalg.norm(command - previous_command)))
        previous_command = command
        steps.append({"p": trail[-1], "v": command.round(4).tolist(),
                      "s": round(progress, 4), "e": round(error, 4),
                      "c": round(clearance, 4), "on": debug.geometry_verified,
                      "w": swapped, "reason": result.reason,
                      "stopping": stopping, "retried": debug.retried_from_stop,
                      "mode": debug.mode, "hold": debug.hold_reason,
                      "switch": switch_overlay(debug),
                      "pred": debug.predicted_positions[
                          :, ::1 if debug.mode != "TRACKING" else 2].T.round(4).tolist()})
        if stopping:
            continue
        busy = debug.mode == "REPLANNING"
        failed_steps = 0 if result.success or busy else failed_steps + 1
        if failed_steps >= config.goal_confirm_steps and np.linalg.norm(velocity) < 0.01:
            warnings.append(f"无法继续跟踪 {result.reason} {debug.detail}")
            break
        if result.finished or (busy and np.linalg.norm(velocity) < 0.01):
            break
    if result is None:
        raise ControlFault("replay ran no step")
    contour_trace = np.asarray(contours)
    clearance_trace = np.asarray(clearances if clearances else [np.inf])
    payload = jsonable({
        "rate_hz": rate_hz, "dt": config.dt, "speed": cruise,
        "path_length_m": round(path.length, 3),
        "margin_m": round(constraint_margin, 4),
        "trail": trail, "swaps": swaps, "regions": latest_regions, "steps": steps,
        "summary": {"finished": result.finished, "reason": result.reason,
                    "contour_rms_m": round(float(np.sqrt(np.mean(contour_trace ** 2))), 4),
                    "contour_max_m": round(float(np.max(np.abs(contour_trace))), 4),
                    "flight_time_s": round(len(steps) * config.dt, 2),
                    "clear_min_m": round(float(clearance_trace.min()), 4),
                    "violation_steps": int(
                        (clearance_trace < -config.residual_tol).sum()),
                    "constraint_off_fraction": round(
                        float(1.0 - np.mean(corridor_used)) if corridor_used else 0.0, 4),
                    "replans": len(swaps),
                    "replan_requests": len(replan_requests),
                    "modes": sorted({frame["mode"] for frame in steps}),
                    "swap_jump_max_mps": round(float(max(jumps)), 4) if jumps else 0.0,
                    "replan_warnings": warnings,
                    "corridor_active_fraction": round(
                        float(np.mean(corridor_used)) if corridor_used else 0.0, 4),
                    "solve_ms_mean": round(1000.0 * float(np.mean(solves)), 3)}})
    return ReplayResult(rate_hz=payload["rate_hz"], dt=payload["dt"],
                        speed=payload["speed"], path_length_m=payload["path_length_m"],
                        margin_m=payload["margin_m"], trail=payload["trail"],
                        swaps=payload["swaps"], regions=payload["regions"],
                        steps=payload["steps"], summary=payload["summary"])
