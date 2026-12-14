"""A closed-loop run: the controller ticks while a planner worker replans on demand.

Nothing is precomputed. A control thread advances a simulated vehicle with the same
first-order velocity lag a replay uses, and a planner worker regenerates the path from
the current position whenever a goal arrives. The client polls `snapshot` instead of
receiving a recording, which is what makes the same class usable behind HTTP, a GUI or
a test loop.

A subclass supplies the planner through `plan(start_m, goal_m)`; everything else, from
the switch-brake bookkeeping to the stall recovery, is shared.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Dict, List, Optional

import numpy as np

from ..mpcc import Command, ControlRequest, MPCCController, Polyline, Reason
from .bridge import (LIVE_RATE_HZ, ControlFault, PlanCandidate, advance,
                     controller_config, contour_error, jsonable, step,
                     switch_overlay, update_request)


class RealtimeSession:
    """Base class of a closed-loop session; subclasses implement `plan`."""

    min_inside_fraction = 0.9
    """A replan whose points sit inside the free cells less than this is refused."""
    max_goal_miss_m = 1.0
    """A replan whose last point stops further than this from the goal is refused."""
    log_limit = 12
    """How many replan records a session keeps for diagnostics."""
    snapshot_log_entries = 6
    """How many of those records one snapshot carries."""
    auto_replan_limit = 5
    """Automatic replans a session may start before it asks the caller instead."""
    auto_replan_interval_s = 2.0
    """Minimum wall-clock gap between two automatic replans, in seconds."""
    max_timeouts = 2
    """Controller timeouts retried without giving up, per running stretch."""
    controller_label = "mpcc.MPCCController"

    def __init__(self, speed: float, margin: float, horizon: int, *,
                 rate_hz: float = LIVE_RATE_HZ) -> None:
        self.speed = float(speed)
        self.margin = float(margin)
        self.horizon = int(horizon)
        self.dt = 1.0 / float(rate_hz)
        self._candidate = None
        self._deferred = None
        self._stopping = False
        self._path = None
        self._holding = False
        self._generation = 0
        self._reason = None
        self._switch = None
        self._mode = "TRACKING"
        self._hold_reason = None
        self._pending = None
        self._replan_request = None
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._planner: Optional[threading.Thread] = None
        self._controller: Optional[MPCCController] = None
        self._config = None
        self._position = np.zeros(2)
        self._velocity = np.zeros(2)
        self._progress = 0.0
        self._path_length = 0.0
        self._yaw = 0.0
        self._goal_m: Optional[np.ndarray] = None
        self._pending_goal: Optional[np.ndarray] = None
        self._trail: List[List[float]] = []
        self._prediction: List[List[float]] = []
        self._regions = None
        self._regions_version = 0
        self._replans = 0
        self._swaps: List[Dict[str, Any]] = []
        self._contours: List[float] = []
        self._ticks = 0
        self._status = "空闲"
        self._log: List[Dict[str, Any]] = []
        self._auto_replans = 0
        self._last_auto_replan = 0.0
        self._stall_cycles = 0
        self._timeouts = 0

    # -- planner seam --------------------------------------------------------

    def plan(self, start_m: np.ndarray, goal_m: np.ndarray) -> PlanCandidate:
        """Plan from the current position to the goal; implemented by the subclass."""
        raise NotImplementedError

    def _reject_reasons(self, candidate: PlanCandidate, goal_m) -> List[str]:
        """Why a fresh candidate must not replace the tracked path, if it must not."""
        reasons: List[str] = []
        if candidate.wall_hits:
            reasons.append("压墙 %d 点" % candidate.wall_hits)
        inside = candidate.inside_fraction
        if inside is not None and float(inside) < self.min_inside_fraction:
            reasons.append("区内比例 %.2f" % float(inside))
        end = candidate.end_m
        if end is None:
            reasons.append("没有轨迹")
        else:
            miss = float(np.linalg.norm(np.asarray(end, dtype=np.float64) - goal_m))
            if miss > self.max_goal_miss_m:
                reasons.append("终点距目标 %.2f m" % miss)
        return reasons

    # -- lifecycle -----------------------------------------------------------

    def start(self, start_m, goal_m) -> None:
        self._prepare()
        with self._lock:
            self._position = np.asarray(start_m, dtype=np.float64).reshape(2)
            self._auto_replans = 0
            self._goal_m = np.asarray(goal_m, dtype=np.float64).reshape(2)
            self._velocity = np.zeros(2)
            self._progress = 0.0
            self._trail = [self._position.round(4).tolist()]
            self._status = "规划中"
            self._queue_plan()
        self._thread = threading.Thread(target=self._loop, name="control", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        with self._lock:
            self._status = "已停止"

    def running(self) -> bool:
        return (self._thread is not None and self._thread.is_alive()
                and not self._stop.is_set())

    def set_speed(self, speed: float) -> None:
        """Change the cruise speed of a running session without stopping it."""
        speed = float(speed)
        if not np.isfinite(speed) or speed <= 0.0:
            raise ValueError("speed must be positive")
        with self._lock:
            self._controller.set_cruise_speed(speed)
            self.speed = speed
            self._config = self._controller.cfg

    def request_goal(self, goal_m) -> None:
        with self._lock:
            if self._stopping:
                # Hold until the newest planner output arrives, cancelling a stale retry.
                self._deferred = None
                self._stopping = False
                self._holding = True
            self._auto_replans = 0
            self._last_auto_replan = 0.0
            self._stall_cycles = 0
            self._goal_m = np.asarray(goal_m, dtype=np.float64).reshape(2)
            self._status = "规划中"
            self._queue_plan()

    def _prepare(self) -> None:
        if not np.isfinite(self.margin) or self.margin < 0:
            raise ValueError("margin must be non-negative")
        self._config = controller_config(self.speed, self.horizon)
        self._controller = MPCCController(self._config)

    def _queue_plan(self) -> None:
        with self._lock:
            if self._goal_m is None or self._stop.is_set():
                return
            self._generation += 1
            self._candidate = None
            self._pending_goal = self._goal_m.copy()
            if self._planner is None:
                self._planner = threading.Thread(target=self._plan_worker,
                                                 name="planner", daemon=True)
                self._planner.start()

    def _plan_worker(self) -> None:
        while not self._stop.is_set():
            with self._lock:
                goal = self._pending_goal
                start = self._position.copy()
                self._pending_goal = None
                generation = self._generation
                if goal is None:
                    self._planner = None
                    return
            try:
                candidate = self.plan(start, goal)
            except Exception as exc:
                with self._lock:
                    if generation == self._generation:
                        self._status = "重规划失败：%s" % exc
                continue
            reasons = self._reject_reasons(candidate, goal)
            if reasons:
                reason = "，".join(reasons)
                self._record(start, goal, candidate, adopted=False, reason=reason)
                with self._lock:
                    if generation == self._generation:
                        self._status = "重规划结果不可用（%s），保持当前路径" % reason
                continue
            try:
                update = update_request(candidate.to_plan(), self.margin, generation)
            except (KeyError, ValueError, TypeError) as exc:
                self._record(start, goal, candidate, False, str(exc))
                with self._lock:
                    if generation == self._generation:
                        self._status = f"走廊无效 {exc}"
                continue
            with self._lock:
                if generation == self._generation and not self._stop.is_set():
                    self._candidate = (update, candidate, start, goal)

    # -- control thread ------------------------------------------------------

    def _record(self, start_m, goal_m, candidate: Optional[PlanCandidate], adopted: bool,
                reason: str = "") -> None:
        """Keep what each replan asked for and returned, so a stall can be explained."""
        entry: Dict[str, Any] = {
            "start_m": np.round(np.asarray(start_m, dtype=np.float64), 2).tolist(),
            "goal_m": np.round(np.asarray(goal_m, dtype=np.float64), 2).tolist(),
            "path_m": None, "end_m": None, "goal_miss_m": None, "warnings": [],
            "adopted": bool(adopted), "reason": reason,
        }
        if candidate is not None:
            end = candidate.end_m
            entry["path_m"] = (round(float(candidate.arc_length[-1]), 2)
                              if len(candidate.arc_length) else None)
            entry["end_m"] = (None if end is None
                              else [round(float(end[0]), 2), round(float(end[1]), 2)])
            entry["goal_miss_m"] = (None if end is None else round(float(np.linalg.norm(
                np.asarray(end, dtype=np.float64) - np.asarray(goal_m, dtype=np.float64))), 2))
            entry["warnings"] = list(candidate.warnings)
        with self._lock:
            self._log.append(entry)
            self._log = self._log[-self.log_limit:]

    def _tick(self):
        """Called under the session lock. Only this thread advances the controller."""
        candidate, self._candidate = self._candidate, None
        if candidate is None and self._path is None and not self._holding:
            return
        start = goal = None
        planned = None
        if candidate is not None:
            self._deferred = None
            request, planned, start, goal = candidate
        else:
            request = ControlRequest(Command.HOVER if self._holding else Command.CONTINUE)
        try:
            result = step(self._controller, self._position, self._velocity, self._yaw,
                          request)
        except RuntimeError as exc:
            if candidate is not None:
                self._record(start, goal, planned, False, str(exc))
            self._prediction = []
            self._switch = None
            self._reason = self._controller.last_debug.reason
            # Only retry a plain tracking tick. Never replay a path switch
            # or integrate an invalid command into the simulated state.
            if (self._reason == Reason.TIMEOUT and candidate is None
                    and self._mode == "TRACKING" and self._pending is None
                    and not self._holding and self._timeouts < self.max_timeouts):
                self._timeouts += 1
                self._status = (f"控制超时，暂停仿真并重试"
                                f"（{self._timeouts}/{self.max_timeouts}）")
                return
            raise
        self._timeouts = 0
        debug = result.debug
        self._reason = result.reason
        self._mode, self._hold_reason = result.mode, debug.hold_reason
        self._switch = switch_overlay(debug)
        self._stopping = debug.mode == "BRAKING"
        if candidate is not None and not result.success:
            if debug.pending_path_id == request.trajectory_id:
                # The controller owns this switch now: it brakes, stops, retries once.
                self._pending = candidate
            self._record(start, goal, planned, False,
                         f"{result.reason} {debug.detail}".strip())
        if (self._pending is not None and result.success
                and debug.active_path_id == self._pending[0].trajectory_id):
            update, planned, start, goal = self._pending
            self._pending = None
            self._adopt(update, planned, debug)
            self._record(start, goal, planned, True, "停稳后接入")
        elif candidate is not None and result.success:
            update = candidate[0]
            self._adopt(update, planned, debug)
            self._record(start, goal, planned, True, "")
        if result.replan_request is not None:
            self._ask_replan(result.replan_request)
        self._status = self._status_text(result, debug)
        fallback = (candidate is None and not result.success and result.mode == "TRACKING"
                    and debug.fallback in ("brake", "rollout") and not result.finished
                    and self._pending is None and not self._holding)
        stopped = np.linalg.norm(self._velocity) <= self._config.stop_speed_threshold
        self._stall_cycles = self._stall_cycles + 1 if fallback and stopped else 0
        if self._stall_cycles >= self._config.stop_confirm_cycles:
            if self._maybe_auto_replan():
                self._record(self._position, self._goal_m, None, False,
                             f"跟踪停滞，重新规划 {self._status}")
            if self._planner is not None:
                action = "正在重新规划"
            elif self._auto_replans >= self.auto_replan_limit:
                action = "自动重规划已达上限，请重新选点"
            else:
                action = "等待重规划"
            self._status = f"跟踪停滞，{action} · {self._status}"
        if self._path is not None:
            self._progress = debug.measured_progress
            self._contours.append(contour_error(self._path, self._position, self._progress))
        stride = 1 if debug.mode != "TRACKING" else 2
        self._prediction = debug.predicted_positions[:, ::stride].T.round(4).tolist()
        self._position, self._velocity, self._yaw = advance(
            self._position, self._velocity, self._yaw, result, self._config)
        self._trail.append(self._position.round(4).tolist())
        self._ticks += 1

    def _adopt(self, update, planned: Optional[PlanCandidate], debug) -> None:
        """Take the accepted trajectory as the one the session follows."""
        self._path = Polyline(update.trajectory)
        self._path_length = self._path.length
        self._regions = None if planned is None else planned.payload.get("regions")
        self._regions_version += 1
        self._replans += 1
        self._holding = False
        self._swaps.append({"step": self._ticks,
                            "p": self._position.round(4).tolist(),
                            "s": round(debug.measured_progress, 4)})

    def _ask_replan(self, event) -> None:
        """The controller stopped and asks for a new trajectory from rest (section 6)."""
        if event.request_id == self._replan_request:
            return
        self._replan_request = event.request_id
        self._pending = None
        self._record(event.current_position, self._goal_m, None, False,
                     f"控制器请求重新规划 {event.reason}")
        self._queue_plan()

    def _status_text(self, result, debug) -> str:
        if result.mode == "BRAKING":
            need = debug.estimated_stopping_distance
            left = debug.remaining_old_path_length
            if need is not None and left is not None:
                return f"沿旧轨迹制动，还需 {need:.2f} m，旧轨迹剩 {left:.2f} m"
            return "沿旧轨迹制动"
        if result.mode == "REPLANNING" or debug.hold_reason == "WAIT_REPLAN":
            return "已停稳，等待重新规划"
        if debug.hold_reason == "SWITCH_STOPPED":
            cause = debug.direct_reject_reason or ""
            return f"已停稳，重试接入 {cause}".strip()
        if debug.hold_reason == "BRAKE_INFEASIBLE":
            return "制动不可行，旧走廊内悬停"
        if debug.hold_reason == "USER_HOVER":
            return "手动悬停"
        if debug.hold_reason == "GOAL_FINISHED":
            miss = (None if self._goal_m is None
                    else float(np.linalg.norm(self._position - self._goal_m)))
            if miss is not None and miss > 0.5:
                self._maybe_auto_replan()
                return f"路径已走完，距目标 {miss:.2f} m"
            return "已到达目标"
        if result.success:
            return "跟踪中"
        return f"{result.reason} {debug.detail}".strip()

    def _maybe_auto_replan(self) -> bool:
        """Ask for a fresh plan when tracking stalls or ends short of the goal.

        Rate limited so a planner that keeps answering with a short path cannot spin.
        """
        now = time.perf_counter()
        with self._lock:
            if (self._planner is not None or self._candidate is not None
                    or self._goal_m is None or self._stop.is_set()
                    or now - self._last_auto_replan < self.auto_replan_interval_s
                    or self._auto_replans >= self.auto_replan_limit):
                return False
            self._last_auto_replan = now
            self._auto_replans += 1
            self._queue_plan()
            return True

    def _set_status(self, text: str) -> None:
        with self._lock:
            self._status = text

    def _loop(self) -> None:
        while not self._stop.is_set():
            started = time.perf_counter()
            try:
                with self._lock:
                    self._tick()
            except Exception as exc:
                self._set_status("控制求解失败：%s" % exc)
                self._stop.set()
                break
            elapsed = time.perf_counter() - started
            time.sleep(max(0.0, self.dt - elapsed))

    def snapshot(self, since: int = 0, regions_since: int = -1) -> Dict[str, Any]:
        """Everything a client needs to draw the current state, from `since` on."""
        with self._lock:
            trail = self._trail[int(since):] if since >= 0 else []
            contours = np.asarray(self._contours if self._contours else [0.0])
            payload = {
                "running": self.running(),
                "stopping_for_update": self._stopping,
                "mode": self._mode, "hold_reason": self._hold_reason,
                "switch": self._switch,
                "controller": self.controller_label, "reason": self._reason,
                "status": self._status,
                "dt": self.dt,
                "speed": self.speed,
                "cruise_speed": self.speed,
                "margin_m": self.margin,
                "goal_m": None if self._goal_m is None else self._goal_m.round(3).tolist(),
                "position": self._position.round(4).tolist(),
                "velocity": self._velocity.round(3).tolist(),
                "prediction": self._prediction,
                "trail": trail,
                "trail_total": len(self._trail),
                "progress": round(float(self._progress), 3),
                "replans": self._replans,
                "swaps": self._swaps,
                "regions_version": self._regions_version,
                "goal_distance_m": (None if self._goal_m is None else round(
                    float(np.linalg.norm(self._position - self._goal_m)), 2)),
                "path_remaining_m": round(max(self._path_length - self._progress, 0.0), 2),
                "log": self._log[-self.snapshot_log_entries:],
                "metrics": {"contour_rms_m": round(float(np.sqrt(np.mean(contours ** 2))), 3),
                            "ticks": self._ticks},
            }
            if regions_since != self._regions_version and self._regions is not None:
                payload["regions"] = self._regions
        return jsonable(payload)