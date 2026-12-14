"""A closed-loop session driven by the package's own diffusion planner.

`GaugeRealtimeSession` is the same session the browser panel runs, with the panel
replaced by `GaugePlanner`: every replan calls the diffusion sampler on the occupancy
grid it was given, converts the result into the frame the MPCC expects, and hands it to
the controller. `run_closed_loop` drives that session without a GUI or an HTTP client and
returns one recording, so a headless check can assert on the same fields the panel draws.
"""

from __future__ import annotations

import time
from typing import Any, Dict, Optional

import numpy as np

from .control import PlanCandidate, RealtimeSession
from .control.bridge import (CONSTRAINT_MARGIN_DEFAULT, DEFAULT_HORIZON, DEFAULT_SPEED,
                             LIVE_RATE_HZ, plan_from_result)


def candidate_from_result(result: Any, **extra: Any) -> PlanCandidate:
    """Wrap one `PlanResult` as a candidate the session can accept or refuse."""
    metrics = getattr(result, "metrics", None) or {}
    return PlanCandidate.from_plan(plan_from_result(result),
                                   wall_hits=int(metrics.get("wall_hits", 0)),
                                   inside_fraction=metrics.get("inside_fraction"),
                                   payload={"metrics": dict(metrics)}, **extra)


class GaugeRealtimeSession(RealtimeSession):
    """Closed loop over `GaugePlanner`: replans from the current position on demand."""

    def __init__(self, planner: Any, occupancy: Any, *, speed: float = DEFAULT_SPEED,
                 margin: float = CONSTRAINT_MARGIN_DEFAULT,
                 horizon: int = DEFAULT_HORIZON, rate_hz: float = LIVE_RATE_HZ,
                 goal_tolerance_m: float = 0.5) -> None:
        super().__init__(speed, margin, horizon, rate_hz=rate_hz)
        self.planner = planner
        self.occupancy = occupancy
        self.goal_tolerance_m = float(goal_tolerance_m)
        self.last_result = None

    def plan(self, start_m: np.ndarray, goal_m: np.ndarray) -> PlanCandidate:
        """One diffusion plan from the current position; raises `PlanError` when it fails."""
        result = self.planner.plan(self.occupancy, start_m, goal_m)
        self.last_result = result
        return candidate_from_result(result)

    def arrived(self) -> bool:
        """Whether the vehicle sits inside the goal tolerance of the goal it was given."""
        with self._lock:
            if self._goal_m is None:
                return False
            return bool(np.linalg.norm(self._position - self._goal_m)
                        <= self.goal_tolerance_m)


def run_closed_loop(session: RealtimeSession, *, max_seconds: float = 60.0,
                    poll_s: float = 0.05, stop_when_arrived: bool = True) -> Dict[str, Any]:
    """Poll a started session until it arrives, stops, or runs out of time.

    The session has to be started by the caller with `start(start_m, goal_m)`; this
    function only collects. Returning the last snapshot keeps the caller independent of
    how the loop was driven, which is what makes the headless run comparable with the
    panel.
    """
    started = time.perf_counter()
    last: Dict[str, Any] = {}
    while time.perf_counter() - started < float(max_seconds):
        last = session.snapshot()
        arrived = bool(stop_when_arrived and getattr(session, "arrived", lambda: False)())
        if arrived or not session.running():
            break
        time.sleep(float(poll_s))
    else:
        last = session.snapshot()
    elapsed = time.perf_counter() - started
    trail = last.get("trail") or []
    payload = {"seconds": round(elapsed, 3), "ticks": int(last.get("metrics", {})
                                                          .get("ticks", 0)),
               "arrived": bool(getattr(session, "arrived", lambda: False)()),
               "status": last.get("status"), "mode": last.get("mode"),
               "position": last.get("position"), "goal_m": last.get("goal_m"),
               "goal_distance_m": last.get("goal_distance_m"),
               "replans": last.get("replans"), "swaps": last.get("swaps") or [],
               "metrics": last.get("metrics") or {}, "log": last.get("log") or [],
               "trail": trail,
               "trail_length_m": (0.0 if len(trail) < 2 else round(float(np.sum(
                   np.linalg.norm(np.diff(np.asarray(trail, dtype=np.float64), axis=0),
                                  axis=1))), 3))}
    return payload


__all__ = ["GaugeRealtimeSession", "candidate_from_result", "run_closed_loop"]
