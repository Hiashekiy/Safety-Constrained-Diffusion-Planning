"""The closed-loop and replay seams, with a stand-in planner and no checkpoints."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from uuid import uuid4
from types import SimpleNamespace

import numpy as np
import pytest

from gauge_planner.closed_loop import GaugeRealtimeSession, run_closed_loop
pytest.importorskip("hpipm_python")
from gauge_planner.control import load_plan, replay_plan


def _straight_plan(length_m: float = 4.0, step_m: float = 0.1):
    """A straight path along +x with one unit-square region per point."""
    xs = np.arange(0.0, length_m + 1e-9, step_m)
    trajectory = np.stack([xs, np.zeros_like(xs)], axis=1)
    regions = [SimpleNamespace(A=np.array([[1.0, 0.0], [-1.0, 0.0],
                                         [0.0, 1.0], [0.0, -1.0]]),
                               bias=np.array([float(x) + 0.5, 0.5 - float(x), 1.0, 1.0]))
               for x in xs]
    corridor = SimpleNamespace(regions=regions)
    metrics = {"wall_hits": 0, "inside_fraction": 1.0, "length_m": float(length_m)}
    return SimpleNamespace(trajectory_m=trajectory, corridor=corridor, metrics=metrics)


class _FakePlanner:
    """Stands in for `GaugePlanner`: the same plan from wherever it is asked."""

    def __init__(self, length_m: float = 4.0) -> None:
        self.length_m = float(length_m)
        self.calls = 0

    def plan(self, occupancy, start_m, goal_m):
        self.calls += 1
        return _straight_plan(self.length_m)


def test_closed_loop_drives_the_controller_to_the_goal():
    planner = _FakePlanner()
    session = GaugeRealtimeSession(planner, None, speed=1.0, margin=0.05,
                                   horizon=20, rate_hz=20.0)
    session.start([0.0, 0.0], [4.0, 0.0])
    try:
        recording = run_closed_loop(session, max_seconds=30.0, poll_s=0.02)
    finally:
        session.stop()
    assert planner.calls == 1
    assert recording["ticks"] > 0
    assert recording["trail_length_m"] > 3.5
    assert recording["arrived"] is True
    assert recording["goal_distance_m"] <= 0.5


SCRATCH = Path(__file__).resolve().parents[1] / ".pytest-scratch"


@pytest.fixture()
def plan_dir():
    """Scratch space inside the package: the sandbox blocks writes to the system temp."""
    SCRATCH.mkdir(exist_ok=True)
    path = SCRATCH / f"plan-{uuid4().hex[:8]}"
    path.mkdir()          # mkdtemp would create a 0700 directory the sandbox refuses
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def test_saved_plan_round_trips_through_load_plan(plan_dir):
    plan = _straight_plan(1.0, 0.25)
    np.save(plan_dir / "trajectory.npy", plan.trajectory_m)
    regions = [{"index": index,
                "halfspaces": {"A": [[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]],
                               "bias": [float(region.bias[0]), float(region.bias[1]),
                                        1.0, 1.0]}}
               for index, region in enumerate(plan.corridor.regions)]
    (plan_dir / "corridor.json").write_text(json.dumps({"count": len(regions),
                                                        "regions": regions}),
                                            encoding="utf-8")
    loaded = load_plan(plan_dir)
    assert len(loaded["trajectory_m"]) == len(plan.trajectory_m)
    assert loaded["arc_length"][-1] == pytest.approx(1.0)
    result = replay_plan(loaded, speed=0.5, margin=0.02)
    assert result.summary["finished"] is True
    assert result.summary["violation_steps"] == 0


def test_load_plan_refuses_a_corridor_of_the_wrong_length(plan_dir):
    np.save(plan_dir / "trajectory.npy", np.zeros((3, 2)))
    (plan_dir / "corridor.json").write_text(json.dumps({"regions": [
        {"halfspaces": {"A": [[1.0, 0.0]], "bias": [1.0]}}]}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_plan(plan_dir)
