"""Panel-level integration with real HPIPM and deterministic planner outputs."""
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("hpipm_python")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import panel_server as panel
from mpcc import MPCCController


def plan(start=0., length=1.):
    region = dict(A=[[1, 0], [-1, 0], [0, 1], [0, -1]],
                  bias=[start+length+1, 1-start, 1, 1])
    return dict(trajectory_m=[[start, 0.], [start+length, 0.]],
                arc_length=[0., length], regions=[region, region])


def test_panel_speed_limit():
    cfg = panel.mpcc_config(10., 30)
    assert cfg.v_max == cfg.c_max == cfg.nu_max == cfg.v_cruise == 10.
    assert cfg.a_max == cfg.r_max == 4.
    session = panel.LiveSession(panel.PanelCore(), .4, .1, 30)
    session._prepare()
    session.set_speed(10.)
    assert session._controller.cfg.v_cruise == 10.
    with pytest.raises(ValueError):
        session.set_speed(10.1)


def test_live_adopts_each_candidate():
    session = panel.LiveSession(panel.PanelCore(), .4, .1, 30)
    session._prepare()
    controller = session._controller
    session._goal_m = np.array([12., 0.])
    for i, start in enumerate([0., .1]):
        session._candidate = (panel.plan_update(plan(start), .1, i),
                              {"regions": [i]}, [start, 0.], [start+1, 0.])
        session._tick()
        assert session._controller is controller
        assert session._regions_version == min(i+1, 2)
        assert session._pending is None
        snap = session.snapshot()
        assert snap["mode"] == "TRACKING" and snap["switch"] is None
        assert snap["status"] == "跟踪中"
    assert [entry["adopted"] for entry in session._log] == [True, True]


def test_replay():
    core = panel.PanelCore()
    core.last_plan = plan()
    result = core.track()
    assert result["summary"]["finished"]
    assert result["steps"][-1]["reason"] == "FINISHED"
    assert all(step["on"] for step in result["steps"])
    assert np.linalg.norm(np.array(result["trail"][-1]) - [1., 0.]) < .15


def test_live_braking_overlay_and_stop_adoption():
    from scripts.validate_mpcc_offline import _arc_points, _corridor
    session = panel.LiveSession(panel.PanelCore(), 2., .1, 30)
    session._prepare()
    session._position[:] = np.array([.8, 0.])
    session._velocity[:] = np.array([2., 0.])
    session._goal_m = np.array([2.2, 20.])
    straight = _arc_points([(0., 0.), (12., 0.)])
    first = panel.ControlRequest(panel.Command.UPDATE, straight, _corridor(straight, 3.), 1)
    session._candidate = (first, {"regions": [1]}, np.array([0., 0.]), np.array([12., 0.]))
    session._tick()
    assert session.snapshot()["mode"] == "TRACKING"
    turn = _arc_points([(2., 0.), (2., 6.)])
    second = panel.ControlRequest(panel.Command.UPDATE, turn, _corridor(turn, .55), 2)
    session._candidate = (second, {"regions": [2]}, turn[0], turn[-1])
    session._tick()
    snap = session.snapshot()
    assert snap["mode"] == "BRAKING" and snap["stopping_for_update"] is True
    assert snap["switch"] is not None and snap["switch"]["cause"]
    assert "沿旧轨迹制动" in snap["status"]
    assert session._pending is not None and snap["regions_version"] == 1
    for _ in range(60):
        session._tick()
        snap = session.snapshot()
        if session._pending is None:
            break
    assert session._pending is None
    assert snap["status"] == "跟踪中" and snap["switch"] is None
    assert snap["regions_version"] == 2
    assert any("停稳后接入" in entry["reason"] for entry in session._log)
    assert session._position[0] > 1.4