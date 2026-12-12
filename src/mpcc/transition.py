"""Local old-to-new corridor handover. All faces are already inset."""
from dataclasses import dataclass, replace

import numpy as np

from .path import NormalizedCorridor, RegionPlan, plan_regions
from .solver import JoinTarget
from .types import Reason


@dataclass
class Transition:
    source: object
    goal: JoinTarget
    join_s: float
    tube: NormalizedCorridor
    intervals: tuple
    old_count: int
    direct_failure: str

    def chain(self):
        ids = self.intervals
        stages = [(ids[0],)]
        for a, b in zip(ids, ids[1:]):
            stages.append((a,) if a == b else (a, b))
        stages.append((ids[-1],))
        return RegionPlan(True, Reason.OK, interval_regions=ids, stage_regions=tuple(stages))

    def shifted(self):
        if len(self.intervals) == 1:
            return None
        return replace(self, intervals=self.intervals[1:], old_count=max(0, self.old_count - 1))


def _overlap(a, b, seed):
    """Conservative feasibility witness. The QP enforces both sets at the switch."""
    point = seed.copy()
    faces = np.vstack((a.A, b.A))
    bias = np.r_[a.bias, b.bias]
    for _ in range(20):
        residual = faces @ point - bias
        i = residual.argmax()
        if residual[i] <= 1e-9:
            return True
        point -= residual[i] * faces[i]
    return False


def prepare_transition(old, new, m, cfg, reason):
    """Pick a local departure cell and an ordered chain to a forward join.

    Prefer one old cell. An ordered prefix can also reach a later overlap.
    Never construct a convex hull across tubes or expand their faces.
    """
    if cfg.horizon < 10:
        return None
    projection = old.path.project(m.position, old.observed, cfg.project_ahead_m,
                                  cfg.project_back_m, m.velocity,
                                  cfg.projection_tie_m, cfg.projection_branch_gap_m)
    if projection.ambiguous:
        return None
    station = old.tube.station_index(projection.s)
    radius = cfg.region_search_stations
    local = old.tube.station_regions[max(0, station-radius):station+radius+1]
    cells = [i for group in local for i in group
             if old.tube.regions[i].clearance(m.position) >= 0]
    if not cells:
        return None
    speed = np.linalg.norm(m.velocity)
    # A step in the command decays by alpha before the next sample. The
    # resulting sustainable braking slope is lower than the instantaneous cap.
    decel = min(cfg.r_max, cfg.a_max * cfg.d / cfg.dt) * np.cos(np.pi / cfg.polygon_facets)
    stop = m.position + m.velocity * (cfg.tau + .5 * speed / decel)
    cells.sort(key=lambda i: old.tube.regions[i].clearance(stop), reverse=True)
    # At higher speed the stop-and-return manoeuvre may need more time than
    # the ordinary tracking horizon. Extend only the departure segment.
    start = new.path.pose(new.observed)[0]
    brake_time = speed / decel + cfg.tau
    return_time = 2 * np.sqrt(np.linalg.norm(stop - start) / decel)
    nominal = min(cfg.horizon, cfg.transition_max_steps)
    base = min(nominal - 5, max(5, round(.4 * nominal)))
    split = min(cfg.transition_max_steps - (nominal - base),
                max(base, int(np.ceil((brake_time + return_time) / cfg.dt))))
    tail = cfg.replace(horizon=nominal - base)
    reach = min(cfg.transition_lookahead_m, tail.horizon * cfg.dt * cfg.v_cruise * .7,
                new.path.length - new.observed)
    for scale in (1., .66, .33):
        arc = np.linspace(new.observed, new.observed + scale * reach, tail.horizon + 1)
        points = np.array([new.path.pose(s)[0] for s in arc])
        chain = plan_regions(new.tube, start, points, arc, tail, False)
        if not chain.ok:
            continue
        first = new.tube.regions[chain.interval_regions[0]]
        last = new.tube.regions[chain.interval_regions[-1]]
        if last.clearance(points[-1]) < 0:
            continue
        departure = next((i for i in cells if _overlap(old.tube.regions[i], first, start)), None)
        if departure is not None and old.tube.regions[departure].clearance(stop) >= 0:
            prefix = (departure,) * split
        else:
            # The stop or entry can lie beyond the current cell. Sample the
            # old branch locally, biased towards braking as the handoff nears.
            reach_old = max(cfg.project_ahead_m, speed * split * cfg.dt)
            end = max(old.path.project(p, projection.s, reach_old, 0.).s for p in (stop, start))
            f = np.linspace(0., 1., split + 1)
            old_arc = projection.s + (end - projection.s) * (2*f - f*f)
            old_points = np.array([old.path.pose(s)[0] for s in old_arc])
            old_chain = plan_regions(old.tube, m.position, old_points, old_arc,
                                     cfg.replace(horizon=split), False)
            if old_chain.ok and _overlap(old.tube.regions[old_chain.interval_regions[-1]], first, start):
                prefix = old_chain.interval_regions
            elif departure is not None:
                prefix = (departure,) * split
            else:
                continue
        # Keep the two index spaces separate; only QP assembly uses combined IDs.
        offset = len(new.tube.regions)
        tube = replace(new.tube, regions=new.tube.regions + old.tube.regions)
        combined = tuple(offset + i for i in prefix) + chain.interval_regions
        goal = JoinTarget(points[-1], new.path.tangent(arc[-1]), float(np.interp(arc[-1], *new.profile)))
        return Transition(old, goal, float(arc[-1]), tube, combined,
                          split, reason)
    return None
