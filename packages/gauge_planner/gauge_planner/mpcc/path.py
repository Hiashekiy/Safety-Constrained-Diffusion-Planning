"""Polyline geometry, corridor normalisation and region assignment.

The module is solver agnostic.  It provides

* :class:`Polyline` -- arc-length parameterised piecewise linear path with
  windowed local projection and stable vertex tangents;
* :func:`normalise_corridor` -- validation and unit-normal rescaling of an
  ordered convex corridor;
* :func:`speed_profile` -- curvature limited cruise profile with a backward
  braking pass (section 4.4);
* :func:`plan_regions` -- the per interval region chain (section 5.2);
* :func:`interval_violation` -- the continuous time corridor check of one
  sampling interval (section 5.3).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .types import ControllerConfig, Corridor, Reason, Region, wrap_angle

_EPS = 1e-9
_BLEND_M = 0.05
_SWITCH_PENALTY = 0.5


class InvalidPlan(Exception):
    """Raised when a trajectory or corridor payload violates the contract."""

    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason
        self.detail = detail


# ---------------------------------------------------------------------------
# polyline
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Projection:
    s: float
    segment: int
    distance: float
    ambiguous: bool = False


class Polyline:
    """Piecewise linear path parameterised by arc length."""

    def __init__(self, points: Sequence, merge_tol: float = 1e-9) -> None:
        pts = np.array(points, dtype=float, copy=True)
        if pts.ndim != 2 or pts.shape[1] != 2:
            raise InvalidPlan(Reason.INVALID_PLAN, "trajectory must have shape (P, 2)")
        if pts.shape[0] < 2:
            raise InvalidPlan(Reason.INVALID_PLAN, "trajectory needs at least two points")
        if not np.all(np.isfinite(pts)):
            raise InvalidPlan(Reason.INVALID_PLAN, "trajectory contains non-finite values")
        kept = [pts[0]]
        for point in pts[1:]:
            if float(np.linalg.norm(point - kept[-1])) > merge_tol:
                kept.append(point)
        if len(kept) < 2:
            raise InvalidPlan(Reason.INVALID_PLAN, "trajectory has no positive length")
        self.points = np.asarray(kept)
        deltas = np.diff(self.points, axis=0)
        seg_len = np.linalg.norm(deltas, axis=1)
        if float(np.min(seg_len)) <= merge_tol:
            raise InvalidPlan(Reason.INVALID_PLAN, "duplicate vertices survived merging")
        self.seg_len = seg_len
        self.dirs = deltas / seg_len[:, None]
        self.straight = bool(np.allclose(self.dirs, self.dirs[0], atol=1e-10, rtol=0))
        self.cum = np.concatenate(([0.0], np.cumsum(seg_len)))
        self.length = float(self.cum[-1])
        if not math.isfinite(self.length) or self.length <= 0.0:
            raise InvalidPlan(Reason.INVALID_PLAN, "path length must be positive")

    # -- basic queries -------------------------------------------------------

    def _segment_index(self, s: float) -> int:
        idx = int(np.searchsorted(self.cum, s, side="right") - 1)
        return int(np.clip(idx, 0, self.seg_len.size - 1))

    def clamp_s(self, s: float) -> float:
        return float(min(max(s, 0.0), self.length))

    def pose(self, s: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(position, unit tangent, unit normal)`` at arc length ``s``."""

        s = self.clamp_s(s)
        i = self._segment_index(s)
        local = s - self.cum[i]
        position = self.points[i] + local * self.dirs[i]
        weight_prev = 0.0
        weight_next = 0.0
        if i > 0 and local < _BLEND_M:
            weight_prev = 0.5 * (1.0 - local / _BLEND_M)
        if i + 1 < self.seg_len.size:
            to_end = self.cum[i + 1] - s
            if to_end < _BLEND_M:
                weight_next = 0.5 * (1.0 - to_end / _BLEND_M)
        tangent = self.dirs[i].copy()
        if weight_prev or weight_next:
            blended = tangent.copy()
            if weight_prev:
                blended = blended + weight_prev * self.dirs[i - 1]
            if weight_next:
                blended = blended + weight_next * self.dirs[i + 1]
            norm = float(np.linalg.norm(blended))
            if norm > 1e-6:
                tangent = blended / norm
        normal = np.array([-tangent[1], tangent[0]])
        return position, tangent, normal

    def tangent(self, s: float) -> np.ndarray:
        return self.pose(s)[1]

    def curvature(self, s: float, window: float) -> float:
        """Finite difference curvature over ``window`` metres of arc."""

        half = 0.5 * max(float(window), _EPS)
        s0 = max(0.0, s - half)
        s1 = min(self.length, s + half)
        if s1 - s0 <= _EPS:
            return 0.0
        r0, t0, _ = self.pose(s0)
        r1, t1, _ = self.pose(s1)
        ds = float(np.linalg.norm(r1 - r0))
        if ds <= _EPS:
            return 0.0
        return wrap_angle(math.atan2(t1[1], t1[0]) - math.atan2(t0[1], t0[0])) / ds

    # -- projection ----------------------------------------------------------

    def project(
        self,
        point: np.ndarray,
        hint: float,
        ahead: float,
        back: float,
        travel_dir: Optional[np.ndarray] = None,
        tie_m: float = 0.05,
        branch_gap_m: float = 0.5,
    ) -> Projection:
        """Project ``point`` on the local window ``[hint - back, hint + ahead]``.

        The window is the only thing that prevents a self crossing path from
        snapping onto a far branch.  When several candidates are almost
        equidistant, arc continuity wins; a genuine branch ambiguity is
        reported instead of guessed.
        """

        p = np.asarray(point, dtype=float).reshape(2)
        s_lo = max(0.0, float(hint) - max(0.0, float(back)))
        s_hi = min(self.length, float(hint) + max(0.0, float(ahead)))
        if s_hi - s_lo < _EPS:
            s_lo = min(s_lo, self.length)
            s_hi = min(self.length, s_lo + _EPS)
        i0 = self._segment_index(s_lo)
        i1 = self._segment_index(s_hi) + 1
        seg = slice(i0, i1)
        delta = p - self.points[seg]
        dirs = self.dirs[seg]
        offset = np.einsum("ij,ij->i", delta, dirs).clip(0, self.seg_len[seg])
        arc = (self.cum[seg] + offset).clip(s_lo, s_hi)
        residual = delta - (arc - self.cum[seg])[:, None] * dirs
        dist = np.sqrt(np.einsum("ij,ij->i", residual, residual))
        indices = np.flatnonzero(dist <= dist.min() + max(0., tie_m))
        ties = [(dist[j], arc[j], i0 + j, dirs[j]) for j in indices]
        ambiguous = False
        if len(ties) > 1:
            s_span = max(item[1] for item in ties) - min(item[1] for item in ties)
            if s_span > branch_gap_m:
                if travel_dir is not None:
                    aligned = [
                        item
                        for item in ties
                        if float(np.dot(item[3], np.asarray(travel_dir, dtype=float))) > 0.0
                    ]
                    if aligned:
                        ties = aligned
                ties.sort(key=lambda item: (abs(item[1] - float(hint)), item[0]))
                best = ties[0]
                for item in ties:
                    if abs(item[1] - best[1]) <= branch_gap_m:
                        continue
                    if float(np.dot(item[3], best[3])) < 0.5:
                        ambiguous = True
                        break
            else:
                ties.sort(key=lambda item: (item[0], abs(item[1] - float(hint))))
                best = ties[0]
        else:
            best = ties[0]
        return Projection(
            s=float(best[1]),
            segment=int(best[2]),
            distance=float(best[0]),
            ambiguous=bool(ambiguous),
        )

    def nearest_global(self, point: np.ndarray) -> Tuple[float, float]:
        """Nearest arc length and distance over the whole polyline."""

        p = np.asarray(point, dtype=float).reshape(2)
        delta = p - self.points[:-1]
        t = np.clip(np.einsum("ij,ij->i", delta, self.dirs), 0, self.seg_len)
        dist = np.linalg.norm(delta - t[:, None] * self.dirs, axis=1)
        i = int(dist.argmin())
        return float(self.cum[i] + t[i]), float(dist[i])


# ---------------------------------------------------------------------------
# corridor
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class NormalizedRegion:
    """Unit-normal half spaces with the hard margin already subtracted."""

    A: np.ndarray
    bias: np.ndarray
    index: int

    @property
    def size(self) -> int:
        return int(self.A.shape[0])

    def clearance(self, point: np.ndarray) -> float:
        p = np.asarray(point, dtype=float).reshape(2)
        return float(np.min(self.bias - self.A @ p))


@dataclass(frozen=True, eq=False)
class NormalizedCorridor:
    regions: Tuple[NormalizedRegion, ...]
    stations: np.ndarray
    station_regions: Tuple[Tuple[int, ...], ...]
    region_arc: np.ndarray
    margin_m: float
    path_length: float

    @property
    def station_count(self) -> int:
        return int(self.stations.size)

    def station_index(self, s: float) -> int:
        idx = int(np.searchsorted(self.stations, s, side="right") - 1)
        return int(np.clip(idx, 0, self.station_count - 1))


def normalise_corridor(
    corridor: Any,
    path_length: float,
    endpoint_tol: float,
    margin_extra: float,
) -> NormalizedCorridor:
    """Validate a corridor payload and rescale every face to unit normals.

    ``margin_extra`` is the additional hard margin from ``Corridor.margin_m``;
    it is subtracted on top of the already unit rescaled bias.
    """

    try:
        corridor = Corridor.from_payload(corridor)
    except (KeyError, TypeError, ValueError) as exc:
        raise InvalidPlan(Reason.INVALID_PLAN, f"corridor payload: {exc}") from exc
    arc = np.array(corridor.arc_length, dtype=float, copy=True).reshape(-1)
    regions = list(corridor.regions)
    if arc.size == 0:
        raise InvalidPlan(Reason.INVALID_PLAN, "corridor has no stations")
    if len(regions) != arc.size:
        raise InvalidPlan(
            Reason.INVALID_PLAN,
            f"corridor needs one region per station ({arc.size} != {len(regions)})",
        )
    if not np.all(np.isfinite(arc)):
        raise InvalidPlan(Reason.INVALID_PLAN, "corridor arc length is not finite")
    if np.any(np.diff(arc) < 0):
        raise InvalidPlan(Reason.INVALID_PLAN, "corridor arc length is not non-decreasing")
    if abs(float(arc[0])) > endpoint_tol:
        raise InvalidPlan(Reason.INVALID_PLAN, f"corridor does not start at 0 ({arc[0]:.6f})")
    if abs(float(arc[-1]) - float(path_length)) > endpoint_tol:
        raise InvalidPlan(
            Reason.INVALID_PLAN,
            f"corridor ends at {arc[-1]:.6f} but path length is {path_length:.6f}",
        )
    if margin_extra < 0.0:
        raise InvalidPlan(Reason.INVALID_PLAN, "corridor margin_m must be non-negative")

    normalised: List[NormalizedRegion] = []
    for index, region in enumerate(regions):
        if not isinstance(region, Region):
            try:
                region = Corridor.region_from_any(region)
            except (KeyError, TypeError, ValueError) as exc:
                raise InvalidPlan(Reason.INVALID_PLAN, f"region {index}: {exc}") from exc
        A = np.asarray(region.A, dtype=float)
        bias = np.asarray(region.bias, dtype=float).reshape(-1)
        if A.ndim != 2 or A.shape[1] != 2 or A.shape[0] == 0:
            raise InvalidPlan(Reason.INVALID_PLAN, f"region {index} has no rows")
        if bias.shape[0] != A.shape[0]:
            raise InvalidPlan(Reason.INVALID_PLAN, f"region {index} A/bias row mismatch")
        if not np.all(np.isfinite(A)) or not np.all(np.isfinite(bias)):
            raise InvalidPlan(Reason.INVALID_PLAN, f"region {index} is not finite")
        norms = np.linalg.norm(A, axis=1)
        if float(np.min(norms)) <= 1e-9:
            raise InvalidPlan(Reason.INVALID_PLAN, f"region {index} has a zero normal")
        A_unit = A / norms[:, None]
        bias_unit = bias / norms - float(margin_extra)
        normalised.append(NormalizedRegion(A=A_unit, bias=bias_unit, index=index))

    # group duplicated stations, keep every region as a candidate there
    groups: List[List[int]] = [[0]]
    for j in range(1, arc.size):
        if arc[j] - arc[groups[-1][-1]] <= endpoint_tol:
            groups[-1].append(j)
        else:
            groups.append([j])
    stations = np.array([float(np.mean(arc[g])) for g in groups], dtype=float)
    station_regions = tuple(tuple(int(i) for i in g) for g in groups)
    return NormalizedCorridor(
        regions=tuple(normalised),
        stations=stations,
        station_regions=station_regions,
        region_arc=arc,
        margin_m=float(margin_extra),
        path_length=float(path_length),
    )


# ---------------------------------------------------------------------------
# speed profile
# ---------------------------------------------------------------------------


def speed_profile(path: Polyline, cfg: ControllerConfig) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(stations, V)`` with ``V`` the backward braking profile."""

    ds = float(cfg.brake_speed_profile_ds_m)
    count = max(2, int(math.ceil(path.length / ds)) + 1)
    stations = np.linspace(0.0, path.length, count)
    v_curve_limit = min(cfg.v_cruise, cfg.nu_max, cfg.v_max, cfg.c_max)
    def directions_at(arc):
        indices = np.searchsorted(path.cum, arc, side="right") - 1
        return path.dirs[indices.clip(0, len(path.dirs) - 1)]

    lo = np.maximum(0, stations - cfg.curvature_window_m / 2)
    hi = np.minimum(path.length, stations + cfg.curvature_window_m / 2)
    cosine = np.einsum("ij,ij->i", directions_at(lo), directions_at(hi))
    curvature = np.arccos(cosine.clip(-1, 1)) / (hi - lo)
    V = np.minimum(v_curve_limit, np.sqrt(cfg.a_lat / np.maximum(curvature, 1e-6)))
    V[-1] = 0.0
    for i in range(count - 2, -1, -1):
        gap = float(stations[i + 1] - stations[i])
        V[i] = min(V[i], math.sqrt(V[i + 1] ** 2 + 2.0 * cfg.a_dec * gap))
    return stations, V


# ---------------------------------------------------------------------------
# region planning
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RegionPlan:
    ok: bool
    reason: str
    detail: str = ""
    interval_regions: Tuple[int, ...] = ()
    stage_regions: Tuple[Tuple[int, ...], ...] = ()


def _contains(region: NormalizedRegion, point: np.ndarray, margin: float) -> bool:
    return region.clearance(point) >= margin


def _allocation_points(corridor, points, stations, overlap):
    """Find local witnesses for region selection when the reference grazes a wall.

    Only move nominal samples inside the original polygon. The QP still uses
    the original reference, measured initial state and unmodified inset faces.
    Shared endpoints and continuous motion are checked independently.
    """
    witnesses = points.copy()
    for j, (point, arc) in enumerate(zip(points, stations)):
        i = corridor.station_index(arc)
        if i + 1 < corridor.station_count and arc - corridor.stations[i] > corridor.stations[i+1] - arc:
            i += 1
        for index in corridor.station_regions[i]:
            region = corridor.regions[index]
            slack = region.A @ point - region.bias
            if slack.max() > corridor.margin_m + 1e-8:
                continue
            candidate = point.copy()
            for _ in range(8):
                face = slack.argmax()
                if slack[face] <= -overlap:
                    break
                candidate -= (slack[face] + overlap + 1e-6) * region.A[face]
                slack = region.A @ candidate - region.bias
            if slack.max() <= -overlap and np.linalg.norm(candidate - point) <= corridor.margin_m + overlap + 1e-5:
                witnesses[j] = candidate
                break
    return witnesses


def plan_regions(
    corridor: NormalizedCorridor,
    measured_p: np.ndarray,
    nominal_p: np.ndarray,
    nominal_s: np.ndarray,
    cfg: ControllerConfig,
    is_new_path: bool,
) -> RegionPlan:
    """Choose one region per motion interval with a short forward DP."""

    horizon = int(cfg.horizon)
    if nominal_p.shape != (horizon + 1, 2) or nominal_s.shape != (horizon + 1,):
        raise ValueError("nominal reference has the wrong shape")
    overlap = float(cfg.region_overlap_m)
    search = int(cfg.region_search_stations)
    stations = corridor.station_count
    regions = corridor.regions
    if corridor.margin_m > 0 and overlap > 0:
        nominal_p = _allocation_points(corridor, nominal_p, nominal_s, overlap)

    candidates: List[List[int]] = []
    for j in range(horizon):
        mid_s = 0.5 * (float(nominal_s[j]) + float(nominal_s[j + 1]))
        station = corridor.station_index(mid_s)
        ids: List[int] = []
        for k in range(max(0, station - search), min(stations, station + search + 1)):
            for region_id in corridor.station_regions[k]:
                if region_id not in ids:
                    ids.append(region_id)
        kept: List[int] = []
        for region_id in ids:
            region = regions[region_id]
            if not _contains(region, nominal_p[j], overlap):
                continue
            if not _contains(region, nominal_p[j + 1], overlap):
                continue
            if j == 0 and not _contains(region, measured_p, 0.0):
                continue
            kept.append(region_id)
        candidates.append(kept)
        if not kept:
            if j == 0 and is_new_path and not any(_contains(regions[i], measured_p, 0) for i in ids):
                return RegionPlan(
                    ok=False,
                    reason=Reason.OUTSIDE_NEW_CORRIDOR,
                    detail="measured position is not inside the first corridor region",
                )
            return RegionPlan(
                ok=False,
                reason=Reason.NO_CORRIDOR_CHAIN,
                detail=f"no corridor region covers interval {j}",
            )

    inf = float("inf")
    costs: List[dict] = [dict() for _ in range(horizon)]
    parents: List[dict] = [dict() for _ in range(horizon)]
    for region_id in candidates[0]:
        mid = 0.5 * (float(nominal_s[0]) + float(nominal_s[1]))
        costs[0][region_id] = abs(float(corridor.region_arc[region_id]) - mid)

    for j in range(1, horizon):
        mid = 0.5 * (float(nominal_s[j]) + float(nominal_s[j + 1]))
        node = nominal_p[j]
        for region_id in candidates[j]:
            best = inf
            best_parent = -1
            for prev_id, prev_cost in costs[j - 1].items():
                # Both selected regions contain the shared nominal node.
                if corridor.region_arc[prev_id] > corridor.region_arc[region_id]:
                    continue
                penalty = 0.0 if prev_id == region_id else _SWITCH_PENALTY
                total = prev_cost + penalty
                if total < best:
                    best = total
                    best_parent = prev_id
            if best_parent >= 0:
                parents[j][region_id] = best_parent
                costs[j][region_id] = best + abs(
                    float(corridor.region_arc[region_id]) - mid
                )
        if not costs[j]:
            return RegionPlan(
                ok=False,
                reason=Reason.NO_CORRIDOR_CHAIN,
                detail=f"no intersecting region chain at interval {j}",
            )

    last = min(costs[-1].items(), key=lambda item: item[1])[0]
    chain: List[int] = [last]
    for j in range(horizon - 1, 0, -1):
        chain.append(parents[j][chain[-1]])
    chain.reverse()

    stage_regions: List[Tuple[int, ...]] = [(chain[0],)]
    for k in range(1, horizon):
        union: List[int] = []
        for region_id in (chain[k - 1], chain[k]):
            if region_id not in union:
                union.append(region_id)
        stage_regions.append(tuple(union))
    stage_regions.append((chain[-1],))
    return RegionPlan(
        ok=True,
        reason=Reason.OK,
        interval_regions=tuple(chain),
        stage_regions=tuple(stage_regions),
    )


# ---------------------------------------------------------------------------
# continuous time interval check (section 5.3)
# ---------------------------------------------------------------------------


def interval_violation(
    region: NormalizedRegion,
    p0: np.ndarray,
    v0: np.ndarray,
    c0: np.ndarray,
    dt: float,
    tau: float,
) -> float:
    """Maximum face slack ``a^T p(t) - bias`` over ``t in [0, dt]``.

    Positive means the continuous time position leaves the (already inset)
    region even though both sampling endpoints are inside.
    """

    p = np.asarray(p0, dtype=float).reshape(2)
    v = np.asarray(v0, dtype=float).reshape(2)
    c = np.asarray(c0, dtype=float).reshape(2)
    decay = math.exp(-dt / tau)
    worst = -float("inf")
    f = region.A @ p - region.bias
    av = region.A @ v
    ac = region.A @ c
    for row in range(region.size):
        ap0 = float(f[row])
        apv = float(av[row])
        apc = float(ac[row])
        d = apv - apc
        values = [ap0, ap0 + apc * dt + tau * d * (1.0 - decay)]
        if abs(d) > 1e-12:
            z = -apc / d
            if decay < z < 1.0:
                t_star = -tau * math.log(z)
                values.append(ap0 + apc * t_star + tau * d * (1.0 - math.exp(-t_star / tau)))
        worst = max(worst, max(values))
    return float(worst)


def interval_max_excursion(
    regions: Sequence[NormalizedRegion],
    p0: np.ndarray,
    v0: np.ndarray,
    c0: np.ndarray,
    dt: float,
    tau: float,
) -> float:
    return max(interval_violation(r, p0, v0, c0, dt, tau) for r in regions)
