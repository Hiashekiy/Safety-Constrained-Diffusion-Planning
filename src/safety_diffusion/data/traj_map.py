"""Resolve which occupancy map each trajectory file was planned on.

The generator switched maps asynchronously, so a few trajectories per map were
planned on a neighbouring map. Nothing in the file name records this, so the
pairing is recovered here by counting trajectory points that land on wall cells.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import numpy as np

RES = 0.1
DEFAULT_WINDOW = 3
DEFAULT_MAP_SIZE = 100
BLOCKED_COST = 50.0
"""Cost threshold separating free from blocked cells (dipper.metrics.OCCUPIED_COST)."""


def _dipper_preprocess():
    """Import the upstream map preprocessing so no second implementation exists."""
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "third_party" / "dipper" / "src"
        if candidate.is_dir():
            if str(candidate) not in sys.path:
                sys.path.insert(0, str(candidate))
            break
    from dipper.preprocess import MapSpec, load_cost_map, load_map  # type: ignore

    return MapSpec, load_cost_map, load_map


class InvalidMapPairError(ValueError):
    """Raised when no map matches a trajectory without wall hits."""


def wall_hits(blocked: np.ndarray, pts: np.ndarray) -> int:
    """Count trajectory points that are not collision free.

    A point inside a blocked cell counts, and so does a point outside the map:
    clipping it onto the border would make an out-of-map point look free.
    """
    h, w = blocked.shape
    pts = np.asarray(pts, dtype=np.float64)
    ci = np.floor((pts[:, 0] + 5.0) / RES).astype(int)
    ri = np.floor((pts[:, 1] + 5.0) / RES).astype(int)
    inside = (ci >= 0) & (ci < w) & (ri >= 0) & (ri < h)
    hits = int((~inside).sum())
    if inside.any():
        hits += int((blocked[ri[inside], ci[inside]] > 0).sum())
    return hits


class MapResolver:
    """Cache occupancy maps and pair each trajectory with the map it fits."""

    def __init__(self, data_dir: str | Path, window: int = DEFAULT_WINDOW,
                 map_size: int = DEFAULT_MAP_SIZE):
        self.data_dir = Path(data_dir)
        self.window = int(window)
        self.map_size = int(map_size)
        self._cost: dict[int, np.ndarray] = {}
        self._cond: dict[int, np.ndarray] = {}
        self._occ: dict[int, np.ndarray] = {}

    def map_path(self, mid: int) -> Path:
        return self.data_dir / f"maze_occu_{mid}.png"

    def clear_cache(self) -> None:
        """Drop the cached maps; a full-dataset build would otherwise hold every map."""
        self._cost.clear()
        self._cond.clear()
        self._occ.clear()

    def cost(self, mid: int) -> np.ndarray:
        """Raw occupancy cost grid in 0..100 (0 free, 100 wall), original values kept."""
        if mid not in self._cost:
            path = self.map_path(mid)
            if not path.is_file():
                raise FileNotFoundError(f"occupancy map not found: {path}")
            MapSpec, load_cost_map, _ = _dipper_preprocess()
            self._cost[mid] = load_cost_map(path, spec=MapSpec(size=self.map_size))
        return self._cost[mid]

    def condition_image(self, mid: int) -> np.ndarray:
        """(H, W, 3) float32 conditioning image in the upstream 0..100 range."""
        if mid not in self._cond:
            path = self.map_path(mid)
            if not path.is_file():
                raise FileNotFoundError(f"occupancy map not found: {path}")
            MapSpec, _, load_map = _dipper_preprocess()
            self._cond[mid] = load_map(path, spec=MapSpec(size=self.map_size), image_scale="raw")
        return self._cond[mid]

    def blocked(self, mid: int) -> np.ndarray:
        """Binary occupancy for collision checks and Neural-IRIS."""
        if mid not in self._occ:
            self._occ[mid] = (self.cost(mid) >= BLOCKED_COST).astype(np.uint8)
        return self._occ[mid]

    def traj(self, mid: int, k: int) -> np.ndarray | None:
        path = self.data_dir / f"maze_{mid}_traj_{k}.npy"
        if not path.exists():
            return None
        return np.load(path).T.astype(np.float64)

    def resolve(self, mid: int, k: int) -> tuple[int, int, int, str]:
        """Return (map_used, hits_on_own_map, hits_on_used_map, status)."""
        pts = self.traj(mid, k)
        if pts is None:
            raise FileNotFoundError(f"maze_{mid}_traj_{k}.npy")
        own = wall_hits(self.blocked(mid), pts)
        if own == 0:
            return mid, 0, 0, "own"
        best_mid, best_hits = mid, own
        for off in range(1, self.window + 1):
            for cand in (mid - off, mid + off):
                try:
                    h = wall_hits(self.blocked(cand), pts)
                except FileNotFoundError:
                    continue
                if h == 0:
                    return cand, own, 0, "shifted"
                if h < best_hits:
                    best_mid, best_hits = cand, h
        return best_mid, own, best_hits, "unresolved"