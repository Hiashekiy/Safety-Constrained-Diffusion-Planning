"""Resolve which occupancy map each trajectory file was planned on.

The generator switched maps asynchronously, so a few trajectories per map were
planned on a neighbouring map. Nothing in the file name records this, so the
pairing is recovered here by counting trajectory points that land on wall cells.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

RES = 0.1
DEFAULT_WINDOW = 3


def wall_hits(blocked: np.ndarray, pts: np.ndarray) -> int:
    """Count trajectory points whose containing cell is blocked."""
    h, w = blocked.shape
    ci = np.floor((pts[:, 0] + 5.0) / RES).astype(int).clip(0, w - 1)
    ri = np.floor((pts[:, 1] + 5.0) / RES).astype(int).clip(0, h - 1)
    return int((blocked[ri, ci] > 0).sum())


class MapResolver:
    """Cache occupancy maps and pair each trajectory with the map it fits."""

    def __init__(self, data_dir: str | Path, window: int = DEFAULT_WINDOW):
        self.data_dir = Path(data_dir)
        self.window = int(window)
        self._occ: dict[int, np.ndarray] = {}

    def blocked(self, mid: int) -> np.ndarray:
        if mid not in self._occ:
            from PIL import Image

            img = Image.open(self.data_dir / f"maze_occu_{mid}.png").convert("L")
            self._occ[mid] = (np.asarray(img) >= 50).astype(np.uint8)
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
