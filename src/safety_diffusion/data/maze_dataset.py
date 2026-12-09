"""Access to the maze_10k dataset with the trajectory/map pairing resolved.

Trajectories are returned in the dataset's own world frame, x and y in [-5, 5] m.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from .traj_map import DEFAULT_WINDOW, MapResolver

RESOLUTION_M = 0.1
DEFAULT_DATA_DIR = Path(
    "D:/ProjectDirectory/Gauge_Diffusion_Convex_Polygon/data/"
    "data_20230908-113959_10k_maps_100_traj/data_20230908-113959_10k_maps_100_traj"
)
DEFAULT_PAIRING_CSV = Path(__file__).resolve().parents[3] / "data" / "traj_map_pairing.csv"


class MazeDataset:
    """Occupancy map plus trajectory pairs, with optional precomputed pairing."""

    def __init__(self, data_dir: Optional[str | Path] = None,
                 pairing_csv: Optional[str | Path] = None,
                 window: int = DEFAULT_WINDOW):
        self.data_dir = Path(data_dir) if data_dir else DEFAULT_DATA_DIR
        if not self.data_dir.is_dir():
            raise FileNotFoundError(f"maze data directory not found: {self.data_dir}")
        self.resolver = MapResolver(self.data_dir, window=window)
        self._pairing = self._load_pairing(pairing_csv)

    def _load_pairing(self, pairing_csv: Optional[str | Path]) -> dict:
        path = Path(pairing_csv) if pairing_csv else DEFAULT_PAIRING_CSV
        table: dict[tuple[int, int], tuple[int, int, int, str]] = {}
        if not path.is_file():
            return table
        with path.open("r", encoding="utf-8") as handle:
            header = handle.readline().strip().split(",")
            index = {name: i for i, name in enumerate(header)}
            for line in handle:
                parts = line.strip().split(",")
                if len(parts) < len(header):
                    continue
                mid = int(parts[index["map_in_name"]])
                k = int(parts[index["traj_index"]])
                table[(mid, k)] = (
                    int(parts[index["map_used"]]),
                    int(parts[index["hits_own"]]),
                    int(parts[index["hits_used"]]),
                    parts[index["status"]],
                )
        return table

    def blocked(self, mid: int) -> np.ndarray:
        """Binary occupancy of map `mid`, for collision checks and Neural-IRIS."""
        return self.resolver.blocked(mid)

    def cost(self, mid: int) -> np.ndarray:
        """Raw occupancy cost grid of map `mid` in 0..100, original values kept."""
        return self.resolver.cost(mid)

    def condition_image(self, mid: int) -> np.ndarray:
        """(H, W, 3) float32 network conditioning image of map `mid` in 0..100.

        Training and inference must both read the map through this method so the
        network never sees two different input conventions.
        """
        return self.resolver.condition_image(mid)

    def trajectory(self, mid: int, k: int) -> np.ndarray:
        pts = self.resolver.traj(mid, k)
        if pts is None:
            raise FileNotFoundError(f"maze_{mid}_traj_{k}.npy")
        return pts

    def pair(self, mid: int, k: int) -> Tuple[int, int, int, str]:
        """(map_used, hits_own, hits_used, status) from the CSV or resolved on demand."""
        if (mid, k) in self._pairing:
            return self._pairing[(mid, k)]
        return self.resolver.resolve(mid, k)

    def sample(self, mid: int, k: int):
        """Return (blocked, trajectory, pair) for one sample.

        The occupancy grid comes from the paired map `map_used`, because a few
        trajectories were planned on a neighbouring map; the trajectory itself is
        always read from the original `maze_{mid}_traj_{k}.npy`. A missing paired
        map raises instead of falling back to the unpaired one.
        """
        pair = self.pair(mid, k)
        map_used = pair[0]
        blocked = self.blocked(map_used)
        trajectory = self.trajectory(mid, k)
        return blocked, trajectory, pair
