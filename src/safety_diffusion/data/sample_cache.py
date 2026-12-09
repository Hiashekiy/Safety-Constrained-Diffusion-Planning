"""Disk cache of built training samples.

Building one sample costs a Neural-IRIS pass over 90 stations, so a full pass
over the pairing table takes about 48 minutes. The cache stores every accepted
sample as one uncompressed `.npz`, plus a `cache_meta.json` holding the
`lambda_max` calibrated over the whole set, so training reads only the samples
of the current mini-batch instead of holding all of them in memory.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from .gauge_dataset import GaugePolygonSample, load_sample, save_sample

META_NAME = "cache_meta.json"


def sample_path(cache_dir: str | Path, mid: int, k: int) -> Path:
    return Path(cache_dir) / f"maze_{int(mid)}_traj_{int(k)}.npz"


def save_cached_sample(sample: GaugePolygonSample, cache_dir: str | Path,
                       mid: int, k: int) -> Path:
    """Uncompressed on purpose: training reads these files thousands of times."""
    return save_sample(sample, sample_path(cache_dir, mid, k), compressed=False)


def list_cached_samples(cache_dir: str | Path) -> List[Path]:
    return sorted(Path(cache_dir).glob("maze_*_traj_*.npz"))


def write_meta(cache_dir: str | Path, meta: Dict[str, Any]) -> Path:
    path = Path(cache_dir) / META_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def read_meta(cache_dir: str | Path) -> Dict[str, Any]:
    path = Path(cache_dir) / META_NAME
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


class CachedSamples:
    """Lazy view over the cache: a sample is only read when it is indexed."""

    def __init__(self, cache_dir: str | Path):
        self.cache_dir = Path(cache_dir)
        self.paths = list_cached_samples(self.cache_dir)
        if not self.paths:
            raise FileNotFoundError(f"no cached samples under {self.cache_dir}")
        self.meta = read_meta(self.cache_dir)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> GaugePolygonSample:
        return load_sample(self.paths[int(index)])

    @property
    def lambda_max(self) -> Optional[float]:
        value = self.meta.get("lambda_max")
        return None if value is None else float(value)
