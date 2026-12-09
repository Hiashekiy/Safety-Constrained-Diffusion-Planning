"""Shared fixtures: paths to the released assets and one loaded policy."""

from __future__ import annotations

import itertools
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

CHECKPOINT = Path(
    os.environ.get("DIPPER_CHECKPOINT") or ROOT / "models" / "model_logg_epoch_5_batch_71999.pth"
)
ASSETS = ROOT / "assets"

requires_checkpoint = pytest.mark.skipif(
    not CHECKPOINT.is_file(),
    reason=f"released checkpoint not found at {CHECKPOINT}; run scripts/download_assets.py",
)


_scratch_ids = itertools.count()


@pytest.fixture
def scratch():
    """A writable directory inside the repository.

    pytest's own tmp_path uses extended-length paths, which some sandboxes deny,
    so the tests create their files here instead.
    """
    path = ROOT / ".scratch" / f"case{next(_scratch_ids)}"
    path.mkdir(parents=True, exist_ok=True)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


@pytest.fixture(scope="session")
def checkpoint_path() -> Path:
    if not CHECKPOINT.is_file():
        pytest.skip(f"released checkpoint not found at {CHECKPOINT}")
    return CHECKPOINT


@pytest.fixture(scope="session")
def policy(checkpoint_path):
    from dipper import load_policy

    return load_policy(checkpoint_path)


@pytest.fixture(scope="session")
def maze():
    from dipper import MapSpec, load_cost_map, load_map

    spec = MapSpec()
    return {
        "spec": spec,
        "cost": load_cost_map(ASSETS / "samples" / "maze_occu_3603.png", spec=spec),
        "image": load_map(ASSETS / "samples" / "maze_occu_3603.png", spec=spec),
        "reference": np.load(ASSETS / "samples" / "maze_3603_traj_25.npy").astype("float64").T,
    }
