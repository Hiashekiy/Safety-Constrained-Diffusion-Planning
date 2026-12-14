"""Locate the checkpoints the planner needs, and the vendored third-party code."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

PKG_DIR = Path(__file__).resolve().parent
VENDOR_DIR = PKG_DIR / "_vendor"
VENDOR_THIRD_PARTY = VENDOR_DIR / "third_party"

BASE_WEIGHT = "model_logg_epoch_5_batch_71999.pth"
IRIS_WEIGHT = "free_center.pth"
LEGACY_IRIS_WEIGHTS = ("neural_iris_net_best.pth",)
SIDE_WEIGHT = "gauge_side_branch.pt"
RAY_WEIGHT = "ray_center.pth"
FULL_STATE_WEIGHT = "full_state.pt"
NOINJECT_WEIGHT = "full_state_noinject.pt"

ENV_HOME = "GAUGE_PLANNER_HOME"
ENV_WEIGHTS = "GAUGE_PLANNER_WEIGHTS"
ENV_BASE = "GAUGE_PLANNER_BASE_CHECKPOINT"
ENV_IRIS = "GAUGE_PLANNER_NEURAL_IRIS_CHECKPOINT"
ENV_SIDE = "GAUGE_PLANNER_SIDE_CHECKPOINT"
ENV_FULL = "GAUGE_PLANNER_FULL_STATE"
ENV_NOINJECT = "GAUGE_PLANNER_NOINJECT_STATE"
ENV_IRIS_RAY = "IRIS_REGION_RAY_CENTER_CHECKPOINT"
ENV_DATA = "GAUGE_PLANNER_DATA"

DATA_DIR_NAME = "data_20230908-113959_10k_maps_100_traj"
PAIRING_CSV_NAME = "traj_map_pairing.csv"

_VENDOR_ROOTS = ("dipper/src", "iris_region", "field-guided-search/src")


class WeightsNotFound(FileNotFoundError):
    """Raised when a checkpoint the planner needs is missing or unreadable."""


class DataNotFound(FileNotFoundError):
    """Raised when the maze dataset the browser panel offers cannot be found."""


def ensure_vendored_paths() -> List[Path]:
    """Put the vendored third-party source roots on sys.path (idempotent).

    The vendored project modules expect `dipper`, `iris_region` and
    `field_guided_search` to be importable by their upstream names, which is how
    the repository makes them available too.
    """
    added: List[Path] = []
    for sub in _VENDOR_ROOTS:
        root = VENDOR_THIRD_PARTY / sub
        if root.is_dir() and str(root) not in sys.path:
            sys.path.insert(0, str(root))
            added.append(root)
    return added


def _env(name: str) -> Optional[Path]:
    value = os.environ.get(name, "").strip()
    return Path(value).expanduser() if value else None


def weight_search_dirs() -> List[Path]:
    """Every directory searched for a checkpoint, in priority order."""
    dirs: List[Path] = []
    for key in (ENV_WEIGHTS, ENV_HOME):
        found = _env(key)
        if found is not None:
            dirs.append(found if found.is_dir() else found.parent)
    dirs.append(PKG_DIR / "weights")
    for parent in PKG_DIR.parents:
        dirs.append(parent / "third_party" / "dipper" / "models")
        dirs.append(parent / "third_party" / "iris_region" / "iris_region" / "assets" / "models")
        dirs.append(parent / "outputs" / "gauge_train_160c_centroid_s0p1")
        dirs.append(parent / "outputs" / "gauge_train_160c_s0p1")
        dirs.append(parent / "outputs" / "constrained_low_noise_schedule_expanded")
        dirs.append(parent / "outputs" / "distill_centroid_guide2_constraint8" / "constrained")
    dirs.append(Path.home() / ".cache" / "gauge_planner")
    return dirs


def resolve_checkpoint(name: str, explicit: Optional[str | Path] = None,
                       env_name: Optional[str] = None) -> Path:
    """First existing candidate for `name`, or `WeightsNotFound` listing the search path."""
    if explicit is not None:
        path = Path(explicit).expanduser()
        if not path.is_file():
            raise WeightsNotFound(f"checkpoint {path} does not exist")
        return path
    if env_name:
        found = _env(env_name)
        if found is not None:
            if not found.is_file():
                raise WeightsNotFound(f"{env_name}={found} is not a file")
            return found
    searched = weight_search_dirs()
    for directory in searched:
        candidate = directory / name
        if candidate.is_file():
            return candidate
    listing = "\n".join(f"  {d}" for d in searched)
    raise WeightsNotFound(
        f"{name} not found. Put it in one of these directories, pass the path explicitly, "
        f"or set {ENV_WEIGHTS}:\n{listing}")


def data_search_dirs() -> List[Path]:
    """Every directory searched for the maze dataset, in priority order."""
    dirs: List[Path] = []
    found = _env(ENV_DATA)
    if found is not None:
        dirs.append(found if found.name == DATA_DIR_NAME else found / DATA_DIR_NAME)
    for parent in (Path.cwd(),) + tuple(PKG_DIR.parents):
        dirs.append(parent / "data" / DATA_DIR_NAME)
    dirs.append(Path.home() / ".cache" / "gauge_planner" / "data" / DATA_DIR_NAME)
    return dirs


def resolve_data_dir(explicit: Optional[str | Path] = None) -> Path:
    """First existing maze dataset directory, or `DataNotFound` listing the search path."""
    if explicit is not None:
        path = Path(explicit).expanduser()
        if not path.is_dir():
            raise DataNotFound(f"dataset {path} does not exist")
        return path
    searched = data_search_dirs()
    for directory in searched:
        if directory.is_dir():
            return directory
    listing = "\n".join(f"  {d}" for d in searched)
    raise DataNotFound(
        f"maze dataset {DATA_DIR_NAME} not found. Put it under data/ beside the working "
        f"directory, or set {ENV_DATA}:\n{listing}")


def pairing_csv_for(data_dir: str | Path) -> Optional[Path]:
    """The precomputed trajectory/map pairing shipped beside or inside the dataset."""
    directory = Path(data_dir)
    for candidate in (directory.parent / PAIRING_CSV_NAME, directory / PAIRING_CSV_NAME):
        if candidate.is_file():
            return candidate
    return None


def ensure_iris_assets() -> Optional[Path]:
    """Point iris_region at ray-centre weights when the installed wheel ships none.

    iris_region loads its predictor without an explicit checkpoint, so it looks for
    assets/models/ray_center.pth inside its own package, which a wheel built here does
    not contain. Its environment variable is the documented way to redirect that, and
    the weights normally sit in third_party/iris_region/iris_region/assets/models.
    """
    configured = os.environ.get(ENV_IRIS_RAY, "").strip()
    if configured:
        path = Path(configured).expanduser()
        return path if path.is_file() else None
    try:
        found = resolve_checkpoint(RAY_WEIGHT)
    except WeightsNotFound:
        return None
    os.environ[ENV_IRIS_RAY] = str(found)
    return found


def resolve_iris_checkpoint(explicit: Optional[str | Path] = None,
                           env_name: Optional[str] = None) -> Path:
    """The region weights under the current filename, then any pre-rename copy."""
    names = (IRIS_WEIGHT,) + LEGACY_IRIS_WEIGHTS
    first_error: Optional[WeightsNotFound] = None
    for index, name in enumerate(names):
        try:
            return resolve_checkpoint(name, explicit if index == 0 else None, env_name)
        except WeightsNotFound as exc:
            first_error = first_error or exc
    raise first_error


def doctor() -> Dict[str, object]:
    """Where the package looks for code and weights, and what it found."""
    entries = (("base", BASE_WEIGHT, ENV_BASE),
               ("neural_iris", IRIS_WEIGHT, ENV_IRIS),
               ("side_branch", SIDE_WEIGHT, ENV_SIDE),
               ("full_state", FULL_STATE_WEIGHT, ENV_FULL))
    report: Dict[str, object] = {
        "package": str(PKG_DIR),
        "vendored_code_present": all((VENDOR_THIRD_PARTY / sub).is_dir()
                                     for sub in _VENDOR_ROOTS),
        "search_dirs": [str(d) for d in weight_search_dirs()],
    }
    found: Dict[str, object] = {}
    for key, name, env in entries:
        try:
            path = resolve_checkpoint(name, env_name=env)
        except WeightsNotFound as exc:
            found[key] = {"ok": False, "name": name, "reason": str(exc).splitlines()[0]}
        else:
            found[key] = {"ok": True, "name": name, "path": str(path),
                          "size_mb": round(path.stat().st_size / (1024 ** 2), 1)}
    report["checkpoints"] = found
    try:
        data_dir = resolve_data_dir()
    except DataNotFound as exc:
        report["dataset"] = {"ok": False, "reason": str(exc).splitlines()[0]}
    else:
        report["dataset"] = {"ok": True, "path": str(data_dir),
                             "maps": len(list(data_dir.glob("maze_occu_*.png")))}
    return report