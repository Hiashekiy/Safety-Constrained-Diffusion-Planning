"""Copy the development sources into the package, or report how far they drifted.

The package ships copies of three trees: `src/safety_diffusion`, `src/mpcc` and the
vendored third-party libraries. A copy that silently lags its source is the failure this
script exists to prevent: an outdated `field_guided_search` made `plan` fail inside an
installed wheel while the repository tree worked.

    python packages/gauge_planner/sync_vendor.py            # report only
    python packages/gauge_planner/sync_vendor.py --write    # copy source -> package
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent / "gauge_planner"
REPO = Path(__file__).resolve().parents[2]

TREES = [
    ("src/safety_diffusion", PACKAGE / "_vendor" / "safety_diffusion"),
    ("src/mpcc", PACKAGE / "mpcc"),
    ("third_party/dipper/src/dipper", PACKAGE / "_vendor" / "third_party" / "dipper" / "src" / "dipper"),
    ("third_party/iris_region/iris_region",
     PACKAGE / "_vendor" / "third_party" / "iris_region" / "iris_region"),
    ("third_party/field-guided-search/src/field_guided_search",
     PACKAGE / "_vendor" / "third_party" / "field-guided-search" / "src" / "field_guided_search"),
]

# Weights stay outside the package; the source tree keeps them under assets/.
SKIP_SUFFIXES = {".pth", ".pt", ".pkl", ".pyc"}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare(source: Path, vendored: Path) -> tuple[list[Path], list[Path], list[Path]]:
    """Return (stale, missing, extra) paths, relative to the respective roots."""
    stale: list[Path] = []
    missing: list[Path] = []
    if not source.is_dir():
        return stale, missing, []
    for path in sorted(source.rglob("*")):
        if not path.is_file() or "__pycache__" in path.parts or path.suffix in SKIP_SUFFIXES:
            continue
        relative = path.relative_to(source)
        target = vendored / relative
        if not target.exists():
            missing.append(relative)
        elif digest(path) != digest(target):
            stale.append(relative)
    extras = []
    if vendored.is_dir():
        for path in sorted(vendored.rglob("*")):
            if not path.is_file() or "__pycache__" in path.parts or path.suffix in SKIP_SUFFIXES:
                continue
            if not (source / path.relative_to(vendored)).exists():
                extras.append(path.relative_to(vendored))
    return stale, missing, extras


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--write", action="store_true",
                        help="copy the source files into the package")
    args = parser.parse_args()
    drift = 0
    for source_name, vendored in TREES:
        source = REPO / source_name
        stale, missing, extras = compare(source, vendored)
        label = f"{source_name} -> {vendored.relative_to(REPO)}"
        if not (stale or missing or extras):
            print(f"ok       {label}")
            continue
        drift += len(stale) + len(missing) + len(extras)
        print(f"drifted  {label}")
        for relative in stale:
            print(f"  updated in source: {relative}")
        for relative in missing:
            print(f"  missing in package: {relative}")
        for relative in extras:
            print(f"  missing in source:  {relative}")
        if args.write:
            for relative in stale + missing:
                target = vendored / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source / relative, target)
            for relative in extras:
                (vendored / relative).unlink()
            print("  copied")
    return 1 if drift and not args.write else 0


if __name__ == "__main__":
    raise SystemExit(main())
