"""Build the wheel and sdist without a build backend's private temp directory.

The DSH sandbox denies writes into a directory Python created with mode 0700, and
both `pip wheel` and `setuptools.build_meta` build inside exactly such a
directory. The package is pure Python, so the archives are assembled directly.

    & $py build_dist.py --out "<repo root>"
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import tarfile
import zipfile
from pathlib import Path

NAME = "gauge_planner"
DIST = "gauge-planner"
VERSION = "0.2.0"
SUMMARY = ("Gauge-constrained convex-corridor diffusion planning, MPCC corridor tracking and a "
           "closed-loop real-time session, with a browser panel")
REQUIRES = ["numpy>=1.24", "scipy>=1.10", "torch>=2.0", "matplotlib>=3.6", "shapely>=2.0",
            "pillow>=9.0"]
EXTRAS = {
    "opencv": ["opencv-python-headless>=4.8"],
    "control": ["hpipm-python>=0.2"],
    "panel": ["hpipm-python>=0.2", "opencv-python-headless>=4.8"],
    "all": ["hpipm-python>=0.2", "opencv-python-headless>=4.8"],
}

ROOT = Path(__file__).resolve().parent
DIST_INFO = f"{NAME}-{VERSION}.dist-info"


def package_files() -> list[Path]:
    files = []
    for path in sorted((ROOT / NAME).rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc":
            files.append(path.relative_to(ROOT))
    return files


def metadata() -> str:
    lines = ["Metadata-Version: 2.1", f"Name: {DIST}", f"Version: {VERSION}",
             f"Summary: {SUMMARY}", "Requires-Python: >=3.10"]
    lines += [f"Requires-Dist: {entry}" for entry in REQUIRES]
    for extra, entries in EXTRAS.items():
        lines.append(f"Provides-Extra: {extra}")
        lines += [f'Requires-Dist: {entry}; extra == "{extra}"' for entry in entries]
    return "\n".join(lines) + "\n"


def build_wheel(out_dir: Path) -> Path:
    wheel_path = out_dir / f"{NAME}-{VERSION}-py3-none-any.whl"
    payload: dict[str, bytes] = {}
    for relative in package_files():
        payload[relative.as_posix()] = (ROOT / relative).read_bytes()
    payload[f"{DIST_INFO}/METADATA"] = metadata().encode("utf-8")
    payload[f"{DIST_INFO}/WHEEL"] = (
        "Wheel-Version: 1.0\nGenerator: gauge-planner-build\nRoot-Is-Purelib: true\n"
        "Tag: py3-none-any\n").encode("utf-8")
    payload[f"{DIST_INFO}/entry_points.txt"] = b"[console_scripts]\ngauge-planner = gauge_planner.cli:main\n"
    payload[f"{DIST_INFO}/top_level.txt"] = b"gauge_planner\n"

    record = io.StringIO()
    for name, data in payload.items():
        digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
        record.write(f"{name},sha256={digest},{len(data)}\n")
    record.write(f"{DIST_INFO}/RECORD,,\n")
    payload[f"{DIST_INFO}/RECORD"] = record.getvalue().encode("utf-8")

    with zipfile.ZipFile(wheel_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in sorted(payload):
            archive.writestr(name, payload[name])
    return wheel_path


def build_sdist(out_dir: Path) -> Path:
    sdist_path = out_dir / f"{NAME}-{VERSION}.tar.gz"
    prefix = f"{NAME}-{VERSION}"
    extra = {"pyproject.toml": ROOT / "pyproject.toml", "MANIFEST.in": ROOT / "MANIFEST.in",
             "README.md": ROOT / "README.md", "FILES.md": ROOT / "FILES.md",
             "sync_vendor.py": ROOT / "sync_vendor.py"}
    with tarfile.open(sdist_path, "w:gz") as archive:
        for relative in package_files():
            archive.add(ROOT / relative, arcname=f"{prefix}/{relative.as_posix()}")
        for name, path in extra.items():
            archive.add(path, arcname=f"{prefix}/{name}")
        pkg_info = metadata().replace("Metadata-Version: 2.1", "Metadata-Version: 1.2")
        data = pkg_info.encode("utf-8")
        info = tarfile.TarInfo(f"{prefix}/PKG-INFO")
        info.size = len(data)
        archive.addfile(info, io.BytesIO(data))
    return sdist_path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for path in (build_wheel(args.out), build_sdist(args.out)):
        print(f"{path.name}  {path.stat().st_size / 1024:.1f} KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
