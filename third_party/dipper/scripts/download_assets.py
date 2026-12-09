"""Download the released DiPPeR weights, and optionally the training data.

Only the checkpoint is needed for inference. The dataset is 3.5 GB and is used
by the training pipeline upstream, which this reproduction does not include.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
import urllib.request
from pathlib import Path

MODEL = {
    "url": (
        "https://huggingface.co/jianwei-liu93/DiPPeR-Diffusion_2D_planner_model/resolve/main/"
        "model_logg_epoch_5_batch_71999.pth"
    ),
    "name": "model_logg_epoch_5_batch_71999.pth",
    "size": 335_223_201,
    "md5": "feeaa55711083314b0abd2a0d903e601",
}

DATASET = {
    "url": (
        "https://huggingface.co/datasets/jianwei-liu93/DiPPeR-Diffusion_2D_planner_training_dataset_example/"
        "resolve/main/data_20230908-113959_10k_maps_100_traj.zip"
    ),
    "name": "data_20230908-113959_10k_maps_100_traj.zip",
    "size": 3_576_565_434,
    "md5": None,
}

CHUNK = 1 << 20


def _opener(proxy: str | None):
    handlers = []
    if proxy:
        handlers.append(urllib.request.ProxyHandler({"http": proxy, "https": proxy}))
    return urllib.request.build_opener(*handlers)


def _md5(path: Path, block: int = 1 << 22) -> str:
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        for piece in iter(lambda: handle.read(block), b""):
            digest.update(piece)
    return digest.hexdigest()


def download(spec: dict, dest_dir: Path, proxy: str | None = None, force: bool = False) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / spec["name"]
    if dest.is_file() and dest.stat().st_size == spec["size"] and not force:
        print(f"already complete: {dest}")
        return dest
    if force and dest.is_file():
        dest.unlink()
    have = dest.stat().st_size if dest.is_file() else 0
    if have > spec["size"]:
        dest.unlink()
        have = 0
    request = urllib.request.Request(spec["url"])
    mode = "wb"
    if have:
        request.add_header("Range", f"bytes={have}-")
        mode = "ab"
        print(f"resuming {dest.name} at {have / 1e6:.1f} MB")
    else:
        print(f"downloading {spec['url']}")

    done = have
    next_report = done + 64 * CHUNK
    with _opener(proxy).open(request, timeout=120) as response, open(dest, mode) as handle:
        while True:
            block = response.read(CHUNK)
            if not block:
                break
            handle.write(block)
            done += len(block)
            if done >= next_report:
                share = 100.0 * done / spec["size"]
                print(f"  {done / 1e6:8.1f} / {spec['size'] / 1e6:.1f} MB ({share:5.1f}%)", flush=True)
                next_report = done + 64 * CHUNK

    size = dest.stat().st_size
    if size != spec["size"]:
        raise RuntimeError(f"{dest.name} is {size} bytes, expected {spec['size']}; rerun to resume")
    if spec.get("md5"):
        actual = _md5(dest)
        if actual != spec["md5"]:
            raise RuntimeError(f"md5 mismatch for {dest.name}: {actual} != {spec['md5']}")
        print(f"md5 ok: {actual}")
    print(f"saved {dest} ({size} bytes)")
    return dest


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Fetch the DiPPeR checkpoint (and optionally the dataset).")
    parser.add_argument("--dest", type=Path, default=Path(__file__).resolve().parents[1] / "models")
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parents[1] / "data")
    parser.add_argument("--dataset", action="store_true", help="also fetch the 3.5 GB training data zip")
    parser.add_argument("--proxy", default=None, help="for example http://127.0.0.1:7890")
    parser.add_argument("--force", action="store_true", help="discard a partial file and start over")
    args = parser.parse_args(argv)

    download(MODEL, args.dest, proxy=args.proxy, force=args.force)
    if args.dataset:
        download(DATASET, args.data_dir, proxy=args.proxy, force=args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
