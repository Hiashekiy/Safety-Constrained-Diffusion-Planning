"""Build sidecar ray features (sdf, rays) for the user's iris splits (contract section 7).

Source (read-only): data/iris-dataset/splits/{train,val,test}_iris.npz with patches uint8
(N,128,128) and labels float32 (N,6). Output: data/ray-cache/{split}_features.npz with
sdf uint8 (N,128,128) and rays float32 (N,32), plus data/ray-cache/features_summary.json.

Memory discipline: npz members are deflated, so a member cannot be memory-mapped inside
the zip. Each split's patches member is therefore extracted once to a temporary .npy and
then opened with np.load(..., mmap_mode="r"), so only one chunk of patches is resident.
Outputs are filled through on-disk memmaps; nothing materialises a whole split in RAM.

Parallelism: the Windows sandbox refuses named pipes (multiprocessing.Pool cannot start),
so this script re-executes itself as N worker processes that write disjoint row ranges
into the same two output memmaps, then the parent compresses them into the final npz.
"""

import argparse
import glob
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile

import numpy as np
import scipy.ndimage as ndimage
from numpy.lib.format import open_memmap

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
REPO_ROOT = os.path.abspath(os.path.join(PROJECT_ROOT, ".."))
DEFAULT_CONFIG = os.path.join(PROJECT_ROOT, "iris_region", "ray_center", "config.json")
RAYS_PATH = os.path.join(PROJECT_ROOT, "iris_region", "common", "rays.py")
DEFAULT_DATA = {"source_dir": "data/iris-dataset/splits", "output_dir": "data/ray-cache",
                "workers": 6, "sdf_clip_cells": 60}
SPLIT_NAMES = ("train", "val", "test")
PAD = 1

_RAYS = None


def rays_module():
    global _RAYS
    if _RAYS is None:
        spec = importlib.util.spec_from_file_location("build_rays", RAYS_PATH)
        module = importlib.util.module_from_spec(spec)
        sys.modules["build_rays"] = module
        spec.loader.exec_module(module)
        _RAYS = module
    return _RAYS


def log(msg):
    print("[%s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def resolve_path(path):
    if os.path.isabs(path):
        return path
    for root_dir in (PROJECT_ROOT, REPO_ROOT):
        candidate = os.path.normpath(os.path.join(root_dir, path))
        if os.path.exists(candidate):
            return candidate
    return os.path.normpath(os.path.join(PROJECT_ROOT, path))


def peak_rss_mb():
    try:
        import ctypes
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        counters = PMC()
        counters.cb = ctypes.sizeof(PMC)
        if not psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            return -1.0
        return round(counters.PeakWorkingSetSize / (1024.0 ** 2), 1)
    except Exception:
        return -1.0


def patch_chunk_features(patches, clip_cells, origin, num_rays):
    """patches (C,128,128) uint8 -> (sdf (C,128,128) uint8, rays (C,num_rays) float32)."""
    rays_mod = rays_module()
    count, height, width = patches.shape
    padded = np.ones((count, height + 2 * PAD, width + 2 * PAD), dtype=np.uint8)
    padded[:, PAD:PAD + height, PAD:PAD + width] = patches
    sdf = np.empty((count, height, width), dtype=np.uint8)
    ranges = np.empty((count, num_rays), dtype=np.float32)
    for i in range(count):
        dist = ndimage.distance_transform_edt(padded[i] == 0)
        dist = dist[PAD:PAD + height, PAD:PAD + width]
        sdf[i] = np.clip(dist, 0.0, float(clip_cells)).astype(np.uint8)
        _dirs, ray_ranges = rays_mod.cast_rays(patches[i], origin=origin, num_rays=num_rays)
        ranges[i] = ray_ranges.astype(np.float32)
    return sdf, ranges


def describe_npz(path):
    """Read member shapes/dtypes from the npy headers inside the zip, without decompressing data."""
    out = {}
    with zipfile.ZipFile(path) as zf:
        for info in zf.infolist():
            with zf.open(info) as fh:
                version = np.lib.format.read_magic(fh)
                if version == (2, 0):
                    shape, fortran, dtype = np.lib.format.read_array_header_2_0(fh)
                elif version == (1, 0):
                    shape, fortran, dtype = np.lib.format.read_array_header_1_0(fh)
                else:
                    shape, fortran, dtype = np.lib.format._read_array_header(fh, version)
            out[info.filename[: -len(".npy")]] = (dtype, shape, info.file_size)
    return out


def write_npz(out_path, members, rows_per_block=512):
    """Write an npz from memmaps by streaming each member in row blocks.

    np.savez_compressed on a 1.5 GB memmap is what killed the parent process here
    once; this writer keeps the resident footprint at one block (512 x 16384 B).
    """
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED, allowZip64=True) as zf:
        for name, array in members.items():
            header = {"descr": np.lib.format.dtype_to_descr(array.dtype), "fortran_order": False,
                      "shape": array.shape}
            rows = int(array.shape[0])
            with zf.open(name + ".npy", "w", force_zip64=True) as fh:
                np.lib.format.write_array_header_1_0(fh, header)
                for lo in range(0, rows, rows_per_block):
                    hi = min(lo + rows_per_block, rows)
                    fh.write(np.ascontiguousarray(array[lo:hi]).tobytes())
            log("  packed %-5s %r %s (%.1f MB)" % (name, array.shape, array.dtype,
                                                   os.path.getsize(out_path) / (1024.0 ** 2)))
    return out_path


def extract_patches(src_npz, dest_npy):
    """Stream the patches member out of the npz so it can be memory-mapped."""
    with zipfile.ZipFile(src_npz) as zf:
        names = [n for n in zf.namelist() if n == "patches.npy"]
        if not names:
            raise SystemExit("%s has no patches member (members: %r)" % (src_npz, zf.namelist()))
        with zf.open(names[0]) as src, open(dest_npy, "wb") as dst:
            shutil.copyfileobj(src, dst, length=1 << 22)
    return dest_npy


def fill_range(task):
    """Worker body: fill rows [start, end) of the sdf/rays memmaps."""
    scenes = task["scene"]
    patches = np.load(task["patches_npy"], mmap_mode="r")
    sdf_out = open_memmap(task["sdf_npy"], mode="r+", dtype=np.uint8, shape=tuple(task["sdf_shape"]))
    rays_out = open_memmap(task["rays_npy"], mode="r+", dtype=np.float32, shape=tuple(task["rays_shape"]))
    start, end, chunk = int(task["start"]), int(task["end"]), int(task["chunk"])
    done = 0
    began = time.time()
    for lo in range(start, end, chunk):
        hi = min(lo + chunk, end)
        sdf_chunk, rays_chunk = patch_chunk_features(
            np.asarray(patches[lo:hi]), scenes["sdf_clip_cells"], tuple(scenes["origin"]), scenes["num_rays"])
        sdf_out[lo:hi] = sdf_chunk
        rays_out[lo:hi] = rays_chunk
        done += hi - lo
        if done % 4096 < chunk or hi == end:
            rate = done / max(time.time() - began, 1e-9)
            log("  [pid %d] %d/%d rows (%.1f samples/s)" % (os.getpid(), done, end - start, rate))
    sdf_out.flush()
    rays_out.flush()
    del sdf_out, rays_out
    result = {"pid": os.getpid(), "start": start, "end": end, "samples": done,
              "elapsed_s": round(time.time() - began, 1), "peak_rss_mb": peak_rss_mb()}
    log("  [pid %d] range [%d,%d) done: %d samples in %.1fs (%.1f samples/s) peak_rss=%.0f MB" % (
        os.getpid(), start, end, done, result["elapsed_s"], done / max(result["elapsed_s"], 1e-9),
        result["peak_rss_mb"]))
    with open(task["result"], "w", encoding="utf-8") as fh:
        json.dump(result, fh)
    return 0


def split_ranges(n, workers):
    workers = max(1, min(int(workers), max(n, 1)))
    step = (n + workers - 1) // workers
    return [(lo, min(lo + step, n)) for lo in range(0, n, step)]


def build_split(split, src_npz, out_dir, tmp_dir, scene, workers, chunk):
    began = time.time()
    patches_npy = os.path.join(tmp_dir, "%s_patches.npy" % split)
    extract_patches(src_npz, patches_npy)
    source = np.load(patches_npy, mmap_mode="r")
    n = int(source.shape[0])
    if source.dtype != np.uint8 or source.shape[1:] != (scene["patch_size"], scene["patch_size"]):
        raise SystemExit("unexpected patches layout %r %r in %s" % (source.dtype, source.shape, src_npz))
    log("[%s] source %s: patches %s %r -> %d rows, extracted in %.1fs" % (
        split, os.path.basename(src_npz), source.dtype, source.shape, n, time.time() - began))

    sdf_npy = os.path.join(tmp_dir, "%s_sdf.npy" % split)
    rays_npy = os.path.join(tmp_dir, "%s_rays.npy" % split)
    sdf_shape = (n, scene["patch_size"], scene["patch_size"])
    rays_shape = (n, scene["num_rays"])
    sdf_mm = open_memmap(sdf_npy, mode="w+", dtype=np.uint8, shape=sdf_shape)
    rays_mm = open_memmap(rays_npy, mode="w+", dtype=np.float32, shape=rays_shape)
    del sdf_mm, rays_mm

    ranges = split_ranges(n, workers)
    log("[%s] filling %d rows with %d worker processes, chunk=%d" % (split, n, len(ranges), chunk))
    procs = []
    for i, (lo, hi) in enumerate(ranges):
        if i:
            time.sleep(0.5)
        spec = {"patches_npy": patches_npy, "sdf_npy": sdf_npy, "rays_npy": rays_npy,
                "sdf_shape": list(sdf_shape), "rays_shape": list(rays_shape), "start": lo, "end": hi,
                "chunk": chunk, "scene": scene,
                "result": os.path.join(tmp_dir, "%s_w%d.json" % (split, i))}
        spec_path = os.path.join(tmp_dir, "%s_w%d_spec.json" % (split, i))
        with open(spec_path, "w", encoding="utf-8") as fh:
            json.dump(spec, fh)
        log_path = os.path.join(tmp_dir, "%s_w%d.log" % (split, i))
        handle = open(log_path, "w", encoding="utf-8")
        proc = subprocess.Popen(
            [sys.executable, "-u", os.path.abspath(__file__), "--worker-spec", spec_path],
            stdout=handle, stderr=subprocess.STDOUT, cwd=PROJECT_ROOT)
        procs.append({"proc": proc, "handle": handle, "result": spec["result"], "log": log_path})
    worker_stats = []
    for entry in procs:
        code = entry["proc"].wait()
        entry["handle"].close()
        if code != 0 or not os.path.exists(entry["result"]):
            raise SystemExit("worker failed (exit %d), see %s" % (code, entry["log"]))
        with open(entry["result"], "r", encoding="utf-8") as fh:
            worker_stats.append(json.load(fh))
    fill_s = time.time() - began

    sdf_mm = open_memmap(sdf_npy, mode="r", dtype=np.uint8, shape=sdf_shape)
    rays_mm = open_memmap(rays_npy, mode="r", dtype=np.float32, shape=rays_shape)
    zero = 0
    sdf_max = 0
    for lo in range(0, n, 4096):
        hi = min(lo + 4096, n)
        block = np.asarray(sdf_mm[lo:hi])
        zero += int(np.count_nonzero(block == 0))
        sdf_max = max(sdf_max, int(block.max()))
    ray_stats = dict(min=float(rays_mm.min()), max=float(rays_mm.max()),
                     p50=float(np.percentile(np.asarray(rays_mm[::7]), 50)),
                     zero_rays=int(np.count_nonzero(np.asarray(rays_mm) == 0)))

    npz_path = os.path.join(out_dir, "%s_features.npz" % split)
    log("[%s] packing %s (streaming, %.1f MB of sdf + %.1f MB of rays)" % (
        split, os.path.basename(npz_path), n * sdf_shape[1] * sdf_shape[2] / (1024.0 ** 2),
        n * rays_shape[1] * 4 / (1024.0 ** 2)))
    write_npz(npz_path, {"sdf": sdf_mm, "rays": rays_mm})
    del sdf_mm, rays_mm
    elapsed = time.time() - began
    layout = describe_npz(npz_path)
    assert layout["sdf"][1][0] == n and layout["rays"][1][0] == n, (layout, n)
    log("[%s] wrote %s in %.1fs: n=%d (source n=%d) throughput=%.1f samples/s size=%.1f MB" % (
        split, os.path.basename(npz_path), elapsed, layout["sdf"][1][0], n, n / max(elapsed, 1e-9),
        os.path.getsize(npz_path) / (1024.0 ** 2)))
    for key, (dtype, shape, raw) in sorted(layout.items()):
        log("    %-5s %-9s %-18r raw=%.1f MB" % (key, dtype, shape, raw / (1024.0 ** 2)))
    return {
        "source": os.path.basename(src_npz),
        "n": n,
        "elapsed_s": round(elapsed, 1),
        "fill_s": round(fill_s, 1),
        "throughput_samples_per_s": round(n / max(elapsed, 1e-9), 1),
        "npz": os.path.basename(npz_path),
        "npz_mb": round(os.path.getsize(npz_path) / (1024.0 ** 2), 1),
        "sdf": {"dtype": str(layout["sdf"][0]), "shape": list(layout["sdf"][1]),
                "zero_fraction": round(zero / float(n * sdf_shape[1] * sdf_shape[2]), 5),
                "max": sdf_max, "clip_cells": scene["sdf_clip_cells"]},
        "rays": {"dtype": str(layout["rays"][0]), "shape": list(layout["rays"][1]), **ray_stats},
        "workers": worker_stats,
    }


def scene_config(cfg):
    """Scene constants for the cache, read from the library config plus tool defaults.

    iris_region/ray_center/config.json carries the flat training keys the network needs
    (patch_size, num_rays, origin). Cache locations, worker count and the sdf clip are
    dataset-side choices, so they live in DEFAULT_DATA instead of a second config file.
    """
    merged = dict(DEFAULT_DATA)
    for key in ("patch_size", "num_rays", "origin", "sdf_clip_cells"):
        if key in cfg:
            merged[key] = cfg[key]
        elif key in cfg.get("data", {}):
            merged[key] = cfg["data"][key]
    missing = [key for key in ("patch_size", "num_rays", "origin") if key not in merged]
    if missing:
        raise SystemExit("config is missing %s" % ", ".join(missing))
    return merged


def main():
    ap = argparse.ArgumentParser(description="Build ray feature sidecar caches for the iris splits")
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--split", default="all", help="all | train | val | test | comma list")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--chunk", type=int, default=512)
    ap.add_argument("--source-dir", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--worker-spec", default=None, help="internal: fill one row range")
    args = ap.parse_args()

    if args.worker_spec:
        with open(args.worker_spec, "r", encoding="utf-8") as fh:
            return fill_range(json.load(fh))

    config_path = args.config if os.path.isabs(args.config) else resolve_path(args.config)
    with open(config_path, "r", encoding="utf-8") as fh:
        cfg = json.load(fh)
    data_cfg = scene_config(cfg)
    workers = int(args.workers or data_cfg["workers"])
    source_dir = resolve_path(args.source_dir) if args.source_dir else resolve_path(data_cfg["source_dir"])
    out_dir = resolve_path(args.out_dir) if args.out_dir else resolve_path(data_cfg["output_dir"])
    tmp_dir = os.path.join(out_dir, "_tmp")
    os.makedirs(out_dir, exist_ok=True)
    if os.path.isdir(tmp_dir):
        for stale in glob.glob(os.path.join(tmp_dir, "*")):
            try:
                os.remove(stale)
            except OSError:
                pass
    os.makedirs(tmp_dir, exist_ok=True)
    scene = {"patch_size": int(data_cfg["patch_size"]), "num_rays": int(data_cfg["num_rays"]),
             "origin": [float(v) for v in data_cfg["origin"]], "sdf_clip_cells": int(data_cfg["sdf_clip_cells"])}

    wanted = SPLIT_NAMES if args.split == "all" else tuple(s.strip() for s in args.split.split(",") if s.strip())
    for s in wanted:
        if s not in SPLIT_NAMES:
            raise SystemExit("unknown split %r" % s)

    log("interpreter=%s" % sys.executable)
    log("source_dir=%s out_dir=%s workers=%d chunk=%d" % (source_dir, out_dir, workers, args.chunk))
    summary_path = os.path.join(out_dir, "features_summary.json")
    summary = {"script": "tools/build_ray_features.py", "source_dir": source_dir,
               "derivation": "sdf and rays are pure functions of the source patches; patches and labels are not copied",
               "config": {"patch_size": scene["patch_size"], "num_rays": scene["num_rays"],
                          "origin": scene["origin"], "sdf_clip_cells": scene["sdf_clip_cells"],
                          "workers": workers, "chunk": args.chunk},
               "splits": {}}
    if os.path.exists(summary_path):
        try:
            with open(summary_path, "r", encoding="utf-8") as fh:
                previous = json.load(fh)
            summary["splits"] = previous.get("splits", {})
        except (ValueError, OSError):
            pass

    try:
        for split in wanted:
            src_npz = os.path.join(source_dir, "%s_iris.npz" % split)
            if not os.path.exists(src_npz):
                raise SystemExit("missing source %s" % src_npz)
            summary["splits"][split] = build_split(split, src_npz, out_dir, tmp_dir, scene, workers, args.chunk)
            with open(summary_path, "w", encoding="utf-8") as fh:
                json.dump(summary, fh, indent=2, ensure_ascii=False)
    finally:
        for path in glob.glob(os.path.join(tmp_dir, "*")):
            try:
                os.remove(path)
            except OSError:
                pass
        try:
            os.rmdir(tmp_dir)
        except OSError:
            pass

    log("summary: %s" % summary_path)
    log("parent peak RSS: %.0f MB" % peak_rss_mb())
    return 0


if __name__ == "__main__":
    sys.exit(main())
