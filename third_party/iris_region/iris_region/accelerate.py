"""Batch acceleration and trajectory patch extraction.

Three switches drive the speed, and each one is read from the accelerate block of the
algorithm's config.json (contract section 5):

* batch_size -- patches per forward pass;
* ray_workers -- threads casting the supercover rays. The rays are pure NumPy, but
  measured on 256 patches the thread pool is slower than a serial loop (0.1057 s vs
  0.095 s), so the default is 1 and the switch only pays off when a caller has already
  saturated the cores elsewhere;
* half_precision -- torch.autocast(float16) on a CUDA device. On CPU half precision is
  neither faster nor well supported, so the flag is ignored there and the predictor stays
  in float32; Predictor reports the effective setting.

The trajectory entry also lives here: it turns one map plus N station positions into N
network patches and one metres-per-patch-cell scale.
"""
from __future__ import annotations

import contextlib
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .common.rays import cast_rays
from .common.raster import resample_occupancy_patch

DEFAULT_BATCH_SIZE = 256
DEFAULT_RAY_WORKERS = 1


def resolve_batch_size(value, total):
    """Clamp a requested batch size to [1, total]; None falls back to the default."""
    total = int(total)
    if total <= 0:
        return 0
    size = DEFAULT_BATCH_SIZE if value is None else int(value)
    if size <= 0:
        raise ValueError("batch_size must be positive, got %r" % (value,))
    return max(1, min(size, total))


def iter_chunks(total, batch_size):
    """Yield (lo, hi) index pairs covering range(total) in batch_size steps."""
    total = int(total)
    step = int(batch_size)
    if step <= 0:
        raise ValueError("batch_size must be positive, got %r" % (batch_size,))
    for lo in range(0, total, step):
        yield lo, min(lo + step, total)


def resolve_ray_workers(value):
    """Clamp a requested thread count to [1, cpu_count]; None uses the default."""
    if value is None:
        return DEFAULT_RAY_WORKERS
    workers = int(value)
    if workers < 1:
        raise ValueError("ray_workers must be at least 1, got %r" % (value,))
    return min(workers, max(1, os.cpu_count() or 1))


def cast_ranges_stack(occupancy_stack, origin=(64.0, 64.0), num_rays=32, angle_offset=0.0,
                      workers=None):
    """(N,H,W) occupancy -> (N,R) float32 ranges, cast on a thread pool.

    cast_rays is NumPy scalar work, so it releases the GIL and the rows are independent;
    the result per row is identical to a serial loop, which the tests check.
    """
    stack = np.asarray(occupancy_stack)
    if stack.ndim != 3:
        raise ValueError("occupancy stack must be 3-D, got shape %r" % (stack.shape,))
    count = stack.shape[0]
    ranges = np.empty((count, int(num_rays)), dtype=np.float32)
    if count == 0:
        return ranges

    def _cast(index):
        _dirs, found = cast_rays(stack[index], origin=origin, num_rays=num_rays,
                                 angle_offset=angle_offset)
        return index, found.astype(np.float32)

    thread_count = resolve_ray_workers(workers)
    if thread_count == 1 or count == 1:
        for index in range(count):
            ranges[index] = _cast(index)[1]
        return ranges

    with ThreadPoolExecutor(max_workers=min(thread_count, count)) as pool:
        for index, found in pool.map(_cast, range(count)):
            ranges[index] = found
    return ranges


def autocast_context(device, half_precision):
    """torch.autocast(float16) when asked for and the device is CUDA, else a no-op."""
    if half_precision and str(device).split(":")[0] == "cuda":
        import torch

        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return contextlib.nullcontext()


def effective_half_precision(device, half_precision):
    """The flag the predictor will actually honour on this device."""
    return bool(half_precision) and str(device).split(":")[0] == "cuda"


def metres_per_patch_cell(crop_metres, patch_size):
    """Metres one patch cell covers when a crop of 2*crop_metres maps onto patch_size cells.

    crop_metres is the half extent in metres, i.e. the crop is 2*crop_metres wide, which
    keeps the station exactly on patch coordinate patch_size/2.
    """
    crop = float(crop_metres)
    if crop <= 0.0:
        raise ValueError("crop_metres must be positive, got %r" % (crop_metres,))
    return 2.0 * crop / float(patch_size)


def sample_trajectory_patches(occupancy, positions_metres, resolution_metres_per_cell,
                              crop_metres, patch_size=128, mode="bilinear"):
    """(N,H,W) uint8 patches, one per station, plus the metres-per-patch-cell scale.

    A station at metres p sits at map cell p / resolution, which is where the patch centre
    lands; the patch spans 2*crop_metres / resolution map cells around it and is resampled
    to patch_size cells. Outside the map counts as occupied.
    """
    occ = np.asarray(occupancy)
    if occ.ndim != 2:
        raise ValueError("occupancy must be 2-D, got shape %r" % (occ.shape,))
    resolution = float(resolution_metres_per_cell)
    if resolution <= 0.0:
        raise ValueError("resolution_metres_per_cell must be positive, got %r"
                         % (resolution_metres_per_cell,))

    positions = np.asarray(positions_metres, dtype=float)
    if positions.ndim == 1:
        positions = positions.reshape(1, -1)
    if positions.ndim != 2 or positions.shape[1] != 2:
        raise ValueError("positions_metres must be (N, 2), got shape %r" % (positions.shape,))

    window_cells = 2.0 * float(crop_metres) / resolution
    size = int(patch_size)
    patches = np.empty((positions.shape[0], size, size), dtype=np.uint8)
    for index in range(positions.shape[0]):
        patches[index] = resample_occupancy_patch(
            occ,
            positions[index, 0] / resolution,
            positions[index, 1] / resolution,
            window_cells,
            size=size,
            mode=mode,
        )
    return patches, metres_per_patch_cell(crop_metres, size)
