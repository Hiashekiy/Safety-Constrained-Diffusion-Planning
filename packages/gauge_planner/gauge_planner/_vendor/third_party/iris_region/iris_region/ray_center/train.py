"""ray_center training entry, driven by iris_region/ray_center/config.json.

Only what this algorithm needs: the occupancy patch, the sidecar distance field and ray
ranges, RayCenterNet, RayCenterLoss and the three reflections. Masks, metrics and the
scene geometry come from iris_region.common.

    python -m iris_region train --algorithm ray_center --config iris_region/ray_center/config.json
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from datetime import datetime

import numpy as np
import torch
import torch.optim as optim

from ..common.metrics import evaluate_predictions, make_grid
from ..common.raster import distance_field_cells
from ..common.rays import cast_rays
from .features import ray_feature_map
from .loss import RayCenterLoss
from .model import RayCenterNet, out_to_vector

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEFAULT_CONFIG = os.path.join(_ROOT, "iris_region", "ray_center", "config.json")

LOG_TERMS = ("param", "iou", "coll", "ctr", "geo", "dir")
CSV_FIELDS = (
    ["epoch", "lr", "train_total", "val_total"]
    + ["train_" + key for key in LOG_TERMS]
    + ["val_" + key for key in LOG_TERMS]
    + ["center_error_px", "center_reachable_px", "axis_error_px", "angle_error_deg",
       "iou_percent", "collision_rate", "center_safe_rate", "pi_max", "pi_entropy"]
)


# ------------------------------------------------------------------------ reflections
def flip_spec(num_rays, patch_size=128, origin=64.0):
    """Index permutations and the frame clamp for the three reflections.

    The model origin is the cell centre (64, 64) and the patch frame is [-0.5, 127.5)^2, so
    the only reflection keeping the origin fixed maps cell index j to 128 - j (not 127 - j,
    which reflects about 63.5 and moves the origin by half a cell). 128 - j is np.flip
    followed by np.roll(1); the wrapped first line images the region outside the patch, so
    it is filled with obstacles.

    A reflection of x sends phi to pi - phi, of y to -phi, and of both to phi + pi. With
    phi_k = 2*pi*k/R and R even these are index maps h: k -> (R/2 - k) mod R,
    v: k -> (-k) mod R, hv: k -> (k + R/2) mod R, so ranges_flipped[k] =
    ranges_original[perm[k]] with no interpolation. The frame exit differs by up to one
    cell under reflection, so the re-cast bound e[k] = t_exit(phi_k) - 0.5 is applied too.
    """
    k = np.arange(num_rays)
    perms = {
        "h": ((num_rays // 2 - k) % num_rays).astype(np.int64),
        "v": ((-k) % num_rays).astype(np.int64),
        "hv": ((k + num_rays // 2) % num_rays).astype(np.int64),
    }
    phi = 2.0 * np.pi * k / float(num_rays)
    ux, uy = np.cos(phi), np.sin(phi)
    lo, hi = -0.5, patch_size - 0.5
    with np.errstate(divide="ignore"):
        tx = np.where(np.abs(ux) > 1e-12,
                      np.where(ux > 0, (hi - origin) / np.abs(ux), (origin - lo) / np.abs(ux)),
                      np.inf)
        ty = np.where(np.abs(uy) > 1e-12,
                      np.where(uy > 0, (hi - origin) / np.abs(uy), (origin - lo) / np.abs(uy)),
                      np.inf)
    return {"perms": perms, "e": np.minimum(tx, ty) - 0.5}


def make_flip_state(spec, device):
    return {
        "perm_h": torch.from_numpy(spec["perms"]["h"]).to(device),
        "perm_v": torch.from_numpy(spec["perms"]["v"]).to(device),
        "perm_hv": torch.from_numpy(spec["perms"]["hv"]).to(device),
        "e": torch.from_numpy(spec["e"].astype(np.float32)).to(device),
    }


def flip_batch(occupancy, sdf, ranges, labels, horizontal, vertical, state):
    """Reflect a batch: occupancy (B,1,H,W), sdf (B,1,H,W), ranges (B,R), labels (B,6)."""
    if not horizontal and not vertical:
        return occupancy, sdf, ranges, labels
    if horizontal:
        occupancy = torch.roll(torch.flip(occupancy, dims=[3]), 1, dims=[3])
        sdf = torch.roll(torch.flip(sdf, dims=[3]), 1, dims=[3])
        occupancy[..., 0] = 1.0
        sdf[..., 0] = 0.0
    if vertical:
        occupancy = torch.roll(torch.flip(occupancy, dims=[2]), 1, dims=[2])
        sdf = torch.roll(torch.flip(sdf, dims=[2]), 1, dims=[2])
        occupancy[..., 0, :] = 1.0
        sdf[..., 0, :] = 0.0
    perm = state["perm_hv"] if (horizontal and vertical) else (
        state["perm_h"] if horizontal else state["perm_v"])
    ranges = torch.minimum(ranges[:, perm], state["e"])
    labels = labels.clone()
    if horizontal:
        labels[:, 0] = -labels[:, 0]
        labels[:, 5] = -labels[:, 5]
    if vertical:
        labels[:, 1] = -labels[:, 1]
        labels[:, 4] = -labels[:, 4]
    return occupancy, sdf, ranges, labels


# ------------------------------------------------------------------------------- data
def load_split(split, split_dir, cache_dir, device, num_rays, origin, clip_cells,
               patch_size=128):
    """One split as tensors, with the sidecar distance field and ray ranges.

    The sidecar cache is used when it exists and matches the ray count; otherwise the
    distance field and the ranges are recomputed from the patches with the library.
    """
    source = np.load(os.path.join(split_dir, "%s_iris.npz" % split))
    patches = np.asarray(source["patches"])
    labels = np.asarray(source["labels"], dtype=np.float32)
    count = int(patches.shape[0])

    cache_path = os.path.join(cache_dir, "%s_features.npz" % split)
    sdf = rays = None
    if os.path.isfile(cache_path):
        cache = np.load(cache_path)
        if "sdf" in cache and "rays" in cache and int(cache["rays"].shape[1]) == int(num_rays):
            sdf = np.asarray(cache["sdf"])
            rays = np.asarray(cache["rays"], dtype=np.float32)
    if sdf is None:
        sdf = np.empty((count, patch_size, patch_size), dtype=np.uint8)
        rays = np.empty((count, int(num_rays)), dtype=np.float32)
        for index in range(count):
            sdf[index] = np.clip(distance_field_cells(patches[index], clip_cells),
                                 0.0, clip_cells).astype(np.uint8)
            _dirs, found = cast_rays(patches[index], origin=origin, num_rays=num_rays)
            rays[index] = found.astype(np.float32)

    return {
        "n": count,
        "patches": torch.from_numpy(patches),
        "sdf": torch.from_numpy(sdf),
        "rays": torch.from_numpy(rays),
        "labels": torch.from_numpy(labels).to(device),
        "device": device,
    }


def _batch_tensors(split, index, device):
    count = int(index.numel())
    occupancy = split["patches"][index].to(device, non_blocking=True).float().unsqueeze(1)
    sdf = split["sdf"][index].to(device, non_blocking=True).float().unsqueeze(1)
    return occupancy, sdf, split["rays"][index].to(device, non_blocking=True), \
        split["labels"][index], count


# ----------------------------------------------------------------------------- epochs
def train_epoch(model, criterion, optimizer, scaler, split, device, grid_x, grid_y,
                batch_size, grad_clip, num_rays, flip_state=None, amp=True):
    total = split["n"]
    acc = {key: 0.0 for key in ("total",) + LOG_TERMS}
    seen = 0
    model.train()
    perm = torch.randperm(total)
    for lo in range(0, total, batch_size):
        index = perm[lo:lo + batch_size]
        occupancy, sdf, ranges, labels, count = _batch_tensors(split, index, device)
        if flip_state is not None:
            horizontal = bool(torch.rand(1).item() < 0.5)
            vertical = bool(torch.rand(1).item() < 0.5)
            occupancy, sdf, ranges, labels = flip_batch(occupancy, sdf, ranges, labels,
                                                        horizontal, vertical, flip_state)
        gx = grid_x.expand(count, -1, -1)
        gy = grid_y.expand(count, -1, -1)
        dirs = model.ray_dirs.reshape(1, num_rays, 2).expand(count, -1, -1)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=amp):
            feats = ray_feature_map(dirs, ranges, gx, gy)
            out = model(occupancy, feats, ranges)
            loss, logs = criterion(out, {"occ": occupancy, "sdf": sdf, "labels": labels,
                                         "grid_x": gx, "grid_y": gy})
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()

        for key in acc:
            acc[key] += logs[key] * count
        seen += count
    return {key: value / max(seen, 1) for key, value in acc.items()}


def val_epoch(model, criterion, split, device, grid_x, grid_y, batch_size, num_rays, amp=True):
    total = split["n"]
    acc = {key: 0.0 for key in ("total",) + LOG_TERMS}
    seen = 0
    pi_max = 0.0
    pi_entropy = 0.0
    vectors = []
    model.eval()
    with torch.no_grad():
        for lo in range(0, total, batch_size):
            index = torch.arange(lo, min(lo + batch_size, total))
            occupancy, sdf, ranges, labels, count = _batch_tensors(split, index, device)
            gx = grid_x.expand(count, -1, -1)
            gy = grid_y.expand(count, -1, -1)
            dirs = model.ray_dirs.reshape(1, num_rays, 2).expand(count, -1, -1)
            with torch.amp.autocast("cuda", enabled=amp):
                feats = ray_feature_map(dirs, ranges, gx, gy)
                out = model(occupancy, feats, ranges)
                _loss, logs = criterion(out, {"occ": occupancy, "sdf": sdf, "labels": labels,
                                              "grid_x": gx, "grid_y": gy})
            for key in acc:
                acc[key] += logs[key] * count
            pi_max += logs["pi_max"] * count
            pi_entropy += logs["pi_entropy"] * count
            seen += count
            vectors.append(out_to_vector(out).float())
    return ({key: value / max(seen, 1) for key, value in acc.items()},
            pi_max / max(seen, 1), pi_entropy / max(seen, 1), torch.cat(vectors, dim=0))


# ------------------------------------------------------------------------------- train
def train(config_path=None, epochs=None, device=None, log=True):
    with open(config_path or DEFAULT_CONFIG, "r", encoding="utf-8") as handle:
        config = json.load(handle)
    train_cfg = dict(config.get("train", {}))
    loss_cfg = dict(train_cfg.get("loss", {}))
    patch_size = int(config.get("patch_size", 128))
    num_rays = int(config.get("num_rays", 32))
    origin = tuple(float(v) for v in config.get("origin", [patch_size / 2.0] * 2))
    clip_cells = int(train_cfg.get("sdf_clip_cells", 60))

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)
    torch.manual_seed(int(train_cfg.get("seed", 0)))

    split_dir = os.path.join(_ROOT, train_cfg.get("split_dir", "data/iris-dataset/splits"))
    cache_dir = os.path.join(_ROOT, train_cfg.get("cache_dir", "data/ray-cache"))
    train_split = load_split("train", split_dir, cache_dir, device, num_rays, origin, clip_cells,
                             patch_size)
    val_split = load_split("val", split_dir, cache_dir, device, num_rays, origin, clip_cells,
                           patch_size)

    model = RayCenterNet(num_rays=num_rays, patch_size=patch_size).to(device)
    model.ray_margin_cells = float(config.get("ray_margin_cells", 1.0))
    criterion = RayCenterLoss(loss_cfg).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=float(train_cfg.get("lr", 3e-4)),
                            weight_decay=float(train_cfg.get("weight_decay", 1e-4)))
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5,
                                                     patience=5)
    amp = bool(train_cfg.get("amp", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    flip_state = None
    if bool(train_cfg.get("flip", True)):
        flip_state = make_flip_state(flip_spec(num_rays, patch_size, origin[0]), device)

    grid_x, grid_y = make_grid(patch_size, device=device)
    run_dir = os.path.join(_ROOT, train_cfg.get("log_root", "logs/ray_center_train"),
                           datetime.now().strftime("%Y%m%d_%H%M%S"))
    os.makedirs(run_dir, exist_ok=True)
    csv_path = os.path.join(run_dir, "metrics.csv")

    batch_size = int(train_cfg.get("batch_size", 128))
    eval_batch = int(train_cfg.get("eval_batch_size", 256))
    grad_clip = float(train_cfg.get("grad_clip", 5.0))
    total_epochs = int(epochs if epochs is not None else train_cfg.get("epochs", 200))
    checkpoint = os.path.join(_ROOT, train_cfg.get("checkpoint", config["checkpoint"]))
    save_every = int(train_cfg.get("save_every", 10))

    history = []
    best_val = float("inf")
    for epoch in range(1, total_epochs + 1):
        train_logs = train_epoch(model, criterion, optimizer, scaler, train_split, device,
                                 grid_x, grid_y, batch_size, grad_clip, num_rays,
                                 flip_state=flip_state, amp=amp)
        val_logs, pi_max, pi_entropy, vectors = val_epoch(
            model, criterion, val_split, device, grid_x, grid_y, eval_batch, num_rays, amp=amp)
        scheduler.step(val_logs["total"])

        occupancy = val_split["patches"]
        metrics = evaluate_predictions(vectors, val_split["labels"], occupancy, grid_x, grid_y,
                                       chunk=eval_batch, patch_size=patch_size)
        row = {"epoch": epoch, "lr": optimizer.param_groups[0]["lr"],
               "train_total": train_logs["total"], "val_total": val_logs["total"],
               "pi_max": pi_max, "pi_entropy": pi_entropy}
        row.update({"train_" + key: train_logs[key] for key in LOG_TERMS})
        row.update({"val_" + key: val_logs[key] for key in LOG_TERMS})
        row.update(metrics)
        history.append(row)
        _append_row(csv_path, row)
        if log:
            print("epoch %03d/%03d lr %.6f train %.3f val %.3f center %.2f axis %.2f "
                  "angle %.2f iou %.2f%% coll %.2f%% pi_max %.3f"
                  % (epoch, total_epochs, row["lr"], row["train_total"], row["val_total"],
                     metrics["center_error_px"], metrics["axis_error_px"],
                     metrics["angle_error_deg"], metrics["iou_percent"],
                     metrics["collision_rate"], pi_max), flush=True)

        if val_logs["total"] < best_val:
            best_val = val_logs["total"]
            os.makedirs(os.path.dirname(checkpoint), exist_ok=True)
            torch.save(model.state_dict(), checkpoint)
        if save_every and epoch % save_every == 0:
            last = os.path.join(_ROOT, train_cfg.get("last_checkpoint",
                                                     "models/ray_center_last.pth"))
            os.makedirs(os.path.dirname(last), exist_ok=True)
            torch.save(model.state_dict(), last)
    return {"history": history, "best_val_loss": best_val, "csv_path": csv_path,
            "checkpoint": checkpoint}


def _append_row(csv_path, row):
    exists = os.path.exists(csv_path)
    with open(csv_path, "a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(CSV_FIELDS))
        if not exists:
            writer.writeheader()
        writer.writerow({key: row[key] for key in CSV_FIELDS})


def main(argv=None):
    parser = argparse.ArgumentParser(description="train the ray-centre network")
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--device", default=None)
    args = parser.parse_args(argv)
    result = train(config_path=args.config, epochs=args.epochs, device=args.device)
    print("best validation loss %.4f, checkpoint %s" % (result["best_val_loss"],
                                                        result["checkpoint"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
