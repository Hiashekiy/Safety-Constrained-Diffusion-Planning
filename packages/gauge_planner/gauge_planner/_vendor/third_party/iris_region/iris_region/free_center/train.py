"""free_center training entry, driven by iris_region/free_center/config.json.

Only what this algorithm needs: the occupancy patch, FreeCenterNet, and the four-term
iris loss. Everything else (mask rendering, metrics) comes from iris_region.common.

    python -m iris_region train --algorithm free_center --config iris_region/free_center/config.json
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
import torch.nn.functional as F
import torch.optim as optim

from ..common.ellipse import render_soft_ellipse_mask
from ..common.metrics import ellipse_errors, ellipse_iou, make_grid
from .model import FreeCenterNet

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEFAULT_CONFIG = os.path.join(_ROOT, "iris_region", "free_center", "config.json")


def iris_loss(preds, targets, patches, grid_x, grid_y, lambda_param=10.0, lambda_iou=5.0,
              lambda_coll=2.0, lambda_ctr=5.0, temperature=10.0):
    """The four-term free-centre loss.

    A larger lambda_param keeps centre, shape and orientation regression stable early in
    training, a larger lambda_iou improves overlap with the target ellipse,
    lambda_center_constraint penalises ellipses that fail to contain the patch centre, and
    lambda_coll charges the predicted mask for overlapping an occupied cell.
    """
    pred_center, target_center = preds[:, 0:2], targets[:, 0:2]
    pred_shape, target_shape = preds[:, 2:4], targets[:, 2:4]
    pred_angle, target_angle = preds[:, 4:6], targets[:, 4:6]

    loss_center = F.smooth_l1_loss(pred_center, target_center, reduction="mean")
    loss_shape = F.mse_loss(pred_shape, target_shape, reduction="mean")
    cos_sim = F.cosine_similarity(pred_angle, target_angle, dim=1)
    loss_angle = (1.0 - cos_sim).mean()
    loss_param = loss_center + loss_shape + loss_angle

    # Vector from the ellipse centre to the patch centre, rotated into the ellipse frame.
    dx = -preds[:, 0]
    dy = -preds[:, 1]
    a = preds[:, 2] + 1e-4
    b = preds[:, 3] + 1e-4
    sin_theta = preds[:, 4]
    cos_theta = preds[:, 5]

    v_rot_x = dx * cos_theta - dy * sin_theta
    v_rot_y = dx * sin_theta + dy * cos_theta

    dist_metric = torch.clamp((v_rot_x / a) ** 2 + (v_rot_y / b) ** 2, max=100.0)
    loss_center_constraint = F.relu(dist_metric - 1.0).mean()

    pred_mask = render_soft_ellipse_mask(preds, grid_x, grid_y, size=128, temperature=temperature)
    with torch.no_grad():
        target_mask = render_soft_ellipse_mask(targets, grid_x, grid_y, size=128,
                                              temperature=temperature)

    intersection = (pred_mask * target_mask).sum(dim=(1, 2))
    union = pred_mask.sum(dim=(1, 2)) + target_mask.sum(dim=(1, 2)) - intersection
    iou = (intersection + 1e-6) / (union + 1e-6)
    loss_iou = 1.0 - iou.mean()

    collision = pred_mask * patches.squeeze(1)
    loss_coll = collision.sum(dim=(1, 2)).mean()

    return (lambda_param * loss_param + lambda_iou * loss_iou + lambda_coll * loss_coll
            + lambda_ctr * loss_center_constraint)


def load_split(path, device):
    """(patches (N,1,128,128) uint8 on device, labels (N,6) float on device)."""
    data = np.load(path)
    patches = torch.from_numpy(np.asarray(data["patches"])).unsqueeze(1).to(device)
    labels = torch.from_numpy(np.asarray(data["labels"], dtype=np.float32)).to(device)
    return patches, labels


def score_split(model, patches, labels, grid_x, grid_y, batch_size=512):
    """Seven head-line metrics on one split, through the shared implementations."""
    model.eval()
    vectors = []
    with torch.no_grad():
        for lo in range(0, int(patches.shape[0]), int(batch_size)):
            hi = min(lo + int(batch_size), int(patches.shape[0]))
            vectors.append(model(patches[lo:hi].float()))
    preds = torch.cat(vectors, dim=0)
    errors = ellipse_errors(preds, labels)
    occupancy = patches.squeeze(1)
    iou = ellipse_iou(preds, labels, grid_x, grid_y)
    collision = (render_soft_ellipse_mask(preds, grid_x, grid_y, size=128, temperature=100.0)
                 > 0.5) & (occupancy > 0.5)
    return {
        "center_error_px": errors["center_error_px"],
        "axis_error_px": errors["axis_error_px"],
        "angle_error_deg": errors["angle_error_deg"],
        "iou_percent": float(iou.mean()) * 100.0,
        "collision_rate": float((collision.float().sum(dim=(1, 2)) > 0).float().mean()) * 100.0,
    }


def train(config_path=None, epochs=None, device=None, log=True):
    """Run training; returns the history rows and the best validation loss."""
    with open(config_path or DEFAULT_CONFIG, "r", encoding="utf-8") as handle:
        config = json.load(handle)
    train_cfg = dict(config.get("train", {}))
    loss_cfg = dict(train_cfg.get("loss", {}))

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)
    torch.manual_seed(int(train_cfg.get("seed", 0)))

    split_dir = os.path.join(_ROOT, train_cfg.get("split_dir", "data/iris-dataset/splits"))
    train_patches, train_labels = load_split(os.path.join(split_dir, "train_iris.npz"), device)
    val_patches, val_labels = load_split(os.path.join(split_dir, "val_iris.npz"), device)

    grid_x, grid_y = make_grid(int(config.get("patch_size", 128)), device=device)
    model = FreeCenterNet().to(device)
    optimizer = optim.AdamW(model.parameters(), lr=float(train_cfg.get("lr", 3e-4)),
                            weight_decay=float(train_cfg.get("weight_decay", 1e-4)))
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5,
                                                     patience=5)
    amp = bool(train_cfg.get("amp", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    run_dir = os.path.join(_ROOT, train_cfg.get("log_root", "logs/free_center_train"),
                           datetime.now().strftime("%Y%m%d_%H%M%S"))
    os.makedirs(run_dir, exist_ok=True)
    csv_path = os.path.join(run_dir, "metrics.csv")

    batch_size = int(train_cfg.get("batch_size", 512))
    total_epochs = int(epochs if epochs is not None else train_cfg.get("epochs", 100))
    grad_clip = float(train_cfg.get("grad_clip", 5.0))
    checkpoint = os.path.join(_ROOT, train_cfg.get("checkpoint", config["checkpoint"]))

    history = []
    best_val = float("inf")
    for epoch in range(1, total_epochs + 1):
        model.train()
        perm = torch.randperm(int(train_patches.shape[0]), device=device)
        running = 0.0
        for lo in range(0, int(train_patches.shape[0]), batch_size):
            index = perm[lo:lo + batch_size]
            patches = train_patches[index].float()
            labels = train_labels[index]
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=amp):
                preds = model(patches)
                loss = iris_loss(preds, labels, patches, grid_x.expand(preds.shape[0], -1, -1),
                                 grid_y.expand(preds.shape[0], -1, -1),
                                 lambda_param=float(loss_cfg.get("lambda_param", 10.0)),
                                 lambda_iou=float(loss_cfg.get("lambda_iou", 5.0)),
                                 lambda_coll=float(loss_cfg.get("lambda_coll", 2.0)),
                                 lambda_ctr=float(loss_cfg.get("lambda_ctr", 5.0)),
                                 temperature=float(loss_cfg.get("mask_temperature", 10.0)))
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
            running += float(loss) * int(patches.shape[0])

        train_loss = running / max(int(train_patches.shape[0]), 1)
        model.eval()
        val_running = 0.0
        with torch.no_grad():
            for lo in range(0, int(val_patches.shape[0]), batch_size):
                patches = val_patches[lo:lo + batch_size].float()
                labels = val_labels[lo:lo + batch_size]
                with torch.amp.autocast("cuda", enabled=amp):
                    preds = model(patches)
                    loss = iris_loss(preds, labels, patches,
                                     grid_x.expand(preds.shape[0], -1, -1),
                                     grid_y.expand(preds.shape[0], -1, -1),
                                     lambda_param=float(loss_cfg.get("lambda_param", 10.0)),
                                     lambda_iou=float(loss_cfg.get("lambda_iou", 5.0)),
                                     lambda_coll=float(loss_cfg.get("lambda_coll", 2.0)),
                                     lambda_ctr=float(loss_cfg.get("lambda_ctr", 5.0)),
                                     temperature=float(loss_cfg.get("mask_temperature", 10.0)))
                val_running += float(loss) * int(patches.shape[0])
        val_loss = val_running / max(int(val_patches.shape[0]), 1)
        scheduler.step(val_loss)

        metrics = score_split(model, val_patches, val_labels, grid_x, grid_y,
                              batch_size=int(train_cfg.get("eval_batch_size", 512)))
        row = {"epoch": epoch, "lr": optimizer.param_groups[0]["lr"],
               "train_loss": train_loss, "val_loss": val_loss}
        row.update(metrics)
        history.append(row)
        _append_row(csv_path, row)
        if log:
            print("epoch %03d/%03d lr %.6f train %.4f val %.4f center %.2f axis %.2f "
                  "angle %.2f iou %.2f%% coll %.2f%%"
                  % (epoch, total_epochs, row["lr"], train_loss, val_loss,
                     metrics["center_error_px"], metrics["axis_error_px"],
                     metrics["angle_error_deg"], metrics["iou_percent"],
                     metrics["collision_rate"]), flush=True)

        if val_loss < best_val:
            best_val = val_loss
            os.makedirs(os.path.dirname(checkpoint), exist_ok=True)
            torch.save(model.state_dict(), checkpoint)
    return {"history": history, "best_val_loss": best_val, "csv_path": csv_path,
            "checkpoint": checkpoint}


CSV_FIELDS = ("epoch", "lr", "train_loss", "val_loss", "center_error_px", "axis_error_px",
              "angle_error_deg", "iou_percent", "collision_rate")


def _append_row(csv_path, row):
    exists = os.path.exists(csv_path)
    with open(csv_path, "a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(CSV_FIELDS))
        if not exists:
            writer.writeheader()
        writer.writerow({key: row[key] for key in CSV_FIELDS})


def main(argv=None):
    parser = argparse.ArgumentParser(description="train the free-centre network")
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
