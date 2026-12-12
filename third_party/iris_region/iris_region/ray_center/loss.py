"""Ray-centre training loss.

    L_total = lambda_param L_param + lambda_iou L_iou + lambda_coll L_coll
              + lambda_ctr L_ctr + w_geo L_geo + w_dir L_dir

The first four terms are the original iris_loss terms: smooth-L1 centre + MSE axes +
(1 - cos angle), soft-mask IoU against a detached target mask, the linear pixel collision
count, and the patch-centre inclusion penalty. They act on out_to_vector(out), i.e. on the
argmax-ray centre, which is the inference convention, and they are the only terms that
receive the original lambdas.

L_geo and L_dir are stacked on top and are the only terms that read or weight pi: every
candidate centre is pulled towards free space through the distance field and the ellipse
template points, and the ray logits are pushed towards the ray that carries the label
centre. loss.scales divides the three raw geometric magnitudes only; the original four
keep their own lambdas.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..common.ellipse import (ellipse_template_points, render_soft_ellipse_mask,
                              sample_scalar, unit_ellipse_template)
from .features import direction_target
from .model import out_to_vector

DEFAULT_SAMPLE_RADII = (0.0, 0.6, 1.0)
DEFAULT_SAMPLE_COUNTS = (1, 16, 32)

PATCH_SIZE = 128
"""iris_terms renders its masks at this patch size, so the centre it enforces is (64, 64)."""


def iris_terms(preds, targets, patches, grid_x, grid_y, temperature=10.0):
    """The four original iris_loss terms, unweighted, with the original formulas.

    preds/targets are (B,6) in [dx, dy, a, b, sin, cos]; patches is the occupancy
    (B,1,H,W). Every expression below matches scripts/train/train_neural_iris.py::iris_loss
    term for term, with only the mask temperature passed explicitly so the config can
    drive it.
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
    center_constraint_penalty = F.relu(dist_metric - 1.0)
    loss_center_constraint = center_constraint_penalty.mean()

    pred_mask = render_soft_ellipse_mask(preds, grid_x, grid_y, size=PATCH_SIZE,
                                        temperature=temperature)
    with torch.no_grad():
        target_mask = render_soft_ellipse_mask(targets, grid_x, grid_y, size=PATCH_SIZE,
                                              temperature=temperature)

    intersection = (pred_mask * target_mask).sum(dim=(1, 2))
    union = pred_mask.sum(dim=(1, 2)) + target_mask.sum(dim=(1, 2)) - intersection
    iou = (intersection + 1e-6) / (union + 1e-6)
    loss_iou = 1.0 - iou.mean()

    obs_mask = patches.squeeze(1)
    collision = pred_mask * obs_mask
    obs_count = collision.sum(dim=(1, 2))

    # Keep the collision loss linear to avoid unstable gradients from a squared penalty.
    loss_coll = obs_count.mean()

    with torch.no_grad():
        collision_pixels = (collision > 0.5).float().sum(dim=(1, 2)).mean()
    return {"param": loss_param, "iou": loss_iou, "coll": loss_coll,
            "ctr": loss_center_constraint, "collision_pixels": collision_pixels}


class RayCenterLoss(nn.Module):
    """cfg is the loss block of iris_region/ray_center/config.json (train.loss)."""

    def __init__(self, cfg):
        super().__init__()
        c = dict(cfg or {})
        self.lambda_param = float(c.get("lambda_param", 10.0))
        self.lambda_iou = float(c.get("lambda_iou", 5.0))
        self.lambda_coll = float(c.get("lambda_coll", 2.0))
        self.lambda_ctr = float(c.get("lambda_ctr", 5.0))
        self.w_geo = float(c.get("w_geo", 1.0))
        self.w_dir = float(c.get("w_dir", 1.0))
        self.w_dist = float(c.get("w_dist", 1.0))
        self.w_safe = float(c.get("w_safe", 1.0))
        self.w_area = float(c.get("w_area", 0.05))
        self.d_max = float(c.get("d_max_cells", 6.0))
        self.d_margin = float(c.get("d_margin_cells", 1.0))
        self.area_eps = float(c.get("area_eps", 1e-6))
        self.mask_temperature = float(c.get("mask_temperature", 10.0))
        scales = c.get("scales", {}) or {}
        self.s_dist = float(scales.get("dist", 1.0))
        self.s_safe = float(scales.get("safe", 1.0))
        self.s_area = float(scales.get("area", 1.0))
        self.register_buffer(
            "template",
            unit_ellipse_template(c.get("ellipse_samples_radii", DEFAULT_SAMPLE_RADII),
                                  c.get("ellipse_samples_counts", DEFAULT_SAMPLE_COUNTS)),
            persistent=False)

    def forward(self, out, batch):
        occupancy, sdf = batch["occ"], batch["sdf"]
        labels = batch["labels"]
        grid_x, grid_y = batch["grid_x"], batch["grid_y"]
        cand, pi = out["cand"], out["pi"]
        a, b, theta = out["a"], out["b"], out["theta"]

        # ----------------------------------------------- original iris_loss, four terms
        vec = out_to_vector(out)
        base = iris_terms(vec, labels, occupancy, grid_x, grid_y, self.mask_temperature)
        t_param = self.lambda_param * base["param"]
        t_iou = self.lambda_iou * base["iou"]
        t_coll = self.lambda_coll * base["coll"]
        t_ctr = self.lambda_ctr * base["ctr"]

        # ----------------------------------------------------- L_geo: pi-weighted terms
        dist_raw = torch.clamp(sample_scalar(sdf, cand), min=0.0, max=self.d_max)   # (B,R)
        term_dist = (pi * (-dist_raw / self.s_dist)).sum(dim=1).mean() * self.w_dist

        points = ellipse_template_points(cand, a, b, theta, self.template)         # (B,R,K,2)
        s_ell = sample_scalar(sdf, points)                                        # (B,R,K)
        safe_raw = (torch.clamp(self.d_margin - s_ell, min=0.0) ** 2).mean(dim=-1)  # (B,R)
        term_safe = (pi * (safe_raw / self.s_safe)).sum(dim=1).mean() * self.w_safe

        area = math.pi * a * b
        area_raw = -torch.log(area + self.area_eps)                               # (B,)
        term_area = (pi.sum(dim=1) * (area_raw / self.s_area)).mean() * self.w_area

        geo_raw = term_dist + term_safe + term_area
        t_geo = self.w_geo * geo_raw

        # ------------------------------------------------------- L_dir: label ray target
        origin = torch.as_tensor(out["origin"], dtype=cand.dtype, device=cand.device)
        origin = origin.reshape(-1, 2)
        label_center = origin + labels[:, 0:2]
        j_star, _alpha_star = direction_target(label_center, out["dirs"], out["d_eff"], origin)
        log_pi = torch.log(pi.clamp_min(1e-12))
        dir_raw = -log_pi.gather(1, j_star.unsqueeze(1)).squeeze(1).mean()
        t_dir = self.w_dir * dir_raw

        total = t_param + t_iou + t_coll + t_ctr + t_geo + t_dir

        with torch.no_grad():
            entropy = -(pi.clamp_min(1e-9).log() * pi).sum(dim=1).mean()
            clearance = sample_scalar(sdf, out["center"]).mean()
            logs = {
                "total": float(total),
                "param": float(t_param),
                "iou": float(t_iou),
                "coll": float(t_coll),
                "ctr": float(t_ctr),
                "geo": float(t_geo),
                "dir": float(t_dir),
                "raw_param": float(base["param"]),
                "raw_iou": float(base["iou"]),
                "raw_coll": float(base["coll"]),
                "raw_ctr": float(base["ctr"]),
                "raw_geo": float(geo_raw),
                "raw_dir": float(dir_raw),
                "geo_dist_term": float(term_dist),
                "geo_safe_term": float(term_safe),
                "geo_area_term": float(term_area),
                "raw_dist": float((dist_raw * pi).sum(dim=1).mean()),
                "raw_safe": float((safe_raw * pi).sum(dim=1).mean()),
                "raw_area": float(area_raw.mean()),
                "pi_entropy": float(entropy),
                "pi_max": float(pi.max(dim=1).values.mean()),
                "area_mean": float(area.mean()),
                "center_clearance_mean": float(clearance),
                "collision_pixels": float(base["collision_pixels"]),
            }
        return total, logs
