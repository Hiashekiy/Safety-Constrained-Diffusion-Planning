"""Ray-centre network: a four-channel resnet18 over ray features plus ray ranges.

The ellipse centre is restricted to one ray: center = cand[argmax(pi)], never an
expectation. The module graph and the state-dict key names match the checkpoint
models/ray_center.pth, which is a copy of the historical
models/ray_ellipse_net_safe.pth, so loading needs no remapping.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models

from .features import cand_centers, d_eff_from_ranges


def out_to_vector(out):
    """Model dict -> (B, 6) in [dx, dy, a, b, sin, cos] (offsets from the origin).

    The layout matches common.ellipse.ellipse_from_vector, so the renderer and the
    metrics read a ray-centre prediction exactly like a free-centre one.
    """
    center = out["center"]
    origin = torch.as_tensor(out["origin"], dtype=center.dtype, device=center.device)
    dxdy = center - origin.reshape(-1, 2)
    B = center.shape[0]
    return torch.cat([dxdy,
                      out["a"].reshape(B, 1),
                      out["b"].reshape(B, 1),
                      out["sin"].reshape(B, 1),
                      out["cos"].reshape(B, 1)], dim=1)


class RayCenterNet(nn.Module):
    """Occupancy + ray features -> ray scores, arc fraction and ellipse shape."""

    ray_margin_cells = 1.0   # matches the config ray_margin_cells; override if needed
    axis_min = 0.5           # cells; strict lower bound on both semi-axes
    axis_scale = 4.0         # softplus(0) ~ 0.69 -> both axes ~ 3.3 cells at init

    def __init__(self, num_rays=32, patch_size=128):
        super().__init__()
        self.num_rays = int(num_rays)
        self.patch_size = int(patch_size)

        resnet = models.resnet18(weights=None)
        self.conv1 = nn.Conv2d(4, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4
        self.avgpool = resnet.avgpool

        feat_dim = int(resnet.fc.in_features)
        hidden = 256
        self.mlp = nn.Sequential(
            nn.Linear(feat_dim + self.num_rays, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(inplace=True),
        )
        self.ray_head = nn.Linear(hidden // 2, self.num_rays)
        self.alpha_head = nn.Linear(hidden // 2, 1)
        self.axis_head = nn.Linear(hidden // 2, 2)
        self.angle_head = nn.Linear(hidden // 2, 2)

        angles = 2.0 * math.pi * torch.arange(self.num_rays, dtype=torch.float32) / self.num_rays
        self.register_buffer(
            "ray_dirs",
            torch.stack([torch.cos(angles), torch.sin(angles)], dim=-1),
            persistent=False)

    def axes_from_raw(self, raw):
        """RAW (B,2) -> a, b, both > 0, no ordering imposed.

        The dataset labels come from an ascending eigen-decomposition, so label a is the
        *minor* semi-axis and label theta points along it. Forcing a >= b here would put
        every prediction a quarter turn away from the label orientation and make the axis
        loss compare the major axis against the minor one. The two axes therefore stay
        free and the network learns the label convention.
        """
        a = self.axis_min + self.axis_scale * F.softplus(raw[:, 0])
        b = self.axis_min + self.axis_scale * F.softplus(raw[:, 1])
        return a, b

    def forward(self, occupancy, ray_feats, ranges):
        """occupancy (B,1,H,W), ray_feats (B,3,H,W), ranges (B,R) cells -> dict."""
        x = torch.cat([occupancy, ray_feats], dim=1)
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        x = torch.flatten(self.avgpool(x), 1)

        dtype, device = x.dtype, x.device
        ranges = torch.as_tensor(ranges, dtype=dtype, device=device)
        B = x.shape[0]
        head = self.mlp(torch.cat([x, ranges / float(self.patch_size)], dim=1))

        logits = self.ray_head(head)
        pi = torch.softmax(logits, dim=-1)
        alpha = torch.sigmoid(self.alpha_head(head).reshape(B))
        a, b = self.axes_from_raw(self.axis_head(head))
        angle = self.angle_head(head)
        theta = torch.atan2(angle[:, 0], angle[:, 1])

        dirs = self.ray_dirs.to(dtype=dtype, device=device).reshape(1, self.num_rays, 2)
        dirs = dirs.expand(B, -1, -1)
        H, W = int(occupancy.shape[-2]), int(occupancy.shape[-1])
        origin = torch.tensor([[0.5 * W, 0.5 * H]], dtype=dtype, device=device).expand(B, 2)

        d_eff = d_eff_from_ranges(ranges, self.ray_margin_cells)
        cand = cand_centers(alpha, d_eff, dirs, origin)
        index = pi.argmax(dim=-1)
        center = cand.gather(1, index.reshape(B, 1, 1).expand(B, 1, 2)).reshape(B, 2)

        return {
            "logits": logits,
            "pi": pi,
            "alpha": alpha,
            "a": a,
            "b": b,
            "theta": theta,
            "dirs": dirs,
            "ranges": ranges,
            "d_eff": d_eff,
            "cand": cand,
            "center": center,
            "index": index,
            "sin": torch.sin(theta),
            "cos": torch.cos(theta),
            "origin": origin,
        }
