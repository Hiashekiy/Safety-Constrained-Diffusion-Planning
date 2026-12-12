"""Ray-initialised ellipse network (contract section 5).

A 4-channel resnet18 backbone (occupancy + the three ray-feature channels) with the ray
ranges appended to the head vector. The ellipse centre is restricted to one ray:
center = cand[argmax(pi)], never an expectation.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from .geometry import cand_centers, d_eff_from_ranges


_FEAT_DIM = 512
"""resnet18 penultimate width; replaces torchvision's resnet.fc.in_features."""


class _BasicBlock(nn.Module):
    """torchvision resnet18 BasicBlock re-expressed with torch.nn only.

    The layer, parameter and buffer names match torchvision's, so a state dict saved
    from the torchvision-built model loads strictly.
    """

    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        out = out + identity
        return self.relu(out)


def _make_layer(inplanes, planes, blocks, stride=1):
    downsample = None
    if stride != 1 or inplanes != planes:
        downsample = nn.Sequential(
            nn.Conv2d(inplanes, planes, kernel_size=1, stride=stride, bias=False),
            nn.BatchNorm2d(planes),
        )
    layers = [_BasicBlock(inplanes, planes, stride, downsample)]
    for _ in range(1, blocks):
        layers.append(_BasicBlock(planes, planes))
    return nn.Sequential(*layers)


def _resnet18_backbone():
    """The resnet18 stages RayEllipseNet keeps (everything but the 3-channel stem and fc)."""
    return {
        "bn1": nn.BatchNorm2d(64),
        "relu": nn.ReLU(inplace=True),
        "maxpool": nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        "layer1": _make_layer(64, 64, 2),
        "layer2": _make_layer(64, 128, 2, stride=2),
        "layer3": _make_layer(128, 256, 2, stride=2),
        "layer4": _make_layer(256, 512, 2, stride=2),
        "avgpool": nn.AdaptiveAvgPool2d(1),
    }


def out_to_vector(out):
    """Model dict -> (B, 6) in [dx, dy, a, b, sin, cos] (offsets from the origin).

    The layout matches geometry.parse_neural_iris_output, so render_soft_ellipse_mask
    and get_ellipse_points can be reused unchanged.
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


class RayEllipseNet(nn.Module):
    """Occupancy + ray features -> ray scores, arc fraction and ellipse shape."""

    ray_margin_cells = 1.0   # matches config data.ray_margin_cells; override if needed
    axis_min = 0.5           # cells; strict lower bound on both semi-axes
    axis_scale = 4.0         # softplus(0) ~ 0.69 -> both axes ~ 3.3 cells at init

    def __init__(self, num_rays=32, patch_size=128):
        super().__init__()
        self.num_rays = int(num_rays)
        self.patch_size = int(patch_size)

        backbone = _resnet18_backbone()
        self.conv1 = nn.Conv2d(4, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = backbone["bn1"]
        self.relu = backbone["relu"]
        self.maxpool = backbone["maxpool"]
        self.layer1 = backbone["layer1"]
        self.layer2 = backbone["layer2"]
        self.layer3 = backbone["layer3"]
        self.layer4 = backbone["layer4"]
        self.avgpool = backbone["avgpool"]

        feat_dim = _FEAT_DIM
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

        The dataset labels come from an ascending eigen-decomposition, so label a is
        the *minor* semi-axis and label theta points along it. Forcing a >= b here
        would put every prediction a quarter turn away from the label orientation and
        make the axis MSE compare the major axis against the minor one. The two axes
        therefore stay free and the network learns the label convention.
        """
        a = self.axis_min + self.axis_scale * F.softplus(raw[:, 0])
        b = self.axis_min + self.axis_scale * F.softplus(raw[:, 1])
        return a, b

    def forward(self, occupancy, ray_feats, ranges):
        """occupancy (B,1,H,W), ray_feats (B,3,H,W), ranges (B,R) [cell] -> dict."""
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
