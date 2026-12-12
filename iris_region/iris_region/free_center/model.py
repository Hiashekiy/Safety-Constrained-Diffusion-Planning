"""Free-centre network: a one-channel resnet18 regressing six ellipse numbers.

The head order is [dx, dy, a, b, sin, cos]: offsets from the patch centre, the two
semi-axes (softplus, so always positive) and a normalised orientation pair. The module
graph and the state-dict key names match the checkpoint models/free_center.pth, which is
a copy of the historical models/neural_iris_net_best.pth, so loading needs no remapping.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


class FreeCenterNet(nn.Module):
    """Occupancy (B, 1, H, W) -> (B, 6) in [dx, dy, a, b, sin, cos]."""

    def __init__(self):
        super().__init__()
        resnet = models.resnet18(weights=None)
        self.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool

        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4
        self.avgpool = resnet.avgpool

        self.fc = nn.Linear(resnet.fc.in_features, 6)

    def forward(self, occupancy):
        x = self.conv1(occupancy)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)

        out = self.fc(x)

        dx_dy = out[:, 0:2]
        a_b = F.softplus(out[:, 2:4])
        angle_raw = out[:, 4:6]
        angle_norm = F.normalize(angle_raw, p=2, dim=1)

        return torch.cat([dx_dy, a_b, angle_norm], dim=1)
