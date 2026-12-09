"""Network definition: layout, parameter count and conditioning layout."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from dipper import REFERENCE_PARAM_COUNT, build_nets
from dipper.nets import DiPPERPolicy, OBS_DIM, VISION_FEATURE_DIM


def test_module_dict_layout():
    nets = build_nets()
    assert set(nets.keys()) == {"vision_encoder", "noise_pred_net"}


def test_parameter_count_matches_the_release():
    nets = build_nets()
    total = sum(parameter.numel() for parameter in nets.parameters())
    assert total == REFERENCE_PARAM_COUNT


def test_batch_norm_is_replaced_by_group_norm():
    nets = build_nets()
    assert not any(isinstance(module, nn.BatchNorm2d) for module in nets.modules())
    assert any(isinstance(module, nn.GroupNorm) for module in nets.modules())


def test_conditioning_vector_is_feature_plus_start_plus_goal():
    policy = DiPPERPolicy().eval()
    image = torch.zeros(1, 3, 100, 100)
    start = torch.tensor([[0.5, -0.25]])
    goal = torch.tensor([[-0.75, 0.125]])
    with torch.no_grad():
        cond = policy.encode_obs(image, start, goal)
    assert tuple(cond.shape) == (1, OBS_DIM)
    assert OBS_DIM == VISION_FEATURE_DIM + 2 + 2
    assert torch.allclose(cond[0, VISION_FEATURE_DIM:], torch.tensor([0.5, -0.25, -0.75, 0.125]))


def test_encode_obs_rejects_a_flat_image():
    policy = DiPPERPolicy()
    with pytest.raises(ValueError):
        policy.encode_obs(torch.zeros(3, 100, 100), torch.zeros(1, 2), torch.zeros(1, 2))


def test_noise_prediction_shape():
    policy = DiPPERPolicy().eval()
    with torch.no_grad():
        cond = policy.encode_obs(torch.zeros(1, 3, 100, 100), torch.zeros(1, 2), torch.zeros(1, 2))
        noise = policy.predict_noise(torch.zeros(1, 160, 2), torch.zeros(1, dtype=torch.long), cond)
    assert tuple(noise.shape) == (1, 160, 2)
    assert torch.isfinite(noise).all()
