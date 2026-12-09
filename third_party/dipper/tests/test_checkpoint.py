"""Checkpoint loading: strict matching and readable failures."""

from __future__ import annotations

import pytest
import torch

from conftest import requires_checkpoint
from dipper import (
    CheckpointMismatch,
    compare_state_dict,
    load_policy,
    load_state_dict,
    parameter_count,
    REFERENCE_PARAM_COUNT,
)


def test_unwraps_nested_state_dict(scratch):
    path = scratch / "nested.pth"
    torch.save({"nets": {"vision_encoder.w": torch.zeros(2, 3)}}, path)
    state = load_state_dict(path)
    assert list(state) == ["vision_encoder.w"]


def test_strips_a_common_module_prefix(scratch):
    path = scratch / "module.pth"
    torch.save({"module.a": torch.zeros(1), "module.b": torch.ones(1)}, path)
    assert sorted(load_state_dict(path)) == ["a", "b"]


def test_missing_file_is_reported():
    with pytest.raises(FileNotFoundError):
        load_state_dict("no_such_checkpoint.pth")


def test_mismatch_is_raised_for_a_foreign_checkpoint(scratch):
    path = scratch / "foreign.pth"
    torch.save({"vision_encoder.unknown": torch.zeros(4)}, path)
    with pytest.raises(CheckpointMismatch):
        load_policy(path)


def test_compare_state_dict_reports_each_kind_of_difference():
    base = {"a": torch.zeros(2), "b": torch.zeros(2, 2)}
    report = compare_state_dict(base, {"a": torch.zeros(2), "c": torch.zeros(3)})
    assert report["ok"] is False
    assert report["missing"] == ["b"]
    assert report["unexpected"] == ["c"]

    shape = compare_state_dict(base, {"a": torch.zeros(3), "b": torch.zeros(2, 2)})
    assert shape["shape_mismatch"] == ["a"]
    assert compare_state_dict(base, dict(base))["ok"] is True


@requires_checkpoint
def test_released_checkpoint_matches_the_network(checkpoint_path):
    state = load_state_dict(checkpoint_path)
    assert len(state) == 208
    prefixes = {key.split(".")[0] for key in state}
    assert prefixes == {"vision_encoder", "noise_pred_net"}
    assert int(sum(int(t.numel()) for t in state.values())) == REFERENCE_PARAM_COUNT
    assert all(tensor.dtype == torch.float32 for tensor in state.values())


@requires_checkpoint
def test_load_policy_is_strict_and_counts_parameters(policy):
    assert parameter_count(policy) == REFERENCE_PARAM_COUNT
    assert policy.training is False
