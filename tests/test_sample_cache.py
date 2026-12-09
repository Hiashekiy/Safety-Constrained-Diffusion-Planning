"""Disk cache of built samples: round trip, laziness and training from it."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from safety_diffusion.data import sample_cache
from safety_diffusion.data.sample_cache import (
    CachedSamples, list_cached_samples, read_meta, sample_path, save_cached_sample, write_meta,
)
from safety_diffusion.data.gauge_dataset import GaugePolygonSample
from safety_diffusion.gauge import calibrate_lambda_max, diffusion_schedule, gauge_values
from safety_diffusion.models import GaugeDiPPERPolicy
from safety_diffusion.training import TrainConfig, train
from safety_diffusion.training.noise_step import build_gauge_step

from conftest import FAKE_SCALES, FakeBasePolicy
from test_training_entry import _sample


def _cache(tmp_path, edges=(4, 7, 5), mid=0):
    for index, count in enumerate(edges):
        save_cached_sample(_sample(count), tmp_path, mid, index)
    return tmp_path


def test_cached_sample_round_trip_preserves_every_array(tmp_path):
    original = _sample(7)
    path = save_cached_sample(original, tmp_path, 12, 3)
    assert path == sample_path(tmp_path, 12, 3)
    assert path.is_file()

    restored = CachedSamples(tmp_path)[0]
    assert np.array_equal(restored.occupancy, original.occupancy)
    assert np.array_equal(restored.blocked, original.blocked)
    assert np.array_equal(restored.gt_trajectory, original.gt_trajectory)
    assert np.array_equal(restored.guide_trajectory, original.guide_trajectory)
    assert np.array_equal(restored.A, original.A)
    assert np.array_equal(restored.bias, original.bias)
    assert np.array_equal(restored.mask, original.mask)
    assert np.array_equal(restored.centre, original.centre)
    assert np.array_equal(restored.valid_mask, original.valid_mask)
    assert np.array_equal(restored.stations_m, original.stations_m)
    assert restored.kinds == original.kinds
    assert restored.sample_valid == original.sample_valid


def test_list_cached_samples_is_sorted_and_ignores_other_files(tmp_path):
    _cache(tmp_path)
    (tmp_path / "notes.txt").write_text("ignore me", encoding="utf-8")
    paths = list_cached_samples(tmp_path)
    assert [p.name for p in paths] == ["maze_0_traj_0.npz", "maze_0_traj_1.npz", "maze_0_traj_2.npz"]


def test_meta_round_trip(tmp_path):
    assert read_meta(tmp_path) == {}
    write_meta(tmp_path, {"lambda_max": 55.5, "samples": 3})
    assert read_meta(tmp_path) == {"lambda_max": 55.5, "samples": 3}


def test_cached_samples_are_only_read_when_indexed(tmp_path, monkeypatch):
    _cache(tmp_path)
    reads = []
    original = sample_cache.load_sample

    def _counting_load(path):
        reads.append(str(path))
        return original(path)

    monkeypatch.setattr(sample_cache, "load_sample", _counting_load)
    cached = CachedSamples(tmp_path)
    assert len(cached) == 3
    assert reads == []

    cached[1]
    assert len(reads) == 1
    assert reads[0].endswith("maze_0_traj_1.npz")


def test_cached_samples_expose_the_calibrated_lambda_max(tmp_path):
    _cache(tmp_path)
    assert CachedSamples(tmp_path).lambda_max is None
    write_meta(tmp_path, {"lambda_max": 61.25})
    assert CachedSamples(tmp_path).lambda_max == pytest.approx(61.25)


def test_empty_cache_directory_is_rejected(tmp_path):
    with pytest.raises(FileNotFoundError, match="no cached samples"):
        CachedSamples(tmp_path)


def test_train_reads_samples_and_lambda_max_from_the_cache(tmp_path, monkeypatch):
    cache_dir = _cache(tmp_path / "cache")
    write_meta(cache_dir, {"lambda_max": 42.0, "samples": 3})

    def _from_checkpoint(cls, checkpoint, device="cpu", side_checkpoint=None, **kwargs):
        return cls(FakeBasePolicy(), scales=FAKE_SCALES)

    monkeypatch.setattr(GaugeDiPPERPolicy, "from_checkpoint", classmethod(_from_checkpoint))

    out = tmp_path / "run"
    summary = train(TrainConfig(checkpoint="unused", output_dir=out, epochs=1, batch_size=2,
                                cache_dir=cache_dir, device="cpu", log_every=0))

    assert summary["samples"] == 3
    assert summary["lambda_max"] == pytest.approx(42.0)
    assert summary["cache_dir"] == str(cache_dir)
    assert summary["epochs_requested"] == 1
    assert summary["steps_per_epoch"] == 2
    assert summary["total_steps"] == 2
    assert len(summary["steps"]) == 2
    assert all(np.isfinite(step["loss"]) for step in summary["steps"])
    assert summary["base_unchanged"] is True
    assert (out / "gauge_side_branch.pt").is_file()
    assert (out / "train_summary.json").is_file()


def test_train_recalibrates_lambda_max_when_the_cache_has_none(tmp_path, monkeypatch):
    cache_dir = _cache(tmp_path / "cache", edges=(4, 4))

    def _from_checkpoint(cls, checkpoint, device="cpu", side_checkpoint=None, **kwargs):
        return cls(FakeBasePolicy(), scales=FAKE_SCALES)

    monkeypatch.setattr(GaugeDiPPERPolicy, "from_checkpoint", classmethod(_from_checkpoint))

    summary = train(TrainConfig(checkpoint="unused", output_dir=tmp_path / "run", steps=1,
                                batch_size=2, cache_dir=cache_dir, device="cpu", log_every=0))
    cached = CachedSamples(cache_dir)
    expected = calibrate_lambda_max(np.concatenate([
        gauge_values(s.gt_trajectory, s.centre, s.A, s.bias, s.mask)
        for s in (cached[i] for i in range(len(cached)))]))
    assert np.isfinite(summary["lambda_max"])
    assert summary["lambda_max"] == pytest.approx(expected)


def test_epochs_cover_every_sample_of_the_cache(tmp_path, monkeypatch):
    cache_dir = _cache(tmp_path / "cache", edges=(4, 4, 4, 4, 4))
    write_meta(cache_dir, {"lambda_max": 10.0})

    def _from_checkpoint(cls, checkpoint, device="cpu", side_checkpoint=None, **kwargs):
        return cls(FakeBasePolicy(), scales=FAKE_SCALES)

    monkeypatch.setattr(GaugeDiPPERPolicy, "from_checkpoint", classmethod(_from_checkpoint))

    summary = train(TrainConfig(checkpoint="unused", output_dir=tmp_path / "run", epochs=2,
                                batch_size=2, cache_dir=cache_dir, device="cpu", log_every=0))
    assert summary["total_steps"] == 6
    assert len(summary["steps"]) == 6
    # one epoch = one full pass: each of the 5 samples appears exactly once per epoch
    assert [step["epoch"] for step in summary["steps"]] == [0, 0, 0, 1, 1, 1]
    for epoch in (0, 1):
        used = [i for step in summary["steps"] if step["epoch"] == epoch for i in step["batch"]]
        assert sorted(used) == [0, 1, 2, 3, 4]
    assert [len(step["batch"]) for step in summary["steps"]] == [2, 2, 1, 2, 2, 1]
    assert torch.isfinite(torch.tensor(summary["side_param_delta_l2"]))


def _tight_sample(margin: float):
    """A sample whose first GT point sits `margin` away from its region boundary."""
    base = _sample(4)
    half = 0.5
    gt = base.gt_trajectory.copy()
    gt[0] = base.centre[0] + np.array([half * (1.0 - margin), 0.0])
    values = gauge_values(gt, base.centre, base.A, base.bias, base.mask)
    new_margin = 1.0 - values
    return GaugePolygonSample(
        occupancy=base.occupancy, blocked=base.blocked, start=base.start, goal=base.goal,
        gt_trajectory=gt, guide_trajectory=base.guide_trajectory,
        A=base.A, bias=base.bias, mask=base.mask, centre=base.centre,
        kinds=base.kinds, gt_inside_margin=new_margin, valid_mask=new_margin > 0.0,
        sample_valid=bool((new_margin > 0.0).all()), stations_m=base.stations_m,
        diagnostics={},
    )


def test_a_tight_margin_sample_breaks_the_lambda_one_step():
    """Why the filter exists: at lambda = 1 the latent label would be stretched too far."""
    tight = _tight_sample(1.0e-4)
    assert tight.sample_valid is True
    alphas = diffusion_schedule(100)["alphas_cumprod"]
    with pytest.raises(FloatingPointError):
        build_gauge_step(tight.gt_trajectory[None], tight.A[None], tight.bias[None],
                         tight.centre[None], tight.mask[None], np.array([0]), 8.0, alphas,
                         rng=np.random.default_rng(0))


def test_train_excludes_samples_below_the_margin_threshold(tmp_path, monkeypatch):
    cache_dir = tmp_path / "cache"
    save_cached_sample(_sample(4), cache_dir, 0, 0)
    save_cached_sample(_tight_sample(1.0e-4), cache_dir, 0, 1)
    write_meta(cache_dir, {"lambda_max": 10.0})

    def _from_checkpoint(cls, checkpoint, device="cpu", side_checkpoint=None, **kwargs):
        return cls(FakeBasePolicy(), scales=FAKE_SCALES)

    monkeypatch.setattr(GaugeDiPPERPolicy, "from_checkpoint", classmethod(_from_checkpoint))

    summary = train(TrainConfig(checkpoint="unused", output_dir=tmp_path / "run", epochs=1,
                                batch_size=1, cache_dir=cache_dir, device="cpu", log_every=0))
    assert summary["samples_available"] == 2
    assert summary["samples"] == 1
    assert summary["min_margin"] == pytest.approx(1.0e-3)
    assert [entry["index"] for entry in summary["excluded_low_margin"]] == [1]
    assert summary["excluded_low_margin"][0]["min_margin"] == pytest.approx(1.0e-4, abs=1e-8)
    assert [step["batch"] for step in summary["steps"]] == [[0]]


def test_train_keeps_a_sample_exactly_at_the_threshold(tmp_path, monkeypatch):
    cache_dir = tmp_path / "cache"
    save_cached_sample(_tight_sample(1.0e-3), cache_dir, 0, 0)
    write_meta(cache_dir, {"lambda_max": 10.0})

    def _from_checkpoint(cls, checkpoint, device="cpu", side_checkpoint=None, **kwargs):
        return cls(FakeBasePolicy(), scales=FAKE_SCALES)

    monkeypatch.setattr(GaugeDiPPERPolicy, "from_checkpoint", classmethod(_from_checkpoint))

    summary = train(TrainConfig(checkpoint="unused", output_dir=tmp_path / "run", steps=1,
                                batch_size=1, cache_dir=cache_dir, device="cpu", log_every=0))
    assert summary["samples"] == 1
    assert summary["excluded_low_margin"] == []


def test_train_refuses_a_cache_where_every_sample_is_too_tight(tmp_path, monkeypatch):
    cache_dir = tmp_path / "cache"
    save_cached_sample(_tight_sample(1.0e-4), cache_dir, 0, 0)
    write_meta(cache_dir, {"lambda_max": 10.0})

    def _from_checkpoint(cls, checkpoint, device="cpu", side_checkpoint=None, **kwargs):
        return cls(FakeBasePolicy(), scales=FAKE_SCALES)

    monkeypatch.setattr(GaugeDiPPERPolicy, "from_checkpoint", classmethod(_from_checkpoint))

    with pytest.raises(RuntimeError, match="below"):
        train(TrainConfig(checkpoint="unused", output_dir=tmp_path / "run", steps=1,
                          batch_size=1, cache_dir=cache_dir, device="cpu", log_every=0))

