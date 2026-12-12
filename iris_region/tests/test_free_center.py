"""free_center: the frozen baseline, the label layout and chunk stability.

The frozen baseline under tests/data/ keeps the library honest against its own verified
output at 1e-6 in float64, so a numerics change cannot pass unnoticed. The checkpoint
structure is pinned against a digest of the original network's state-dict keys, so the
label layout the weights were trained on cannot drift silently. Every comparison here runs
on the CPU, because a CPU-versus-GPU comparison measures cuDNN against oneDNN.
"""
import hashlib
import math
import os
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

import parity_baseline  # noqa: E402

from iris_region import RegionError, load_predictor  # noqa: E402
from iris_region.free_center.model import FreeCenterNet  # noqa: E402

SPLIT = os.path.join(ROOT, "data", "iris-dataset", "splits", "test_iris.npz")
CHECKPOINT = os.path.join(ROOT, "models", "free_center.pth")
N_PATCHES = 200
#: Digest of the state-dict keys the original Neural-IRIS network declares.
LEGACY_KEY_DIGEST = "1b222b5edf28815dc72bf9327502d7bbd1ae8bb602328c12fa154a01ee608c0a"


@pytest.fixture(scope="module")
def patches():
    if not os.path.isfile(SPLIT):
        pytest.skip("test split not installed: %s" % SPLIT)
    data = np.load(SPLIT)
    return np.asarray(data["patches"][:N_PATCHES])


@pytest.fixture(scope="module")
def predictor():
    return load_predictor(algorithm="free_center", device="cpu")


def test_matches_the_frozen_baseline_in_float64():
    """Drift gate: the library against its own frozen output, float64, 1e-6."""
    baseline = parity_baseline.load()
    exact = load_predictor(algorithm="free_center", device="cpu", precision="float64")
    regions = exact.predict_regions(parity_baseline.patches(baseline),
                                    batch_size=parity_baseline.BATCH_SIZE)
    parity_baseline.assert_within(
        parity_baseline.worst_differences(regions, baseline, "free_center"))


def test_axes_are_ordered_and_angle_follows_the_long_axis(predictor, patches):
    regions = predictor.predict_regions(patches[:16], batch_size=16)
    for region in regions:
        assert region.semi_axis_major_cells >= region.semi_axis_minor_cells > 0.0
        assert region.semi_axis_major_metres == pytest.approx(region.semi_axis_major_cells)
        assert -math.pi <= region.angle_rad <= 2.0 * math.pi


def test_batch_chunking_is_stable_in_float64(predictor, patches):
    """Contract gate 2: batch_size=1 and batch_size=64 agree to 1e-6.

    Only the float64 path can meet it. In float32 the CPU convolution changes its
    accumulation order with the batch shape, which moves a semi-axis of about 60 cells by
    roughly three ulps (1.2e-5); that bound is asserted separately below so a real chunking
    bug cannot hide behind it.
    """
    exact = load_predictor(algorithm="free_center", device="cpu", precision="float64")
    single = exact.predict_regions(patches, batch_size=1)
    batched = exact.predict_regions(patches, batch_size=64)
    for one, many in zip(single, batched):
        assert float(np.abs(one.center_cells - many.center_cells).max()) < 1e-6
        assert abs(one.semi_axis_major_cells - many.semi_axis_major_cells) < 1e-6
        assert abs(one.semi_axis_minor_cells - many.semi_axis_minor_cells) < 1e-6
        assert float(np.abs(one.halfspaces[0] - many.halfspaces[0]).max()) < 1e-6
        assert float(np.abs(one.halfspaces[1] - many.halfspaces[1]).max()) < 1e-6


def test_batch_chunking_float32_stays_within_the_ulp_bound(predictor, patches):
    single = predictor.predict_regions(patches, batch_size=1)
    batched = predictor.predict_regions(patches, batch_size=64)
    for one, many in zip(single, batched):
        assert float(np.abs(one.center_cells - many.center_cells).max()) < 1e-4
        assert abs(one.semi_axis_major_cells - many.semi_axis_major_cells) < 1e-4


def test_network_structure_matches_the_checkpoint_and_the_frozen_key_digest():
    model = FreeCenterNet()
    state = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    model.load_state_dict(state)          # strict: the checkpoint defines the structure
    keys = sorted(model.state_dict())
    assert len(keys) == 122
    assert hashlib.sha256("\n".join(keys).encode()).hexdigest() == LEGACY_KEY_DIGEST


def test_predict_vectors_use_the_label_layout(predictor, patches):
    vectors = predictor.predict_vectors(patches[:8], batch_size=8)
    assert vectors.shape == (8, 6)
    labels = np.load(SPLIT)["labels"][:8]
    # The network is a regression on the labels, so the ordering has to agree: the first
    # label axis is the minor one in both.
    assert np.mean(vectors[:, 2] < vectors[:, 3]) == np.mean(labels[:, 2] < labels[:, 3])


def test_unknown_algorithm_and_bad_patches_raise_region_error():
    with pytest.raises(RegionError):
        load_predictor(algorithm="free-centre", device="cpu")
    predictor = load_predictor(algorithm="free_center", device="cpu")
    with pytest.raises(RegionError):
        predictor.predict_regions(np.zeros((2, 64, 64), dtype=np.uint8))
    with pytest.raises(RegionError):
        predictor.predict_regions(np.zeros((1, 128, 128, 1), dtype=np.uint8))
    with pytest.raises(RegionError):
        load_predictor(algorithm="free_center", checkpoint=os.path.join(ROOT, "models",
                                                                      "missing.pth"))
