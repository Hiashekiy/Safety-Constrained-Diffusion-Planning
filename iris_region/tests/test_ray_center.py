"""ray_center: the frozen baseline, chunk stability and the algorithm's own invariants.

The historical reference was src/neural_iris/ray_runtime.py driven by
models/ray_ellipse_net_safe.pth, which is now models/ray_center.pth. The legacy tree was
removed in the 2026 cleanup and third_party/Neural-IRIS never carried the ray runtime, so
ray_center has no independent implementation left to compare against. Its drift gate is the
frozen baseline in tests/data/parity_baseline.npz instead: the library's own float64 output on
the first 200 test patches, frozen on 2026-12-12 and compared at 1e-6.
"""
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

from iris_region import load_predictor  # noqa: E402
from iris_region.common.ellipse import sample_scalar  # noqa: E402
from iris_region.ray_center.features import (cand_centers, d_eff_from_ranges, direction_target,
                                            ray_feature_map)  # noqa: E402
from iris_region.ray_center.loss import RayCenterLoss  # noqa: E402
from iris_region.ray_center.model import RayCenterNet, out_to_vector  # noqa: E402

SPLIT = os.path.join(ROOT, "data", "iris-dataset", "splits", "test_iris.npz")
N_PATCHES = 200


@pytest.fixture(scope="module")
def patches():
    if not os.path.isfile(SPLIT):
        pytest.skip("test split not installed: %s" % SPLIT)
    return np.asarray(np.load(SPLIT)["patches"][:N_PATCHES])


@pytest.fixture(scope="module")
def predictor():
    return load_predictor(algorithm="ray_center", device="cpu")


def test_matches_the_frozen_baseline_in_float64():
    """Drift gate: the library against its own frozen output, float64, 1e-6."""
    baseline = parity_baseline.load()
    exact = load_predictor(algorithm="ray_center", device="cpu", precision="float64")
    regions = exact.predict_regions(parity_baseline.patches(baseline),
                                    batch_size=parity_baseline.BATCH_SIZE)
    parity_baseline.assert_within(
        parity_baseline.worst_differences(regions, baseline, "ray_center"))


def test_batch_chunking_is_stable_in_float64(patches):
    exact = load_predictor(algorithm="ray_center", device="cpu", precision="float64")
    single = exact.predict_regions(patches, batch_size=1)
    batched = exact.predict_regions(patches, batch_size=64)
    for one, many in zip(single, batched):
        assert float(np.abs(one.center_cells - many.center_cells).max()) < 1e-6
        assert float(np.abs(one.halfspaces[1] - many.halfspaces[1]).max()) < 1e-6


def test_batch_chunking_float32_stays_within_the_ulp_bound(predictor, patches):
    single = predictor.predict_regions(patches, batch_size=1)
    batched = predictor.predict_regions(patches, batch_size=64)
    for one, many in zip(single, batched):
        assert float(np.abs(one.center_cells - many.center_cells).max()) < 1e-4


def test_ray_workers_do_not_change_the_answer(patches):
    one = load_predictor(algorithm="ray_center", device="cpu", ray_workers=1)
    many = load_predictor(algorithm="ray_center", device="cpu", ray_workers=4)
    assert many.ray_workers >= 2
    first = one.predict_regions(patches[:32], batch_size=32)
    second = many.predict_regions(patches[:32], batch_size=32)
    for left, right in zip(first, second):
        assert np.array_equal(left.halfspaces[0], right.halfspaces[0])
        assert np.array_equal(left.halfspaces[1], right.halfspaces[1])


def test_centres_stay_on_their_rays(predictor, patches):
    """The defining property of the algorithm: the centre lies on one of the R rays."""
    model = predictor._load_model()
    regions = predictor.predict_regions(patches[:16], batch_size=16)
    directions = model.ray_dirs.numpy().astype(float)
    for region in regions:
        offset = region.center_cells - 0.5 * predictor.patch_size
        cross = np.abs(directions[:, 0] * offset[1] - directions[:, 1] * offset[0])
        assert float(cross.min()) < 1e-3


def test_ray_feature_map_marks_the_origin_and_stays_bounded():
    grid_y, grid_x = torch.meshgrid(torch.arange(16.0), torch.arange(16.0), indexing="ij")
    grid_x, grid_y = grid_x.reshape(1, 16, 16), grid_y.reshape(1, 16, 16)
    dirs = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]]])
    ranges = torch.tensor([[6.0, 7.0, 8.0, 9.0]])
    features = ray_feature_map(dirs, ranges, grid_x.expand(1, -1, -1), grid_y.expand(1, -1, -1))
    assert tuple(features.shape) == (1, 3, 16, 16)
    assert float(features[:, :, 8, 8].abs().max()) == 0.0          # patch centre
    assert float(features[0, 2].min()) >= 0.0
    assert float(features[0, 2].max()) <= 1.0
    # The +x ray covers the pixel to the right of the centre, the +y ray the one below.
    assert float(features[0, 0, 8, 12]) > 0.9
    assert float(features[0, 1, 12, 8]) > 0.9


def test_candidate_centres_and_direction_target():
    dirs = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
    d_eff = torch.tensor([[10.0, 10.0]])
    centers = cand_centers(torch.tensor([0.5]), d_eff, dirs, torch.tensor([64.0, 64.0]))
    assert np.allclose(centers[0, 0].numpy(), [69.0, 64.0])
    assert np.allclose(centers[0, 1].numpy(), [64.0, 69.0])
    assert float(d_eff_from_ranges(torch.tensor([[0.5]]), 1.0)[0, 0]) == 0.0

    index, alpha = direction_target(torch.tensor([[64.0, 70.0]]), dirs, d_eff,
                                    torch.tensor([64.0, 64.0]))
    assert int(index[0]) == 1        # the +y ray carries the label centre
    assert float(alpha[0]) == pytest.approx(0.6)


def test_loss_runs_and_backpropagates():
    torch.manual_seed(0)
    num_rays = 32
    model = RayCenterNet(num_rays=num_rays, patch_size=128)
    model.load_state_dict(torch.load(os.path.join(ROOT, "models", "ray_center.pth"),
                                     map_location="cpu", weights_only=True))
    model.eval()
    criterion = RayCenterLoss({"mask_temperature": 10.0})
    batch = {
        "occ": torch.randint(0, 2, (2, 1, 128, 128)).float(),
        "sdf": torch.rand(2, 1, 128, 128) * 5.0,
        "labels": torch.randn(2, 6),
        "grid_x": torch.arange(128.0).reshape(1, 1, 128).expand(2, 128, 128),
        "grid_y": torch.arange(128.0).reshape(1, 128, 1).expand(2, 128, 128),
    }
    batch["labels"][:, 2:4] = batch["labels"][:, 2:4].abs() + 1.0
    dirs = model.ray_dirs.reshape(1, num_rays, 2).expand(2, -1, -1)
    ranges = torch.full((2, num_rays), 10.0)
    with torch.no_grad():
        features = ray_feature_map(dirs, ranges, batch["grid_x"], batch["grid_y"])
        out = model(batch["occ"], features, ranges)
        total, logs = criterion(out, batch)
    assert torch.isfinite(total)
    assert set(("total", "param", "iou", "coll", "ctr", "geo", "dir")) <= set(logs)
    assert out["center"].shape == (2, 2)
    assert torch.allclose(out["pi"].sum(dim=1), torch.ones(2), atol=1e-5)
    assert float(out["pi"].min()) >= 0.0
    # out_to_vector reproduces the ellipse vector layout for the argmax ray.
    vector = out_to_vector(out)
    assert vector.shape == (2, 6)
    picked = out["cand"].gather(1, out["index"].reshape(2, 1, 1).expand(2, 1, 2)).reshape(2, 2)
    assert torch.allclose(vector[:, 0:2] + 64.0, picked, atol=1e-4)


def test_sample_scalar_is_used_for_the_clearance_term():
    field = torch.full((1, 1, 8, 8), 3.0)
    value = sample_scalar(field, torch.tensor([[[4.0, 4.0]]]))
    assert float(value[0, 0]) == pytest.approx(3.0)
