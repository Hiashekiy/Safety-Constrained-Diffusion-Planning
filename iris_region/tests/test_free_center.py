"""free_center: the frozen baseline, the vendored reference and chunk stability.

Two gates, not one. The frozen baseline under tests/data/ keeps the library honest against its
own verified output at 1e-6 in float64, so a numerics change cannot pass unnoticed. The old
reference tree is not gone either: third_party/Neural-IRIS still holds the original network and
runtime, so the migration is also checked against an implementation this package did not
produce, at 1e-5. Every comparison here runs both sides on the CPU, because a CPU-versus-GPU
comparison measures cuDNN against oneDNN and not the migration.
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
import vendored_reference  # noqa: E402

from iris_region import RegionError, load_predictor  # noqa: E402
from iris_region.free_center.model import FreeCenterNet  # noqa: E402

SPLIT = os.path.join(ROOT, "data", "iris-dataset", "splits", "test_iris.npz")
CHECKPOINT = os.path.join(ROOT, "models", "free_center.pth")
N_PATCHES = 200
TOLERANCE = 1e-5
"""Contract section 9.1: centre, semi-axes, angle and half-spaces within 1e-5."""


def legacy_model_vectors(patches):
    """Run the vendored network itself: NeuralIRISNet on models/free_center.pth."""
    vendored = vendored_reference.neural_iris()
    model = vendored.model.NeuralIRISNet()
    model.load_state_dict(torch.load(CHECKPOINT, map_location="cpu", weights_only=True))
    model.eval()
    with torch.no_grad():
        tensor = torch.from_numpy(patches.astype(np.float32)).unsqueeze(1)
        return model(tensor).numpy()


def legacy_axes_from_vector(vector):
    """(6,) label vector -> (major, minor, angle of the major axis), the Region ordering.

    The dataset stores its first semi-axis as the *minor* one and its angle along that
    axis, so a vector whose first axis is shorter needs a quarter turn on the angle.
    """
    values = np.asarray(vector, dtype=np.float64)
    if values[2] >= values[3]:
        return values[2], values[3], math.atan2(values[4], values[5])
    return values[3], values[2], math.atan2(values[4], values[5]) + 0.5 * math.pi


def fold_angle(a, b):
    return abs((a - b + 0.5 * math.pi) % math.pi - 0.5 * math.pi)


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


def test_matches_the_vendored_legacy_runtime(predictor, patches):
    """Independent control: third_party/Neural-IRIS runtime.py on the CPU, 1e-5."""
    runtime = vendored_reference.neural_iris().runtime

    regions = predictor.predict_regions(patches, batch_size=len(patches))
    a_ref, b_ref, p_ref, c_ref = runtime.infer_safe_region_batch_halfspaces(
        patches, device="cpu", model_path=CHECKPOINT)
    assert len(regions) == len(patches)

    # The ellipse itself comes from the vendored network, so the semi-axes and the angle are
    # compared on the vector it produced. Reading them back out of the quadratic form would
    # add a float32 eigen round trip that is not part of the migration.
    legacy_vectors = legacy_model_vectors(patches)
    worst = {"center": 0.0, "semi_axis": 0.0, "angle": 0.0, "normals": 0.0, "bias": 0.0}
    for index, region in enumerate(regions):
        a_mat, b_vec = region.halfspaces
        worst["center"] = max(worst["center"],
                              float(np.abs(region.center_cells - np.asarray(c_ref[index])).max()))
        worst["normals"] = max(worst["normals"],
                               float(np.abs(a_mat - np.asarray(a_ref[index])).max()))
        worst["bias"] = max(worst["bias"],
                            float(np.abs(b_vec - np.asarray(b_ref[index])).max()))
        major, minor, angle = legacy_axes_from_vector(legacy_vectors[index])
        worst["semi_axis"] = max(worst["semi_axis"],
                                 abs(region.semi_axis_major_cells - major),
                                 abs(region.semi_axis_minor_cells - minor))
        worst["angle"] = max(worst["angle"], fold_angle(region.angle_rad, angle))

    for key, value in worst.items():
        assert value < TOLERANCE, "%s differs from the vendored runtime by %.3e" % (key, value)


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


def test_network_structure_matches_the_checkpoint_and_the_legacy_module():
    model = FreeCenterNet()
    state = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    legacy = vendored_reference.neural_iris().model.NeuralIRISNet()
    assert set(model.state_dict()) == set(legacy.state_dict())

    model.eval()
    legacy.load_state_dict(state)
    legacy.eval()
    batch = torch.zeros(2, 1, 128, 128)
    with torch.no_grad():
        assert torch.equal(model(batch), legacy(batch))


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
