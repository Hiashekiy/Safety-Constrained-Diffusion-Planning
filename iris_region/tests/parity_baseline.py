"""The frozen region-parity baseline: data/parity_baseline.npz under this directory.

The file pins both sides of the contract: the 200 input patches, and what the library
returned for them on 2026-12-12 (centre, semi-axes, angle and the half-space rows, one set
per algorithm). A drift in the numerics therefore fails a test instead of passing silently,
which is what the old importorskip-based parity gates used to do once the reference tree
was removed.

Regenerate only on an intended numerics change: python tests/make_parity_baseline.py
"""
import os

import numpy as np

BASELINE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data",
                            "parity_baseline.npz")
TOLERANCE = 1e-6
"""float64 output is compared at 1e-6; the batch-chunking tests hold the same bound."""
BATCH_SIZE = 64
"""Must equal the batch size the file was frozen with, or chunking alone moves the numbers."""
FIELDS = ("center", "semi_axis", "angle", "normals", "bias", "faces")


def load():
    if not os.path.isfile(BASELINE_PATH):
        raise AssertionError("frozen baseline missing: %s" % BASELINE_PATH)
    return np.load(BASELINE_PATH)


def patches(baseline):
    return np.asarray(baseline["patches"], dtype=np.uint8)


def worst_differences(regions, baseline, algorithm):
    """Largest absolute difference per field between (N,) Regions and the frozen rows."""
    counts = np.asarray(baseline[algorithm + "_num_halfspaces"], dtype=np.int64)
    center = np.asarray(baseline[algorithm + "_center_cells"], dtype=np.float64)
    major = np.asarray(baseline[algorithm + "_semi_axis_major_cells"], dtype=np.float64)
    minor = np.asarray(baseline[algorithm + "_semi_axis_minor_cells"], dtype=np.float64)
    angle = np.asarray(baseline[algorithm + "_angle_rad"], dtype=np.float64)
    a_flat = np.asarray(baseline[algorithm + "_a"], dtype=np.float64)
    b_flat = np.asarray(baseline[algorithm + "_b"], dtype=np.float64)

    assert len(regions) == len(center), "region count %d, baseline %d" % (len(regions), len(center))

    worst = {field: 0.0 for field in FIELDS}
    offset = 0
    for index, region in enumerate(regions):
        count = int(counts[index])
        a_ref = a_flat[offset:offset + count]
        b_ref = b_flat[offset:offset + count]
        offset += count

        a_mat = np.asarray(region.halfspaces[0], dtype=np.float64)
        b_vec = np.asarray(region.halfspaces[1], dtype=np.float64)
        worst["faces"] = max(worst["faces"], float(abs(a_mat.shape[0] - count)))
        if a_mat.shape[0] == count:
            worst["normals"] = max(worst["normals"], float(np.abs(a_mat - a_ref).max()))
            worst["bias"] = max(worst["bias"], float(np.abs(b_vec - b_ref).max()))

        worst["center"] = max(worst["center"],
                              float(np.abs(np.asarray(region.center_cells, dtype=np.float64)
                                           - center[index]).max()))
        worst["semi_axis"] = max(worst["semi_axis"],
                                 abs(region.semi_axis_major_cells - major[index]),
                                 abs(region.semi_axis_minor_cells - minor[index]))
        worst["angle"] = max(worst["angle"], abs(region.angle_rad - angle[index]))
    return worst


def assert_within(worst, tolerance=TOLERANCE):
    """Fail with every field that drifted, not just the first one."""
    drifted = {field: value for field, value in worst.items() if value > tolerance}
    assert not drifted, "drift against the frozen baseline (tolerance %.1e): %s" % (
        tolerance, ", ".join("%s %.3e" % (field, value) for field, value in sorted(drifted.items())))
