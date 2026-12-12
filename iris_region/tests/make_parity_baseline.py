"""Freeze the region-parity baseline the regression tests compare against.

The 2026 cleanup removed the reference tree (the old src/neural_iris under the project), which used to
be the parity gate. A skipped gate is no gate, so this script freezes the library's own output
on a fixed input slice instead: 200 test patches, both algorithms, float64, batch 64. Once
frozen, any change of the numerics shows up as a failing comparison in
tests/test_free_center.py and tests/test_ray_center.py.

The values were produced by the iris_region library after it had been verified bit for bit
against the old implementation, so the baseline stands in for that implementation. The header
written into the file says so, because a frozen baseline without its provenance is hearsay.

Run it only when a numerics change is intended, and say so in the commit:

    python tests/make_parity_baseline.py
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from iris_region import load_predictor

SPLIT = os.path.join(ROOT, "data", "iris-dataset", "splits", "test_iris.npz")
OUTPUT = os.path.join(ROOT, "tests", "data", "parity_baseline.npz")
ALGORITHMS = ("free_center", "ray_center")
N_PATCHES = 200
BATCH_SIZE = 64
HEADER = ("2026-12-12 frozen. Source is the iris_region library after it had been verified "
          "bit for bit against the old Neural-IRIS implementation, on the first 200 patches of "
          "data/iris-dataset/splits/test_iris.npz, float64, batch 64.")


def flatten_regions(regions):
    """(N,) Regions -> the four scalar fields plus the flat half-space rows and their counts."""
    center = np.stack([np.asarray(r.center_cells, dtype=np.float64) for r in regions])
    major = np.array([float(r.semi_axis_major_cells) for r in regions], dtype=np.float64)
    minor = np.array([float(r.semi_axis_minor_cells) for r in regions], dtype=np.float64)
    angle = np.array([float(r.angle_rad) for r in regions], dtype=np.float64)
    normals = np.concatenate([np.asarray(r.halfspaces[0], dtype=np.float64) for r in regions])
    bias = np.concatenate([np.asarray(r.halfspaces[1], dtype=np.float64) for r in regions])
    counts = np.array([len(np.asarray(r.halfspaces[1])) for r in regions], dtype=np.int32)
    return center, major, minor, angle, normals, bias, counts


def main():
    patches = np.asarray(np.load(SPLIT)["patches"][:N_PATCHES], dtype=np.uint8)
    payload = {"patches": patches,
               "meta_header": np.array(HEADER),
               "meta_split": np.array("data/iris-dataset/splits/test_iris.npz"),
               "meta_batch_size": np.array(BATCH_SIZE),
               "meta_algorithm_order": np.array(",".join(ALGORITHMS))}
    for algorithm in ALGORITHMS:
        predictor = load_predictor(algorithm=algorithm, device="cpu", precision="float64")
        regions = predictor.predict_regions(patches, batch_size=BATCH_SIZE)
        assert len(regions) == len(patches)
        for name, value in zip(("center_cells", "semi_axis_major_cells", "semi_axis_minor_cells",
                                "angle_rad", "a", "b", "num_halfspaces"),
                               flatten_regions(regions)):
            payload["%s_%s" % (algorithm, name)] = value
        print("%s: %d regions, %d half-space rows"
              % (algorithm, len(regions), len(payload["%s_b" % algorithm])))

    os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
    np.savez_compressed(OUTPUT, **payload)
    print("wrote %s (%.1f KiB)" % (OUTPUT, os.path.getsize(OUTPUT) / 1024.0))


if __name__ == "__main__":
    main()
