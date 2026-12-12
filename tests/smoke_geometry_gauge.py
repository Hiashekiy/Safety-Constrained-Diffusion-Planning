"""Smoke test: 160 regions + gauge round trip on one maze_10k sample."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from safety_diffusion.data import MazeDataset
from safety_diffusion.gauge import (
    GUIDANCE_STEPS,
    forward_map,
    gauge_values,
    gt_margins,
    inverse_map,
    lambda_of,
    polygon_gate,
)
from safety_diffusion.data.gauge_dataset import trajectory_window
from safety_diffusion.geometry import build_region_sequence
from safety_diffusion.geometry.chebyshev import chebyshev_centre
from safety_diffusion.geometry.halfspaces import centroid
from safety_diffusion.geometry.regions import ORIGINAL_REGION_COUNT, REGION_LENGTH
from safety_diffusion.sampling import NeuralIRISAdapter, fixed_count_stations

ORIGIN = 5.0


def main() -> int:
    dataset = MazeDataset()
    blocked, traj, pair = dataset.sample(0, 0)
    print("sample maze_0 traj_0 ->", pair)

    window = trajectory_window(traj, REGION_LENGTH) + ORIGIN
    stations = fixed_count_stations(window, ORIGINAL_REGION_COUNT)
    adapter = NeuralIRISAdapter(crop_m=2.0, patch_size=128, device="cpu")
    regions = adapter.infer(blocked, stations, resolution_m=0.1, batch_size=ORIGINAL_REGION_COUNT)
    print("regions", len(regions), "crop_m", adapter.crop_m)

    seq = build_region_sequence(regions, length=REGION_LENGTH, stations_m=stations,
                                centre_rule="chebyshev_guide")
    print("sequence", len(seq), "kinds", seq.kinds[:4], seq.kinds[-2:])
    print("diagnostics", {k: round(v, 4) if isinstance(v, float) else v for k, v in seq.diagnostics.items()})
    assert seq.kinds[0] == "original" and seq.kinds[1] == "overlap" and seq.kinds[158] == "original"
    assert seq.kinds[159] == "terminal_copy"
    assert np.allclose(seq.centre[159], seq.centre[158])

    # centre rule: two-stage Chebyshev, q = station for an original, midpoint for an overlap
    assert seq.diagnostics["centre_rule"] == "chebyshev_guide"
    for index in (0, 1, 2, 79, 80, 158):
        if index % 2 == 0:
            q = stations[index // 2]
        else:
            q = 0.5 * (stations[index // 2] + stations[index // 2 + 1])
        edges = seq.mask[index]
        centre, radius, _ = chebyshev_centre(seq.A[index][edges], seq.bias[index][edges], q)
        assert np.allclose(seq.centre[index], centre)
        assert abs(seq.radius[index] - radius) < 1e-9
        assert (seq.bias[index][edges] - seq.A[index][edges] @ centre).min() >= radius - 1e-9
    print("centre rules ok")

    # the default rule with stations is now the area centroid of each polygon
    default_seq = build_region_sequence(regions, length=REGION_LENGTH, stations_m=stations)
    assert default_seq.diagnostics["centre_rule"] == "centroid"
    assert default_seq.diagnostics["radius_kind"] == "centroid_margin"
    for index in (0, 1, 2, 79, 80, 158):
        edges = default_seq.mask[index]
        expected = centroid(default_seq.regions[index].vertices)
        assert np.allclose(default_seq.centre[index], expected, atol=1e-9)
        assert (default_seq.bias[index][edges] - default_seq.A[index][edges] @ expected).min() > 0.0
    print("default centroid rule ok")

    gt = window
    margins = gt_margins(gt, seq.centre, seq.A, seq.bias, seq.mask)
    g = gauge_values(gt, seq.centre, seq.A, seq.bias, seq.mask)
    print("gt g:", "min %.4f median %.4f max %.4f" % (g.min(), np.median(g), g.max()))
    print("gt margin positives", int((margins > 0).sum()), "/", margins.size)

    lam = np.full(gt.shape[0], lambda_of(50))
    print("constrained lambda %.3f" % lam[0])
    x, stats = inverse_map(gt, seq.centre, seq.A, seq.bias, lam, seq.mask)
    back = forward_map(x, seq.centre, seq.A, seq.bias, lam, seq.mask)
    print("round trip max error %.3e" % float(np.abs(back - gt).max()))
    print("inverse stats", round(stats.denominator_min, 4), round(stats.amplification_max, 4), stats.valid)

    phases = [(polygon_gate(n), lambda_of(n)) for n in (0, GUIDANCE_STEPS - 1, GUIDANCE_STEPS, 99)]
    print("gate/lambda (n=0,19,20,99):", phases)
    assert phases[0] == (0.0, float("inf"))
    assert phases[1] == (0.0, float("inf"))
    assert phases[2] == (1.0, 1.0)
    assert phases[3] == (1.0, 1.0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
