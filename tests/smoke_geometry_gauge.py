"""Smoke test: 180 regions + gauge round trip on one maze_10k sample."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from safety_diffusion.data import MazeDataset
from safety_diffusion.gauge import (
    calibrate_lambda_max,
    forward_map,
    gauge_scale_code,
    gauge_values,
    gt_margins,
    inverse_map,
    lambda_of,
)
from safety_diffusion.geometry import build_region_sequence
from safety_diffusion.sampling import NeuralIRISAdapter, fixed_count_stations

ORIGIN = 5.0


def main() -> int:
    dataset = MazeDataset()
    blocked, traj, pair = dataset.sample(0, 0)
    print("sample maze_0 traj_0 ->", pair)

    stations = fixed_count_stations(traj + ORIGIN, 90)
    adapter = NeuralIRISAdapter(crop_m=2.0, patch_size=128, device="cpu")
    regions = adapter.infer(blocked, stations, resolution_m=0.1, batch_size=90)
    print("regions", len(regions), "crop_m", adapter.crop_m)

    seq = build_region_sequence(regions, length=180)
    print("sequence", len(seq), "kinds", seq.kinds[:4], seq.kinds[-2:])
    print("diagnostics", {k: round(v, 4) if isinstance(v, float) else v for k, v in seq.diagnostics.items()})
    assert seq.kinds[0] == "original" and seq.kinds[1] == "overlap" and seq.kinds[178] == "original"
    assert seq.kinds[179] == "terminal_copy"
    assert np.allclose(seq.centre[179], seq.centre[178])

    # centre rule: c_{2i-1} is the ellipse centre, c_{2i} the overlap centroid
    for i in (1, 2, 45, 89):
        assert np.allclose(seq.centre[2 * i - 2], regions[i - 1].centre)
    print("centre rules ok")

    gt = fixed_count_stations(traj + ORIGIN, 180)
    margins = gt_margins(gt, seq.centre, seq.A, seq.bias, seq.mask)
    g = gauge_values(gt, seq.centre, seq.A, seq.bias, seq.mask)
    print("gt g:", "min %.4f median %.4f max %.4f" % (g.min(), np.median(g), g.max()))
    print("gt margin positives", int((margins > 0).sum()), "/", margins.size)

    lam_max = calibrate_lambda_max(g, quantile=0.99, relative_shrink=0.01)
    print("lambda_max %.3f" % lam_max)
    lam = np.full(gt.shape[0], lambda_of(50, lam_max))
    x, stats = inverse_map(gt, seq.centre, seq.A, seq.bias, lam, seq.mask)
    back = forward_map(x, seq.centre, seq.A, seq.bias, lam, seq.mask)
    print("round trip max error %.3e" % float(np.abs(back - gt).max()))
    print("inverse stats", round(stats.denominator_min, 4), round(stats.amplification_max, 4), stats.valid)

    code = [gauge_scale_code(n, lam_max) for n in (0, 10, 50, 89, 99)]
    print("scale codes (n=0,10,50,89,99):", [(round(a, 4), b) for a, b in code])
    assert code[0] == (0.0, 0.0) and code[-1] == (0.0, 1.0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
