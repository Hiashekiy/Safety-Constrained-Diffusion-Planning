"""Oracle check of the sampling loop wiring, independent of network weights.

The fake policy reads the current latent back out of the Gauge-mapped network
input `x_t = F_{P,1}(z_t)` and returns the noise that maps the fixed clean
latent of the GT trajectory onto it. A correct loop therefore reproduces the GT
trajectory exactly; a wrong map argument or wrong noise algebra shows up as an
error of order metres.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from safety_diffusion.data import MazeDataset
from safety_diffusion.gauge import (CONSTRAINED_LAMBDA, LATENT_NOISE_SCALE,
                                    diffusion_schedule, gauge_values, inverse_map)
from safety_diffusion.sampling import make_iris_adapter, fixed_count_stations
from safety_diffusion.sampling.regions import regions_from_guide, regions_to_unit_box
from safety_diffusion.training import GaugeSampler


class OraclePolicy:
    """Returns the noise that would produce a fixed clean trajectory."""

    def __init__(self, target: np.ndarray, regions, alphas_cumprod: np.ndarray):
        self.target = target            # (1, 160, 2) unit box
        self.regions = regions
        self.alphas = alphas_cumprod

    def encode_obs(self, image, start, goal):  # pragma: no cover - unused
        return torch.zeros(image.shape[0], 516)

    def region_features(self, A, bias, centre, mask):  # pragma: no cover - unused
        return torch.zeros(A.shape[0], A.shape[1], 128)

    def __call__(self, sample, timestep, obs_cond=None, region_A=None, region_bias=None,
                 region_centre=None, region_mask=None, polygon_gate=0.0, **kwargs):
        t = int(timestep[0])
        alpha = float(self.alphas[t])
        A, bias, centre, mask = self.regions
        latent = sample.detach().numpy().astype(np.float64)
        if polygon_gate > 0.0:
            # the constrained phase feeds the network x_t = F_{P,1}(c + s u_t), while
            # the sampler carries u = (z - c) / s: invert the map, then undo the scale
            latent = inverse_map(latent, centre, A, bias, CONSTRAINED_LAMBDA, mask,
                                 strict=False, max_amplification=np.inf)[0]
            target = inverse_map(self.target, centre, A, bias, CONSTRAINED_LAMBDA, mask,
                                 strict=False, max_amplification=np.inf)[0]
            latent = (latent - centre) / LATENT_NOISE_SCALE
            target = (target - centre) / LATENT_NOISE_SCALE
        else:
            target = self.target
        eps = (latent - np.sqrt(alpha) * target) / np.sqrt(1.0 - alpha)
        return torch.as_tensor(eps, dtype=sample.dtype)


def main() -> int:
    device = "cpu"
    dataset = MazeDataset()
    blocked, traj_m, pair = dataset.sample(0, 0)
    print(f"sample maze_0 traj_0 -> map {pair[0]} ({pair[3]})")
    adapter = make_iris_adapter(crop_m=2.0, patch_size=128, device=device)
    seq, _ = regions_from_guide(traj_m, blocked, adapter, stations=80,
                                on_invalid="copy_previous")
    if not seq.valid:
        raise SystemExit("guide regions contain unverified copies: %s"
                         % seq.diagnostics["unverified_regions"])
    A, bias, centre, mask = regions_to_unit_box(seq)
    gt_unit = (np.asarray(traj_m) + 5.0) / 5.0 - 1.0
    target = fixed_count_stations(gt_unit, 160)
    g = gauge_values(target, centre, A, bias, mask)
    print("gt gauge max %.4f, copied %d" % (float(g.max()), seq.diagnostics["copied_regions"]))

    alphas = diffusion_schedule()["alphas_cumprod"]
    regions = (A[None], bias[None], centre[None], mask[None])
    policy = OraclePolicy(target[None], regions, alphas)
    sampler = GaugeSampler(policy, alphas_cumprod=alphas, device=device)

    def provider(guide_unit, device_name):
        return regions

    # The sampler now enforces the physical endpoints, so they are the GT ends.
    endpoints_start = torch.tensor(target[[0]], dtype=torch.float32)
    endpoints_goal = torch.tensor(target[[-1]], dtype=torch.float32)
    result = sampler.sample(image=torch.zeros(1, 3, 100, 100), start=endpoints_start,
                            goal=endpoints_goal, region_provider=provider, seed=0)
    out = result["trajectory"][0]
    error = np.linalg.norm(out - target, axis=1)
    print("oracle replay: max |error| %.3e m, mean %.3e m" %
          (float(error.max()) * 5.0, float(error.mean()) * 5.0))
    print("gauge of replay: max %.4f (target max %.4f)" %
          (float(gauge_values(out[None], centre[None], A[None], bias[None], mask[None]).max()),
           float(g.max())))
    print("log", result["log"])
    return 0 if float(error.max()) < 1e-6 else 1


if __name__ == "__main__":
    raise SystemExit(main())