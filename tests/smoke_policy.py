"""Smoke test: the Gauge policy reproduces the base network at initialisation."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from safety_diffusion.data import MazeDataset
from safety_diffusion.gauge import calibrate_lambda_max, gauge_scale_code, gauge_values
from safety_diffusion.geometry import build_region_sequence
from safety_diffusion.geometry.halfspaces import to_unit_box
from safety_diffusion.models import GaugeDiPPERPolicy
from safety_diffusion.sampling import NeuralIRISAdapter, fixed_count_stations

CHECKPOINT = ROOT / "third_party/dipper/models/model_logg_epoch_5_batch_71999.pth"


def main() -> int:
    torch.manual_seed(0)
    dataset = MazeDataset()
    blocked, traj, _ = dataset.sample(0, 0)
    stations = fixed_count_stations(traj + 5.0, 90)
    regions = NeuralIRISAdapter(crop_m=2.0, patch_size=128, device="cpu").infer(
        blocked, stations, resolution_m=0.1, batch_size=90)
    seq = build_region_sequence(regions)

    A_n, bias_n, centre_n = to_unit_box(seq.A, seq.bias, seq.centre)
    # The policy is fed unit-box geometry, the convention the training data build
    # and the sampler both use.
    A = torch.tensor(A_n, dtype=torch.float32)[None].repeat(2, 1, 1, 1)
    bias = torch.tensor(bias_n, dtype=torch.float32)[None].repeat(2, 1, 1)
    centre = torch.tensor(centre_n, dtype=torch.float32)[None].repeat(2, 1, 1)
    mask = torch.tensor(seq.mask, dtype=torch.bool)[None].repeat(2, 1, 1)

    gt = fixed_count_stations(traj + 5.0, 180)
    g = gauge_values(gt, seq.centre, seq.A, seq.bias, seq.mask)
    print("gauge of gt: max %.4f, lambda_max %.3f" % (g.max(), calibrate_lambda_max(g)))

    start = time.time()
    policy = GaugeDiPPERPolicy.from_checkpoint(CHECKPOINT, device="cpu")
    policy.eval()
    print("loaded in %.1f s" % (time.time() - start))
    print("parameter counts", policy.parameter_counts())

    sample = torch.rand(2, 180, 2) * 2.0 - 1.0
    timestep = torch.tensor([50, 50])
    image = torch.zeros(2, 3, 100, 100)
    coords = torch.tensor([[-0.5, -0.5], [0.5, 0.5]])

    with torch.no_grad():
        base_out = policy.base.predict_noise(sample, timestep, policy.encode_obs(image, coords, coords))

        code_zero = torch.zeros(2, 2)
        gate_zero = torch.zeros(2)
        out_gate0 = policy(sample=sample, timestep=timestep, obs_cond=None, image=image,
                           start=coords, goal=coords,
                           region_A=A, region_bias=bias, region_centre=centre, region_mask=mask,
                           gauge_scale_code=code_zero, polygon_gate=gate_zero)

        code = torch.tensor([gauge_scale_code(50, 68.4)] * 2)
        gate_one = torch.ones(2)
        out_zeroinit = policy(sample=sample, timestep=timestep, obs_cond=None, image=image,
                             start=coords, goal=coords,
                             region_A=A, region_bias=bias, region_centre=centre, region_mask=mask,
                             gauge_scale_code=code, polygon_gate=gate_one)

        with torch.no_grad():
            for head in policy.film.heads.values():
                head.proj.weight.add_(0.01 * torch.randn_like(head.proj.weight))
        out_perturbed = policy(sample=sample, timestep=timestep, obs_cond=None, image=image,
                               start=coords, goal=coords,
                               region_A=A, region_bias=bias, region_centre=centre, region_mask=mask,
                               gauge_scale_code=code, polygon_gate=gate_one)

    print("shape", tuple(out_gate0.shape))
    print("|gate=0 - base| %.3e" % float((out_gate0 - base_out).abs().max()))
    print("|zero-init - base| %.3e" % float((out_zeroinit - base_out).abs().max()))
    print("|perturbed - base| %.3e" % float((out_perturbed - base_out).abs().max()))
    assert torch.allclose(out_gate0, base_out, atol=1e-6)
    assert torch.allclose(out_zeroinit, base_out, atol=1e-6)
    assert (out_perturbed - base_out).abs().max() > 1e-4
    print("policy smoke ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
