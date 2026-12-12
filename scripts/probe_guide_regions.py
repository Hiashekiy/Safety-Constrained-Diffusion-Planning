"""How usable is the guide trajectory at t=90 for region construction?"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from safety_diffusion.data import MazeDataset
from safety_diffusion.data.traj_map import wall_hits
from safety_diffusion.gauge import diffusion_schedule
from safety_diffusion.geometry.regions import build_region_sequence
from safety_diffusion.models import GaugeDiPPERPolicy
from safety_diffusion.sampling import make_iris_adapter, fixed_count_stations
from safety_diffusion.sampling.neural_iris_adapter import NeuralIRISError
from safety_diffusion.sampling.regions import regions_from_guide, snap_stations_to_free

CHECKPOINT = ROOT / "third_party/dipper/models/model_logg_epoch_5_batch_71999.pth"


def guide_trajectory(condition, traj_m, seed=0):
    gt_unit = (np.asarray(traj_m) + 5.0) / 5.0 - 1.0
    start = torch.tensor(gt_unit[[0]], dtype=torch.float32)
    goal = torch.tensor(gt_unit[[-1]], dtype=torch.float32)
    image = torch.as_tensor(condition).permute(2, 0, 1).unsqueeze(0)
    policy = GaugeDiPPERPolicy.from_checkpoint(CHECKPOINT, device="cpu")
    policy.eval()
    ab = diffusion_schedule()["alphas_cumprod"]
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((1, 180, 2))
    with torch.no_grad():
        obs = policy.encode_obs(image, start, goal)
        for t in range(99, 89, -1):
            eps = policy.base.predict_noise(torch.as_tensor(z, dtype=torch.float32),
                                            torch.tensor([t]), obs).numpy().astype(np.float64)
            x0 = (z - np.sqrt(1 - ab[t]) * eps) / np.sqrt(ab[t])
            if t > 90:
                z = np.sqrt(ab[t - 1]) * x0 + np.sqrt(1 - ab[t - 1]) * rng.standard_normal(x0.shape)
    return x0[0] * 5.0


def main() -> int:
    dataset = MazeDataset()
    adapter = make_iris_adapter(crop_m=2.0, patch_size=128, device="cpu")
    for mid, k in ((0, 0), (4813, 0)):
        blocked, traj_m, pair = dataset.sample(mid, k)
        guide = guide_trajectory(dataset.condition_image(int(pair[0])), traj_m)
        stations = fixed_count_stations(guide + 5.0, 90)
        snapped, moved, unrepaired = snap_stations_to_free(stations, blocked)
        print(f"maze_{mid} traj_{k}: guide wall hits {wall_hits(blocked, guide)}, "
              f"stations in walls {wall_hits(blocked, stations - 5.0)}, snapped {moved}, "
              f"unrepairable {unrepaired}")
        for label, pts in (("raw", stations), ("snapped", snapped)):
            try:
                regions = adapter.infer(blocked, pts, resolution_m=0.1, batch_size=90)
            except NeuralIRISError as exc:
                print(f"  {label}: adapter rejected the sample -> {exc}")
                continue
            offsets = [float((r.bias - r.A @ r.centre).min()) for r in regions]
            print(f"  {label}: min offset {min(offsets):.3f}, "
                  f"regions with d<=0 {sum(1 for o in offsets if o <= 0)}")
            try:
                seq = build_region_sequence(regions)
                print(f"  {label}: strict ok, overlap min {seq.diagnostics['overlap_area_min']:.3f} m^2")
            except Exception as exc:
                print(f"  {label}: strict failed -> {type(exc).__name__}: {exc}")
                seq = build_region_sequence(regions, on_invalid="copy_previous",
                                            stations_m=pts, blocked=blocked, resolution_m=0.1)
                reasons = [f"#{f['index']}" for f in seq.diagnostics["failed_regions"]]
                print(f"  {label}: repaired, copied {seq.diagnostics['copied_regions']} regions "
                      f"{reasons}, overlap min {seq.diagnostics['overlap_area_min']:.3f} m^2, "
                      f"min offset {seq.min_offset:.3f}, valid {seq.valid}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
