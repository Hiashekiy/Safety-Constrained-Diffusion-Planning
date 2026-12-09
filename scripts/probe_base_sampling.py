"""Check the base policy's plain DDPM sampling and the t=90 guide quality."""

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
from safety_diffusion.models import GaugeDiPPERPolicy
from safety_diffusion.sampling import fixed_count_stations

CHECKPOINT = ROOT / "third_party/dipper/models/model_logg_epoch_5_batch_71999.pth"


def to_world(path_unit: np.ndarray) -> np.ndarray:
    return path_unit * 5.0


def main() -> int:
    dataset = MazeDataset()
    blocked, traj_m, pair = dataset.sample(0, 0)
    gt_unit = (np.asarray(traj_m) + 5.0) / 5.0 - 1.0
    start = torch.tensor(gt_unit[[0]], dtype=torch.float32)
    goal = torch.tensor(gt_unit[[-1]], dtype=torch.float32)

    for flip in (False, True):
        image_np = blocked[::-1] if flip else blocked
        image = torch.as_tensor(np.repeat(image_np[None, None, ...].astype(np.float32), 3, axis=1))
        policy = GaugeDiPPERPolicy.from_checkpoint(CHECKPOINT, device="cpu")
        policy.eval()
        ab = diffusion_schedule()["alphas_cumprod"]
        rng = np.random.default_rng(0)
        z = rng.standard_normal((1, 180, 2))
        guide = None
        with torch.no_grad():
            obs = policy.encode_obs(image, start, goal)
            for t in range(99, -1, -1):
                eps = policy.base.predict_noise(torch.as_tensor(z, dtype=torch.float32),
                                                torch.tensor([t]), obs).numpy().astype(np.float64)
                x0 = (z - np.sqrt(1 - ab[t]) * eps) / np.sqrt(ab[t])
                if t == 90:
                    guide = x0.copy()
                if t == 0:
                    z = x0
                    break
                z = np.sqrt(ab[t - 1]) * x0 + np.sqrt(1 - ab[t - 1]) * rng.standard_normal(x0.shape)
        final = to_world(z[0])
        hits = wall_hits(blocked, final)
        print("flip=%s final wall hits %d, range x [%.2f, %.2f] y [%.2f, %.2f]" %
              (flip, hits, final[:, 0].min(), final[:, 0].max(), final[:, 1].min(), final[:, 1].max()))
        if guide is not None:
            g = to_world(guide[0])
            print("   guide wall hits %d, range x [%.2f, %.2f] y [%.2f, %.2f], stations inside map %d/90" %
                  (wall_hits(blocked, g), g[:, 0].min(), g[:, 0].max(), g[:, 1].min(), g[:, 1].max(),
                   int(((np.abs(g[:, 0]) < 5) & (np.abs(g[:, 1]) < 5)).sum())))
            st = fixed_count_stations(g + 5.0, 90)
            print("   guide stations wall hits", wall_hits(blocked, st - 5.0),
                  "inside map", int((((st - 5.0).__abs__() < 5).all(axis=1)).sum()))
            print("   guide start-goal error %.3f %.3f" % (np.abs(g[0] - traj_m[0]).max(), np.abs(g[-1] - traj_m[-1]).max()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
