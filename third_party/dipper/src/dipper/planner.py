"""The sampling loop: DDPM over a 2-D waypoint trajectory."""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch

from .metrics import OCCUPIED_COST, clearance_field, evaluate_path
from .nets import DiPPERPolicy
from .preprocess import MapSpec, load_cost_map, load_map, normalized_to_world, world_to_normalized
from .schedule import DDPMSchedule

DEFAULT_PATH_STEPS = 160
DEFAULT_DIFFUSION_STEPS = 100
TRAIN_STEP_SIZE_M = 0.05
MIN_PATH_STEPS = 8


@dataclass
class PlanOutput:
    """One sampled plan plus the bookkeeping needed to reproduce it."""

    path: np.ndarray
    normalized: np.ndarray
    condition_image: np.ndarray
    path_steps: int
    diffusion_steps: int
    seed: Optional[int]
    device: str
    frames: Optional[List[np.ndarray]] = None
    clean_frames: Optional[List[np.ndarray]] = None
    candidates: Optional[np.ndarray] = None

    def to_json(self) -> dict:
        return {
            "path_steps": self.path_steps,
            "diffusion_steps": self.diffusion_steps,
            "seed": self.seed,
            "device": self.device,
            "path_length_m": float(
                np.linalg.norm(np.diff(self.path, axis=0), axis=1).sum()
            ),
            "start": [float(v) for v in self.path[0]],
            "goal": [float(v) for v in self.path[-1]],
        }


def as_condition_image(image) -> np.ndarray:
    """Accept a path, a (H, W) grid or a (H, W, 3) image and return the network input."""
    if isinstance(image, (str, Path)):
        return load_map(image)
    arr = np.asarray(image, dtype=np.float32)
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=2)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"expected a (H, W, 3) conditioning image, got shape {arr.shape}")
    return arr


def _resolve_cost_map(
    image,
    cond_image: np.ndarray,
    cost_map: Optional[np.ndarray],
    spec: MapSpec,
) -> np.ndarray:
    if cost_map is not None:
        return np.asarray(cost_map, dtype=np.float32)
    if isinstance(image, (str, Path)):
        return load_cost_map(image, spec=spec)
    grid = cond_image[..., 0]
    if float(np.max(grid)) <= 1.5:
        return (grid * 100.0).astype(np.float32)
    return grid.astype(np.float32)


def _nearest_free_cell(
    free: np.ndarray,
    row: int,
    col: int,
    max_radius: int = 5,
) -> Optional[Tuple[int, int]]:
    h, w = free.shape
    r0 = max(0, min(h - 1, row))
    c0 = max(0, min(w - 1, col))
    if free[r0, c0]:
        return r0, c0
    for rad in range(1, max_radius + 1):
        best = None
        best_d2 = 1e9
        for dr in range(-rad, rad + 1):
            for dc in range(-rad, rad + 1):
                nr, nc = r0 + dr, c0 + dc
                if 0 <= nr < h and 0 <= nc < w and free[nr, nc]:
                    d2 = dr * dr + dc * dc
                    if d2 < best_d2:
                        best_d2 = d2
                        best = (nr, nc)
        if best is not None:
            return best
    return None


def _shortest_free_path(
    cost_map: np.ndarray,
    start: Sequence[float],
    goal: Sequence[float],
    spec: MapSpec = MapSpec(),
    occupied_cost: float = OCCUPIED_COST,
) -> Tuple[Optional[np.ndarray], Optional[float]]:
    """8-connected Dijkstra on the occupancy grid to measure maze path length."""
    free = np.asarray(cost_map) < occupied_cost
    sr_f, sc_f = spec.world_to_pixel(float(start[0]), float(start[1]))
    gr_f, gc_f = spec.world_to_pixel(float(goal[0]), float(goal[1]))
    s_cell = _nearest_free_cell(free, int(round(sr_f)), int(round(sc_f)))
    g_cell = _nearest_free_cell(free, int(round(gr_f)), int(round(gc_f)))
    if s_cell is None or g_cell is None:
        return None, None

    h, w = free.shape
    dist = np.full((h, w), np.inf, dtype=np.float64)
    parent = np.full((h, w, 2), -1, dtype=np.int32)
    dist[s_cell] = 0.0
    pq: List[Tuple[float, int, int]] = [(0.0, s_cell[0], s_cell[1])]
    neighbors = (
        (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
        (-1, -1, math.sqrt(2.0)), (-1, 1, math.sqrt(2.0)),
        (1, -1, math.sqrt(2.0)), (1, 1, math.sqrt(2.0)),
    )

    while pq:
        d, r, c = heapq.heappop(pq)
        if d > dist[r, c]:
            continue
        if (r, c) == g_cell:
            break
        for dr, dc, step_px in neighbors:
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w and free[nr, nc]:
                if dr != 0 and dc != 0 and not (free[r + dr, c] and free[r, c + dc]):
                    continue
                nd = d + step_px * spec.resolution
                if nd < dist[nr, nc]:
                    dist[nr, nc] = nd
                    parent[nr, nc] = (r, c)
                    heapq.heappush(pq, (nd, nr, nc))

    if not np.isfinite(dist[g_cell]):
        return None, None

    cells: List[Tuple[int, int]] = []
    cur = g_cell
    while cur != (-1, -1):
        cells.append(cur)
        pr, pc = int(parent[cur[0], cur[1], 0]), int(parent[cur[0], cur[1], 1])
        if pr < 0:
            break
        cur = (pr, pc)
    cells.reverse()
    pts = np.array([spec.pixel_to_world(r, c) for r, c in cells], dtype=np.float64)
    pts[0] = np.asarray(start, dtype=np.float64)
    pts[-1] = np.asarray(goal, dtype=np.float64)
    length = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
    return pts, length


def estimate_path_steps(
    start: Sequence[float],
    goal: Sequence[float],
    cost_map: Optional[np.ndarray] = None,
    spec: MapSpec = MapSpec(),
    step_size_m: float = TRAIN_STEP_SIZE_M,
    min_steps: int = 16,
    max_steps: int = DEFAULT_PATH_STEPS,
) -> int:
    """Estimate a valid UNet path_steps (~0.05 m/waypoint, multiple of 4)."""
    start_a = np.asarray(start, dtype=np.float64)
    goal_a = np.asarray(goal, dtype=np.float64)
    est_len = float(np.linalg.norm(goal_a - start_a)) * 1.15
    if cost_map is not None:
        _, maze_len = _shortest_free_path(cost_map, start_a, goal_a, spec=spec)
        if maze_len is not None:
            # Pixel-grid Dijkstra hugs corners; smooth corridor-centered turns add ~15% length.
            est_len = maze_len * 1.15
    raw = max(1, int(round(est_len / step_size_m)) + 1)
    rounded = ((raw + 2) // 4) * 4
    return max(min_steps, min(max_steps, rounded))


def _validate_path_steps(path_steps: int) -> int:
    steps = int(path_steps)
    if steps < MIN_PATH_STEPS or steps % 4 != 0:
        raise ValueError(
            f"path_steps={steps} must be >= {MIN_PATH_STEPS} and a multiple of 4 "
            "(the 1-D U-Net has two stride-2 downsampling stages)"
        )
    return steps


def _clamp_endpoints(x: torch.Tensor, start: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
    x = x.clone()
    x[:, 0, :] = start
    x[:, -1, :] = goal
    return x


@torch.no_grad()
def plan(
    policy: DiPPERPolicy,
    image,
    start: Sequence[float],
    goal: Sequence[float],
    spec: MapSpec = MapSpec(),
    path_steps: Optional[int] = DEFAULT_PATH_STEPS,
    diffusion_steps: int = DEFAULT_DIFFUSION_STEPS,
    seed: Optional[int] = 0,
    device: str | torch.device = "cpu",
    schedule: Optional[DDPMSchedule] = None,
    keep_frames: bool = False,
    keep_clean_frames: bool = False,
    num_samples: int = 1,
    cost_map: Optional[np.ndarray] = None,
) -> PlanOutput:
    """Sample a path from start to goal through the occupancy image.

    start and goal are world coordinates in metres. The endpoints are clamped to
    the sampled trajectory at every denoising step, exactly as upstream does, so
    the returned path starts and ends at the requested points.

    When ``path_steps`` is ``None``, the waypoint count is estimated from the
    maze distance at the training density (~0.05 m/step, rounded to a multiple of
    4 in [16, 160]). When ``num_samples > 1``, a batch of candidates is denoised
    together and the candidate with lowest collision (then shortest length) is
    returned.
    """
    if diffusion_steps > DEFAULT_DIFFUSION_STEPS and schedule is None:
        raise ValueError(
            f"diffusion_steps={diffusion_steps} exceeds the 100 training steps of the "
            "released model; diffusers rejects out-of-range timesteps"
        )
    if int(num_samples) < 1:
        raise ValueError(f"num_samples={num_samples} must be >= 1")
    batch = int(num_samples)

    cond_image = as_condition_image(image)
    eval_cost = _resolve_cost_map(image, cond_image, cost_map, spec)
    resolved_steps = _validate_path_steps(
        estimate_path_steps(start, goal, cost_map=eval_cost, spec=spec)
        if path_steps is None
        else path_steps
    )

    device = torch.device(device)
    schedule = (schedule or DDPMSchedule.squaredcos_cap_v2()).to(device)

    image_t = torch.as_tensor(cond_image, dtype=torch.float32, device=device)
    image_t = image_t.permute(2, 0, 1).unsqueeze(0)
    start_np = world_to_normalized(np.asarray(start, dtype=np.float32))
    goal_np = world_to_normalized(np.asarray(goal, dtype=np.float32))
    start_t = torch.as_tensor(start_np, dtype=torch.float32, device=device).unsqueeze(0)
    goal_t = torch.as_tensor(goal_np, dtype=torch.float32, device=device).unsqueeze(0)

    cond = policy.encode_obs(image_t, start_t, goal_t)
    if batch > 1:
        cond = cond.expand(batch, -1)
        start_b = start_t.expand(batch, -1)
        goal_b = goal_t.expand(batch, -1)
    else:
        start_b = start_t
        goal_b = goal_t

    generator = None
    if seed is not None:
        generator = torch.Generator(device=device.type).manual_seed(int(seed))

    def randn(shape) -> torch.Tensor:
        return torch.randn(shape, generator=generator, device=device, dtype=torch.float32)

    sample = _clamp_endpoints(randn((batch, resolved_steps, 2)), start_b, goal_b)
    frames: Optional[List[np.ndarray]] = [] if keep_frames else None
    clean_batch_frames: Optional[List[np.ndarray]] = [] if keep_clean_frames else None
    timesteps = schedule.timesteps(diffusion_steps)

    for i, t in enumerate(timesteps):
        next_t = int(timesteps[i + 1]) if i + 1 < len(timesteps) else -1
        sample = _clamp_endpoints(sample, start_b, goal_b)
        t_batch = torch.full((batch,), int(t), device=device, dtype=torch.long)
        model_output = policy.predict_noise(sample, t_batch, cond)
        if clean_batch_frames is not None:
            x0_hat = _clamp_endpoints(schedule.predict_x0(model_output, sample, int(t)), start_b, goal_b)
            clean_batch_frames.append(normalized_to_world(x0_hat.detach().cpu().numpy()).astype(np.float32))
        sample = schedule.step(model_output, sample, int(t), next_t, noise=randn(sample.shape))
        sample = _clamp_endpoints(sample, start_b, goal_b)
        if frames is not None:
            frames.append(sample[0].detach().cpu().numpy().copy())

    norm_all = sample.detach().cpu().numpy().astype(np.float32)
    world_all = normalized_to_world(norm_all)

    if batch == 1:
        clean_frames = None if clean_batch_frames is None else [f[0] for f in clean_batch_frames]
        return PlanOutput(
            path=world_all[0],
            normalized=norm_all[0],
            condition_image=cond_image,
            path_steps=resolved_steps,
            diffusion_steps=int(diffusion_steps),
            seed=seed,
            device=str(device),
            frames=frames,
            clean_frames=clean_frames,
        )

    best_idx = 0
    best_score = None
    for idx in range(batch):
        metrics = evaluate_path(world_all[idx], eval_cost, spec=spec)
        score = (
            metrics.collision_fraction > 0.0,
            round(metrics.collision_fraction, 6),
            metrics.max_cost_along_path,
            metrics.path_length_m,
        )
        if best_score is None or score < best_score:
            best_score = score
            best_idx = idx

    clean_frames = None if clean_batch_frames is None else [f[best_idx] for f in clean_batch_frames]
    return PlanOutput(
        path=world_all[best_idx],
        normalized=norm_all[best_idx],
        condition_image=cond_image,
        path_steps=resolved_steps,
        diffusion_steps=int(diffusion_steps),
        seed=seed,
        device=str(device),
        frames=frames,
        clean_frames=clean_frames,
        candidates=world_all,
    )


def _nudge_to_corridor_center(
    point_world: np.ndarray,
    clearance: np.ndarray,
    spec: MapSpec,
    radius_px: int = 3,
) -> np.ndarray:
    r_f, c_f = spec.world_to_pixel(float(point_world[0]), float(point_world[1]))
    r0 = max(0, min(spec.size - 1, int(round(r_f))))
    c0 = max(0, min(spec.size - 1, int(round(c_f))))
    r_lo, r_hi = max(0, r0 - radius_px), min(spec.size, r0 + radius_px + 1)
    c_lo, c_hi = max(0, c0 - radius_px), min(spec.size, c0 + radius_px + 1)
    patch = clearance[r_lo:r_hi, c_lo:c_hi]
    if patch.size == 0 or float(patch.max()) <= 0.0:
        return point_world
    dr, dc = np.unravel_index(int(np.argmax(patch)), patch.shape)
    wx, wy = spec.pixel_to_world(r_lo + dr, c_lo + dc)
    return np.array([wx, wy], dtype=np.float64)


def plan_global(
    policy: DiPPERPolicy,
    image,
    start: Sequence[float],
    goal: Sequence[float],
    spec: MapSpec = MapSpec(),
    max_segment_m: float = 7.0,
    diffusion_steps: int = DEFAULT_DIFFUSION_STEPS,
    seed: Optional[int] = 0,
    device: str | torch.device = "cpu",
    schedule: Optional[DDPMSchedule] = None,
    num_samples: int = 8,
    cost_map: Optional[np.ndarray] = None,
) -> PlanOutput:
    """Plan paths of arbitrary length by splitting >8 m routes into <=7 m subgoals.

    Each sub-segment stays within DiPPeR's 160-step (~8 m) training horizon and
    is denoised purely by the diffusion model.
    """
    cond_image = as_condition_image(image)
    eval_cost = _resolve_cost_map(image, cond_image, cost_map, spec)
    guide, total_len = _shortest_free_path(eval_cost, start, goal, spec=spec)

    if guide is None or total_len is None or total_len <= max_segment_m:
        return plan(
            policy,
            cond_image,
            start,
            goal,
            spec=spec,
            path_steps=None,
            diffusion_steps=diffusion_steps,
            seed=seed,
            device=device,
            schedule=schedule,
            num_samples=num_samples,
            cost_map=eval_cost,
        )

    num_segments = max(2, int(math.ceil(total_len / max_segment_m)))
    seg = np.linalg.norm(np.diff(guide, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    targets = np.linspace(0.0, total_len, num_segments + 1)
    waypoints = np.stack(
        [np.interp(targets, cum, guide[:, k]) for k in range(2)], axis=1
    )
    clear = clearance_field(eval_cost, spec=spec)
    for idx in range(1, len(waypoints) - 1):
        waypoints[idx] = _nudge_to_corridor_center(waypoints[idx], clear, spec=spec)

    pieces: List[np.ndarray] = []
    for idx in range(num_segments):
        seg_seed = None if seed is None else int(seed) + idx
        seg_out = plan(
            policy,
            cond_image,
            waypoints[idx],
            waypoints[idx + 1],
            spec=spec,
            path_steps=None,
            diffusion_steps=diffusion_steps,
            seed=seg_seed,
            device=device,
            schedule=schedule,
            num_samples=num_samples,
            cost_map=eval_cost,
        )
        pieces.append(seg_out.path if idx == 0 else seg_out.path[1:])

    stitched = np.concatenate(pieces, axis=0).astype(np.float32)
    return PlanOutput(
        path=stitched,
        normalized=world_to_normalized(stitched),
        condition_image=cond_image,
        path_steps=int(len(stitched)),
        diffusion_steps=int(diffusion_steps),
        seed=seed,
        device=str(torch.device(device)),
    )
