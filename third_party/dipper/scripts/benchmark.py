"""Benchmark the released DiPPeR weights on matched training-distribution pairs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dipper import (  # noqa: E402
    MapSpec,
    evaluate_path,
    load_cost_map,
    load_map,
    load_policy,
    plan,
    plan_global,
    render_grid,
)

RESAMPLE_POINTS = 64
NEWLINE = chr(10)


def resample_by_arclength(path, points):
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    cumulative = np.concatenate([[0.0], np.cumsum(seg)])
    if cumulative[-1] <= 0:
        return np.repeat(path[:1], points, axis=0)
    targets = np.linspace(0.0, cumulative[-1], points)
    return np.stack([np.interp(targets, cumulative, path[:, k]) for k in range(path.shape[1])], axis=1)


def pairwise_rmse(paths):
    arcs = [resample_by_arclength(np.asarray(p, dtype=np.float64), RESAMPLE_POINTS) for p in paths]
    n = len(arcs)
    out = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            delta = arcs[i] - arcs[j]
            out[i, j] = out[j, i] = float(np.sqrt(np.mean(np.sum(delta ** 2, axis=1))))
    return out


def route_classes(distances, tolerance):
    n = distances.shape[0]
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i in range(n):
        for j in range(i + 1, n):
            if distances[i, j] <= tolerance:
                parent[find(i)] = find(j)
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return sorted(groups.values(), key=lambda g: -len(g))


def discover_matched_pairs(samples_dir: Path):
    """Discover matched (map, traj, mode) test pairs in assets/samples/."""
    pairs = []
    for map_path in sorted(samples_dir.glob("maze_occu_*.png")):
        mid = map_path.stem.split("maze_occu_")[1]
        for traj_path in sorted(samples_dir.glob(f"maze_{mid}_traj_*.npy")):
            waypoints = np.load(traj_path).astype(np.float64).T
            if len(waypoints) >= 160:
                seg = waypoints[:160]
                pairs.append({
                    "name": f"{traj_path.stem}_seg160",
                    "map": map_path,
                    "start": seg[0],
                    "goal": seg[-1],
                    "reference": seg,
                    "mode": "local",
                })
            mode = "global" if len(waypoints) > 160 else "local"
            pairs.append({
                "name": traj_path.stem,
                "map": map_path,
                "start": waypoints[0],
                "goal": waypoints[-1],
                "reference": waypoints,
                "mode": mode,
            })
    return pairs


def main(argv=None) -> int:
    root = Path(__file__).resolve().parents[1]
    default_device = "cuda" if torch.cuda.is_available() else "cpu"
    parser = argparse.ArgumentParser(description="Benchmark DiPPeR over matched dataset pairs.")
    parser.add_argument("--checkpoint", type=Path, default=root / "models" / "model_logg_epoch_5_batch_71999.pth")
    parser.add_argument("--samples-dir", type=Path, default=root / "assets" / "samples")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(8)))
    parser.add_argument("--num-samples", type=int, default=8)
    parser.add_argument("--diffusion-steps", type=int, default=100)
    parser.add_argument("--cluster-tol", type=float, default=0.5)
    parser.add_argument("--device", default=default_device)
    parser.add_argument("--out-dir", type=Path, default=root / "bench" / "matched")
    args = parser.parse_args(argv)

    spec = MapSpec()
    policy = load_policy(args.checkpoint, device=args.device)
    pairs = discover_matched_pairs(args.samples_dir)
    if not pairs:
        raise FileNotFoundError(f"no matched pairs found under {args.samples_dir}")

    paths_dir = args.out_dir / "paths"
    paths_dir.mkdir(parents=True, exist_ok=True)
    records = []
    overview = []

    for pair in pairs:
        map_path = pair["map"]
        cost = load_cost_map(map_path, spec=spec)
        image = load_map(map_path, spec=spec)
        sampled = []
        for seed in args.seeds:
            if pair["mode"] == "global":
                result = plan_global(
                    policy, image, pair["start"], pair["goal"], spec=spec,
                    diffusion_steps=args.diffusion_steps, seed=seed,
                    device=args.device, num_samples=args.num_samples, cost_map=cost,
                )
            else:
                result = plan(
                    policy, image, pair["start"], pair["goal"], spec=spec,
                    path_steps=None, diffusion_steps=args.diffusion_steps, seed=seed,
                    device=args.device, num_samples=args.num_samples, cost_map=cost,
                )
            np.save(paths_dir / f"{map_path.stem}_{pair['name']}_s{seed}.npy", result.path)
            sampled.append(result.path)

        distances = pairwise_rmse(sampled)
        groups = route_classes(distances, args.cluster_tol)
        np.save(paths_dir / f"{map_path.stem}_{pair['name']}_rmse.npy", distances)
        rows = []
        for seed, path in zip(args.seeds, sampled):
            metrics = evaluate_path(path, cost, spec=spec)
            gap = np.linalg.norm(path[:, None, :] - pair["reference"][None, :, :], axis=2).min(axis=1).mean()
            rows.append({
                "map": str(map_path), "mode": pair["mode"], "pair": pair["name"],
                "seed": seed, **metrics.as_dict(),
                "mean_distance_to_reference_m": round(float(gap), 4),
            })
        gt = evaluate_path(pair["reference"], cost, spec=spec)
        collision = np.array([r["collision_fraction"] for r in rows])
        length = np.array([r["path_length_m"] for r in rows])
        gap = np.array([r["mean_distance_to_reference_m"] for r in rows])
        off = distances[~np.eye(len(distances), dtype=bool)] if len(distances) > 1 else np.array([0.0])
        summary = {
            "map": str(map_path),
            "mode": pair["mode"],
            "pair": pair["name"],
            "seeds": len(rows),
            "collision_mean": round(float(collision.mean()), 4),
            "collision_min": round(float(collision.min()), 4),
            "collision_max": round(float(collision.max()), 4),
            "collision_zero_seeds": int((collision == 0).sum()),
            "length_mean_m": round(float(length.mean()), 4),
            "gt_collision": round(float(gt.collision_fraction), 4),
            "gt_length_m": round(float(gt.path_length_m), 4),
            "gt_error_mean_m": round(float(gap.mean()), 4),
            "rmse_mean_m": round(float(off.mean()), 4),
            "route_classes": [[int(i) for i in g] for g in groups],
        }
        records.append({"summary": summary, "runs": rows})
        if len(overview) < 12:
            overview.append((f"{pair['name']} ({pair['mode']}) c={collision.mean():.3f}", sampled[0]))
        print(
            f"[{pair['mode']:6s}] {pair['name']:26s}: coll={collision.mean():.4f} "
            f"zero={int((collision == 0).sum())}/{len(rows)} gt_coll={gt.collision_fraction:.4f} "
            f"len={length.mean():.2f} (gt {gt.path_length_m:.2f})"
        )

    # render overview grid on first 12 cases using their respective cost maps
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from dipper.viz import _decorate, _to_pixels
    ncols = 4
    nrows = int(np.ceil(len(overview) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.8 * ncols, 2.8 * nrows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (title, path_w), pair in zip(axes.ravel(), overview, pairs):
        c_map = load_cost_map(pair["map"], spec=spec)
        _decorate(ax, c_map, spec, title)
        pg = _to_pixels(pair["reference"], spec)
        pp = _to_pixels(path_w, spec)
        ax.plot(pg[:, 0], pg[:, 1], color="tab:blue", lw=1.0, alpha=0.55)
        ax.plot(pp[:, 0], pp[:, 1], color="tab:red", lw=1.3)
        ax.scatter([pp[0, 0]], [pp[0, 1]], c="lime", s=10, zorder=5)
        ax.scatter([pp[-1, 0]], [pp[-1, 1]], c="gold", s=10, zorder=5)
    fig.tight_layout()
    fig.savefig(args.out_dir / "overview_matched.png", dpi=130)
    plt.close(fig)

    (args.out_dir / "metrics.json").write_text(
        json.dumps(
            {
                "num_samples": args.num_samples,
                "diffusion_steps": args.diffusion_steps,
                "pairs": records,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    lines = [
        "# Benchmark on matched training-distribution pairs",
        "",
        f"- num_samples (batch): {args.num_samples}, diffusion steps: {args.diffusion_steps}",
        f"- seeds per pair: {len(args.seeds)}, route tolerance: {args.cluster_tol:.2f} m",
        "",
        "| map | pair | mode | collision mean | zero-collision seeds | GT collision | length (m) | GT length (m) | GT error (m) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for entry in records:
        s = entry["summary"]
        lines.append(
            f"| {Path(s['map']).stem} | {s['pair']} | {s['mode']} | {s['collision_mean']:.4f} | "
            f"{s['collision_zero_seeds']}/{s['seeds']} | {s['gt_collision']:.4f} | "
            f"{s['length_mean_m']:.2f} | {s['gt_length_m']:.2f} | {s['gt_error_mean_m']:.2f} |"
        )
    (args.out_dir / "report.md").write_text(NEWLINE.join(lines) + NEWLINE, encoding="utf-8")
    print(f"written to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
