"""Time one panel sample (batch 1) and split the cost by stage.

The point of the split is to know where a single planning run spends its time,
not to benchmark throughput: every run here is one sample with one trajectory,
sequential, never batched. Batching would amortise the fixed costs and make the
per-plan number look better than it is.

    & $py scripts\profile_pipeline.py --device cuda --runs 3

Read the numbers on an idle GPU. Another process holding the device makes every
stage slower and the two configurations can even invert, so compare the split,
not the absolute seconds, when the machine is busy.

Stages are the ones a user waits for inside POST /api/sample:

    guidance      the 20 unconstrained reverse steps of the base network
    switch        safe search, Neural-IRIS regions and the Gauge assembly
    constrained   the 80 constrained reverse steps plus the decodes
    payload       the JSON the panel receives

The one-off model load is reported separately; it happens once per server, not
once per plan.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import panel_server as ps                                       # noqa: E402
import safety_diffusion.training.inference as inference          # noqa: E402
from safety_diffusion.sampling import ray_iris_adapter, neural_iris_adapter        # noqa: E402
from safety_diffusion.sampling import regions as sampling_regions  # noqa: E402

# "plan" is what a planner needs on its own; "view" exists only because the
# panel streams every step to a browser and must not be charged to the plan.
STAGES = [
    ("guidance_network", "引导阶段网络前向（每次一步）", "plan"),
    ("switch_search", "安全路径搜索（field-guided）", "plan"),
    ("switch_smooth", "路径平滑与抽稀", "plan"),
    ("switch_iris", "IRIS 区域预测（默认 ray_iris，80 站）", "plan"),
    ("switch_chebyshev", "区域序列与中心计算（160 区，按 centre_rule）", "plan"),
    ("encode_obs", "地图/起终点条件编码", "plan"),
    ("constrained_network", "约束阶段网络前向（每次一步）", "plan"),
    ("forward_map", "Gauge 正映射解码（每步 x_t 与 x0_hat）", "plan"),
    ("ddpm", "DDPM 后验更新（100 步，numpy）", "plan"),
    ("payload", "结果打包成 JSON（100 帧双点层 + 160 多边形）", "view"),
]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--map", type=int, default=233)
    parser.add_argument("--traj", type=int, default=14)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--runs", type=int, default=3, help="sequential single-sample runs")
    parser.add_argument("--model", default=ps.DEFAULT_MODEL, help="panel model preset")
    args = parser.parse_args()

    sync = torch.cuda.synchronize if args.device == "cuda" else (lambda: None)
    buckets: dict[str, float] = {}
    calls: dict[str, int] = {}

    def add(name: str, seconds: float) -> None:
        buckets[name] = buckets.get(name, 0.0) + seconds
        calls[name] = calls.get(name, 0) + 1

    def wrap(owner, name: str, bucket: str):
        original = getattr(owner, name)

        def timed(*a, **kw):
            sync()
            started = time.perf_counter()
            out = original(*a, **kw)
            sync()
            add(bucket, time.perf_counter() - started)
            return out

        setattr(owner, name, timed)
        return original

    started = time.perf_counter()
    core = ps.PanelCore(device=args.device)
    core.load()
    load_s = time.perf_counter() - started
    if not core.ready:
        print("model load failed: %s" % core.error, file=sys.stderr)
        return 1
    print("区域后端: %s（GAUGE_IRIS_BACKEND 可切换）" % type(core.adapter).__name__)

    # The sampler calls its own methods, so wrap the instance, and split the
    # policy call by the side flag to tell guidance steps from constrained ones.
    sampler = core._sampler_for(args.model)
    policy = wrap(sampler, "_policy_noise", "policy_all")

    def policy_split(sample, t, obs_cond, regions, gate, side):
        sync()
        began = time.perf_counter()
        out = policy(sample, t, obs_cond, regions, gate, side)
        sync()
        add("constrained_network" if side else "guidance_network",
            time.perf_counter() - began)
        return out

    sampler._policy_noise = policy_split
    buckets.pop("policy_all", None)
    calls.pop("policy_all", None)

    wrap(sampler, "_ddpm_step", "ddpm")
    wrap(sampler.policy, "encode_obs", "encode_obs")
    wrap(core, "_payload", "payload")
    wrap(inference, "forward_map", "forward_map")
    wrap(ps, "search_safe_path", "switch_search")
    wrap(ps, "smooth_path", "switch_smooth")
    wrap(ps, "simplify_path", "switch_smooth")
    wrap(ps, "regions_from_guide_detailed", "switch_all")
    wrap(sampling_regions, "build_region_sequence", "switch_chebyshev")
    wrap(neural_iris_adapter.NeuralIRISAdapter, "infer", "switch_iris")
    wrap(ray_iris_adapter.RayIRISAdapter, "infer", "switch_iris")

    traj = core.traj_payload(args.map, args.traj)
    start, goal = traj["start_unit"], traj["goal_unit"]

    # A planner does not need the per-step recording the panel streams to the
    # browser, so measure that configuration directly instead of subtracting.
    blocked = np.asarray(core.dataset.blocked(args.map))
    image = torch.as_tensor(np.asarray(core.dataset.condition_image(args.map))
                            ).permute(2, 0, 1).unsqueeze(0).float()
    start_t = torch.tensor(np.asarray(start, dtype=np.float32)[None], dtype=torch.float32)
    goal_t = torch.tensor(np.asarray(goal, dtype=np.float32)[None], dtype=torch.float32)

    def bare_provider(guide_unit, device_name):
        guide = np.asarray(guide_unit[0], dtype=np.float64)
        path_m, _ = ps.search_safe_path(blocked, guide, inflation_cells=core.inflation)
        smoothed = ps.simplify_path(ps.smooth_path(path_m, iterations=3), tolerance_m=0.05)
        seq, _, _ = ps.regions_from_guide_detailed(smoothed - 0.5 * ps.MAP_SIZE_M, blocked,
                                                   core.adapter, stations=core.stations,
                                                   on_invalid="copy_previous")
        A, bias, centre, mask = ps.regions_to_unit_box(seq)
        return A[None], bias[None], centre[None], mask[None]

    bare = []
    for _ in range(max(1, args.runs)):
        sync()
        began = time.perf_counter()
        sampler.sample(image=image, start=start_t, goal=goal_t,
                       region_provider=bare_provider, seed=args.seed, record_steps=False)
        sync()
        bare.append(time.perf_counter() - began)

    runs = []
    for _ in range(max(1, args.runs)):
        buckets.clear()
        calls.clear()
        sync()
        began = time.perf_counter()
        payload = core.sample(args.map, start, goal, args.seed, model=args.model)
        sync()
        runs.append({"total": time.perf_counter() - began,
                     "buckets": dict(buckets), "calls": dict(calls)})

    # switch_all wraps the whole region build and contains iris + chebyshev;
    # drop it so the stage rows do not double count.
    for run in runs:
        run["buckets"].pop("switch_all", None)

    steady = runs[1:] or runs
    means = {name: float(np.mean([r["buckets"].get(name, 0.0) for r in steady])) for name, _, _ in STAGES}
    mean_total = float(np.mean([r["total"] for r in steady]))
    instrumented = sum(means.values())

    print("模型加载（一次性，进程启动）: %.2f s" % load_s)
    print("面板一次请求总时长: 运行 %s 秒，稳定值 %.2f s（批次 1，顺序执行）"
          % (["%.2f" % r["total"] for r in runs], mean_total))
    print("")
    print("%-34s %3s %10s %8s %8s %8s" % ("阶段", "类", "秒", "占比", "调用", "每次 ms"))
    for name, label, kind in STAGES:
        share = 100.0 * means[name] / mean_total if mean_total else 0.0
        per_call = 1000.0 * means[name] / max(calls.get(name, 0), 1)
        print("%-34s %3s %10.4f %7.1f%% %8d %8.2f"
              % (label, "视" if kind == "view" else "推", means[name], share,
                 runs[-1]["calls"].get(name, 0), per_call))
    other = mean_total - instrumented
    print("%-34s %3s %10.4f %7.1f%%" % ("地图读取、numpy 更新、Python 调度等", "推", other,
                                        100.0 * other / mean_total if mean_total else 0.0))
    print("%-34s %3s %10.4f %7.1f%%" % ("合计", "", mean_total, 100.0))
    plan = sum(means[name] for name, _, kind in STAGES if kind == "plan") + other
    view = sum(means[name] for name, _, kind in STAGES if kind == "view")
    print("")
    print("单次规划本身（推理 + 建区域）: %.3f s" % plan)
    print("只为可视化的附加开销        : %.3f s（其中记录每步 x0_hat 与打包 JSON）" % view)
    print("")
    print("直接测的纯规划（record_steps=False，无载荷）: 运行 %s 秒，稳定值 %.3f s"
          % (["%.2f" % t for t in bare], float(np.mean(bare[1:] or bare))))
    print("")
    print("结果自检: 帧数 %d，最终撞墙 %d，区域内比例 %.0f%%，载荷 %.0f KB"
          % (len(payload["frames"]), payload["final"]["wall_hits"],
             100.0 * payload["final"]["inside_fraction"],
             len(json.dumps(payload)) / 1024.0))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
