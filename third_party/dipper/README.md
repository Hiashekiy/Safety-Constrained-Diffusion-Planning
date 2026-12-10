# DiPPeR 复现（纯 Python 推理）

> **2026-12-09 清理**：`src/dipper/planner.py`、`metrics.py`、`viz.py`、`cli.py` 以及依赖它们的 `scripts/` 与 `tests/` 已删除。
> 它们都是本复现版自己新增的东西（`estimate_path_steps`、`plan_global`、多候选择优、指标与绘图），上游 `RPL-CS-UCL/DiPPER_code_public` 里没有，本工程也不导入它们。
> 下文凡是提到 `plan` / `plan_global` / `evaluate_path` / `dipper.cli` 的段落都是历史记录，对应代码已不存在。

DiPPeR 是 ICRA 2024 的扩散式 2D 路径规划器：ResNet-18 编码占据地图，FiLM 条件化的 1D U-Net 在 DDPM 下采样一条从起点到终点的轨迹。
上游仓库 `RPL-CS-UCL/DiPPER_code_public` 把这套模型包在 ROS 里，训练与推理混在一起。
本子项目只做推理复现：加载官方发布的权重，输入一张占据地图和起终点，输出一条路径，给出量化指标，全程不依赖 ROS。

## 目录

```
dipper/
  assets/            samples/ 为官方训练集同分布成对样例（maze_occu_{1831,2086,2540,3603,6763}.png 与对应轨迹）；另保留上游遗留演示文件 maze_0.png、maze_occu_0.png、maze_0_traj_*.npy（见 NOTES 第 7 节）
  models/            权重放这里（不进版本库）
  src/dipper/        实现：nets / schedule / checkpoint / preprocess
  scripts/           只保留仍可运行的配对/诊断脚本（依赖已删模块的脚本已移除）
  tests/             pytest（planner / metrics 相关用例已随模块删除）
  docs/NOTES.md      保真度证据、问题排查与修复说明
```

## 准备

Python 3.9 以上，需要 `torch`、`torchvision`、`numpy`、`opencv-python`、`matplotlib`、`scipy`。

```powershell
cd dipper
pip install -e .
```

不想安装也可以，把源码目录放进路径即可：`$env:PYTHONPATH='src'`。

### 下载权重

权重约 320 MB，推理必需：`model_logg_epoch_5_batch_71999.pth`，来自 Hugging Face:

```
https://huggingface.co/jianwei-liu93/DiPPeR-Diffusion_2D_planner_model/resolve/main/model_logg_epoch_5_batch_71999.pth
```

放到 `dipper/models/`。仓库自带的脚本会断点续传并校验大小与 md5：

```powershell
python scripts/download_assets.py --proxy http://127.0.0.1:7890
```

本机已经下载到的文件大小 335,223,201 字节，md5 `feeaa55711083314b0abd2a0d903e601`。

### 训练数据（可选）

只有重新训练才需要，约 3.3 GB：

```
https://huggingface.co/datasets/jianwei-liu93/DiPPeR-Diffusion_2D_planner_training_dataset_example/resolve/main/data_20230908-113959_10k_maps_100_traj.zip
```

`python scripts/download_assets.py --dataset` 会把它下到 `dipper/data/`。

## 跑起来

### 自检权重

```powershell
python scripts/verify_checkpoint.py
```

它检查张量数量、元素总数、参数量是否等于 83,783,746，再前向一次编码器与噪声预测网络，最后做 20 步短采样。
全部通过时返回码为 0。

### 命令行规划

```powershell
python -m dipper.cli plan --map assets/samples/maze_occu_3603.png `
  --traj assets/samples/maze_3603_traj_25.npy `
  --path-steps auto --num-samples 8 `
  --out demo/cli_plan.png --json demo/cli_plan.json
```

`--traj` 给的是 `(2, T)` 的参考轨迹，取它的首尾点当起终点，并作为蓝线画进图里。
不给 `--traj` 时用 `--start X Y --goal X Y`（单位米，地图为 10 m × 10 m、原点在左下角）。
其余参数：`--seed`、`--path-steps`（默认 `160`，传 `auto` 按迷宫路径长度以 0.05 m/步 自动估算并取 4 的倍数）、`--num-samples`（默认 `1`，设为 `8` 可并行采样多条候选并择优无碰撞路径）、`--global-plan`（对超过 8 m 的跨迷宫长路径分段规划，每段 ≤ 7 m 仍由扩散模型生成）、`--diffusion-steps`（默认 `100`）、`--device`、`--encoding {auto,cost,ros_map,costmap_lethal}`、`--image-scale {raw,unit,byte}`、`--fail-on-collision`（有碰撞时退出码 3）。

```powershell
python -m dipper.cli check
```

打印 torch 版本、张量数量、参数量，以及是否与网络结构对齐。

### 批量示例

```powershell
python scripts/demo.py --seeds 0 1 2 3
```

生成 `demo/plan_seed0.png`（参考轨迹与采样轨迹对照）、`demo/grid.png`（多随机种子网格）、`demo/metrics.json`，并打印平均碰撞率。

### 作为库调用

```python
from dipper import evaluate_path, load_cost_map, load_map, load_policy, plan, plan_global, render_path

policy = load_policy("dipper/models/model_logg_epoch_5_batch_71999.pth")
cost = load_cost_map("dipper/assets/samples/maze_occu_3603.png")
image = load_map("dipper/assets/samples/maze_occu_3603.png")  # (100, 100, 3) float32，0 自由、100 墙
out = plan(policy, image, start=(-4.658, -0.604), goal=(-1.292, 4.627), path_steps=None, num_samples=8, seed=0, cost_map=cost)
metrics = evaluate_path(out.path, cost)
print(metrics.as_dict())
render_path(cost, out.path, out_path="plan.png", title="seed 0")
```

`plan` 返回 `PlanOutput`（`path` 为 (T, 2) 米制坐标，另有 `normalized`、`condition_image`、`candidates`、`to_json()`）。
若起终点跨迷宫总长超过训练视野 8 m，可调用 `plan_global(...)` 自动拆分为 ≤ 7 m 的子段并逐段用扩散采样拼接。
`evaluate_path` 返回 `PathMetrics`：路径长度、起点/终点误差、碰撞比例、最小clearance、最大代价、平均曲率。

## 约定（与训练管线一致）

- 地图 100 × 100 像素，分辨率 0.1 m/px，覆盖 `[-5, 5] × [-5, 5]` 米。
- 官方训练集（`data_20230908-113959_10k_maps_100_traj.zip`）中的 `maze_occu_*.png` 为严格二值 `0`（自由）/ `100`（1 像素细墙，墙体占比约 11%）；`ros_map` 编码（0/255 二值）会被自动识别并反转为 100 墙 / 0 自由；带膨胀层的旧 ROS 代价图（如 `assets/maze_occu_0.png`）可用 `--encoding costmap_lethal` 提取 `>= 99.5` 的致命障碍墙。
- 图像行索引对应世界 y，不翻转：把轨迹画到 `imshow(origin="upper")` 上时行号直接用 y 的像素下标。
- 网络内部把坐标归一化到 `[-5, 5]` 再除以 5，采样结束后再乘回 5，起终点每一步都被夹回真值。
- 图像整体幅度不影响结果：编码器第一层是 GroupNorm，对全局缩放不变。`raw`（0..100）、`unit`（0..1）、`byte`（除以 255）三种口径给出逐位相同的路径，默认用 `raw` 与训练一致。

## 复现结论

- 参数量 83,783,746，与上游网络逐张量对齐；`load_policy` 严格加载，缺键或形状不符会抛 `CheckpointMismatch` 并列出差异。
- 自研的 squaredcos_cap_v2 调度与 `diffusers.DDPMScheduler` 在 betas、alphas_cumprod、timesteps 上最大差小于 1e-7；单步更新在 t = 99、42、0 逐元素一致。
- 同一权重、同一地图、同一起终点、同一随机种子，本实现与上游 `model.py` 的输出逐点相同（$\max\lvert\Delta p\rvert < 10^{-6}$ m）。
- 在官方训练集同分布的 5 张成对地图 × 22 个规划任务 × 8 个种子上（`bench/matched/report.md`，`num_samples=8`）：
  - 局部视野内（≤ 8 m，`local` 120 次采样）：平均碰撞率 **0.0015**，**111/120（92.5%）完全无碰撞**，参考轨迹平均距离 0.02–0.18 m；`demo.py`（`maze_occu_3603`）8 个种子全部 0.0000 碰撞，与参考轨迹平均距离仅 0.016–0.023 m。
  - 跨迷宫长路径（12–26.4 m，`global` 56 次采样）：`plan_global` 平均碰撞率 **0.0036**，**36/56（64.3%）完全无碰撞**。

## 已知限制与修复说明

- 早期复现结果（`bench/raw/report.md` 碰撞率 0.096–0.419、0/120 无碰撞）差是因为三个配置/用法错误而非权重本身问题：
  1. 将 `plot_results/maze_occu_0.png`（带 2 m 膨胀层的灰度代价图，45.7% 墙体）当作训练分布输入，而实际训练数据 `maze_occu_*.png` 为二值 `0/100` 细墙图（11% 墙体）；
  2. 将 `ROS/diffusion_2d_planner/maps/maze_0.png` 与 `plot_results/maze_0_traj_*.npy`（来自两个不同的随机迷宫）混配评测；
  3. 忽略了模型按 160 步 × 0.05 m/步（约 8 m 视野）切片训练的物理尺度，对 1.18 m 短路径与 29–33 m 长路径一律硬编码 `path_steps=160`（且缺少 `path_steps % 4 == 0` 校验）。
- 1D U-Net 含有 2 级步长 2 下采样，因此 `path_steps` 必须 $\ge 8$ 且为 4 的倍数。
- 采样步数不能超过训练步数 100；`--diffusion-steps` 大于 100 且未传自定义 schedule 会报错，因为上游的 `plan` 默认取 1000 属于参数错误。
- 需要 100 × 100 的输入，其他尺寸会最近邻缩放到该尺寸。

## 上游相对本实现的差异

ROS 节点里三处问题已在复现中修正，细节见 `docs/NOTES.md`：
条件图被先除以 255 再判 `< 0.99` 从而恒为全零；`converter.index_to_position` 少乘分辨率且交换了 x/y；`plan` 默认 `diffusion_iter=1000` 超过训练步数。
