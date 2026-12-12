# iris_region 融合库：冻结目录与接口

本文件是这次整理的唯一依据。实现子任务只能按这里的目录、命名与签名落地，改动要先回到 Lead。

## 1 目标

Neural-IRIS 里现在有两套算法：一套直接回归椭圆中心（`free_center`），一套把中心约束在射线上（`ray_center`）。整理成一个库 `iris_region`：共用部分放在 `common`，两套算法各自独立目录、各自配置、各自训练入口，对外提供统一的预测接口，并内置批量加速。

## 2 目录

```text
iris_region/                        项目目录
├── iris_region/                    包本体
│   ├── __init__.py                 对外 API 与版本号
│   ├── common/
│   │   ├── __init__.py
│   │   ├── ellipse.py              椭圆采样、二次型、软掩膜、模板点
│   │   ├── raster.py               占据图切 patch、障碍边界点、距离场
│   │   ├── rays.py                 supercover DDA 射线投射
│   │   ├── halfspaces.py           椭圆转半空间、半空间转顶点
│   │   └── metrics.py              精确碰撞判据、IoU、中心/轴/角误差
│   ├── free_center/
│   │   ├── __init__.py
│   │   ├── model.py                自由中心网络
│   │   ├── config.json
│   │   └── train.py                该算法自己的训练入口
│   ├── ray_center/
│   │   ├── __init__.py
│   │   ├── features.py             射线特征图、候选中心、方向目标
│   │   ├── model.py                射线中心网络
│   │   ├── loss.py                 训练损失
│   │   ├── config.json
│   │   └── train.py                该算法自己的训练入口
│   ├── region.py                   Region 数据类（唯一几何输出类型）
│   ├── predictor.py                统一预测器与 load_predictor
│   ├── accelerate.py               批量加速与轨迹入口的实现
│   └── cli.py                      命令行入口
├── models/
│   ├── free_center.pth
│   └── ray_center.pth
├── tools/                          数据工具（不进库）
│   ├── build_dataset.py            从 MovingAI 地图生成标签数据集
│   ├── build_ray_features.py       生成 sdf 与 rays 侧车特征
│   └── visualize_dataset.py
├── docs/
│   ├── library.md                  库说明（结构、算法选择、加速模式）
│   ├── ray_experiment_report.md    射线算法的实验报告（保留）
├── data/                           数据集与侧车特征（保留现状）
└── tests/
    ├── test_common.py
    ├── test_free_center.py
    ├── test_ray_center.py
    └── test_predictor.py
```

`examples/` 已于收尾时整目录删除（闭环 MPC 示例随旧 `src/planner` 移除后已无可用代码）。
当时的车辆参数取自 `third_party/Neural-IRIS/config/config.json`，这份配置随那棵树在 2026-12 一并
删除。目录本身的 `Neural-IRIS` 现已改名为 `iris_region`，本节的名称与签名不受影响。

## 3 命名规则

- 不用缩写除外的生造词：几何量一律写全，例如 `semi_axis_major`、`semi_axis_minor`、`angle_rad`、`center_cells`。
- 单位写进名字：`_cells` 表示栅格单位，`_metres` 表示米，`_ratio` 表示比例，无后缀表示无量纲。
- 算法名固定两个字符串：`"free_center"` 与 `"ray_center"`。不接受别名。
- 异常类型统一 `iris_region.RegionError`。

## 4 公开 API

```python
from iris_region import load_predictor, Region, RegionError

predictor = load_predictor(algorithm="ray_center", checkpoint=None, device="cpu")

# 批量：一次多个 patch，内部按 batch 分块
regions = predictor.predict_regions(patches, batch_size=64)
# patches: (N, 128, 128) uint8，1 表示障碍
# 返回 list[Region]，长度 N

# 轨迹：给整张地图与 N 个位置，内部切 patch、批量推理、组装约束
regions = predictor.predict_trajectory(
    occupancy, positions_metres, resolution_metres_per_cell=0.25, crop_metres=2.0, batch_size=80)
```

`Region` 字段（米制与栅格两套并存，避免调用方自己换算）：

| 字段 | 含义 |
| --- | --- |
| `algorithm` | `"free_center"` 或 `"ray_center"` |
| `center_metres` | 椭圆中心，世界坐标米 |
| `semi_axis_major_metres`, `semi_axis_minor_metres` | 半长轴、半短轴（按长度排序，调用方不必关心标签里谁大谁小） |
| `angle_rad` | 半长轴方向角 |
| `halfspaces` | `(A (m,2), bias (m,))，单位米，A @ x <= bias` |
| `vertices_metres` | 凸多边形顶点 `(k,2)`，可能为 None |
| `station_inside` | 输入位置是否落在区域内（bool） |
| `area_square_metres` | 多边形面积 |

## 5 加速模式

复刻主项目现状：主项目 `src/safety_diffusion/data/gauge_dataset.py` 一次传入 80 个 station 的 128×128 patch 与 80 个位置，一次调用拿到 80 组椭圆与半空间（`batch_size=stations`）。融合库把这件事内置：

- `predict_regions` 按 `batch_size` 分块，块内一次前向；射线投射按块多线程（`ThreadPoolExecutor`，默认 `min(8, os.cpu_count())`）。
- `predict_trajectory` 负责切 patch（按 `crop_metres` 与 `resolution_metres_per_cell` 双线性/最近邻取样）、调用 `predict_regions`、把结果换算到米制。
- 三个可调开关写进配置的 `accelerate` 段：`batch_size`、`ray_workers`、`half_precision`。GPU 上默认 `half_precision=true`（`torch.autocast`）。
- 必须给出速度证据：80 个 station 一次调用，单线程逐条 vs 批量加速，报告 stations/s 与加速比；并在 CPU 与 GPU（若可用）各报一次。

## 6 配置

每个算法一个配置文件，互不共享键：

- `free_center/config.json`：`patch_size`、`checkpoint`、`accelerate`
- `ray_center/config.json`：`patch_size`、`num_rays`、`origin`、`ray_margin_cells`、`decode`（`argmax` 或 `safety_filter`）、`checkpoint`、`accelerate`

训练超参各自带 `train` 段；不要把这些混进同一个文件。

## 7 命令行

```bash
python -m iris_region predict  --algorithm ray_center --dataset data/iris-dataset/splits/test_iris.npz --limit 8
python -m iris_region train    --algorithm ray_center --config iris_region/ray_center/config.json
python -m iris_region evaluate --algorithm free_center --split test
python -m iris_region benchmark --algorithm ray_center --stations 80
```

`train` 与 `evaluate` 是薄封装，内部转调各算法自己的 `train.py` 与共享的度量实现。

## 8 保留与删除

保留：`models/neural_iris_net_best.pth`（改名为 `free_center.pth`）、`models/ray_ellipse_net_safe.pth`（改名为 `ray_center.pth`）、`data/iris-dataset`、`data/ray-cache`、两份文档、6 张报告用图。

删除：`ray_ellipse_net_30ep.pth`、`ray_ellipse_net_best.pth`、`ray_ellipse_net_last.pth`、`ray_ellipse_net_safe_last.pth`；`scripts/check_rays.py`、`scripts/check_ray_loss.py`、`scripts/analysis/rerank_sweep.py`、`scripts/analysis/decode_interior_sweep.py`；`logs/` 下所有一次性评估目录；`src/dataset/filter_dataset.py`、`split_dataset.py`（数据集已固定）；旧的 `src/`、`config/`、`scripts/` 目录在迁移完成后整体移除。

## 9 验收门

1. 两套算法在同 200 个 test patch 上与迁移前的实现数值一致（中心、半轴、朝向、半空间最大差 < 1e-5）。`free_center` 对 `NeuralIRISNet`，`ray_center` 对 `ray_runtime`。
2. `predict_regions` 分块结果与逐条结果一致。判据用 `precision="float64"` 跑（同一批 200 个 patch，batch_size=1 与 64 对比，差 < 1e-6）；float32 下另报一份差，只作记录不设阈——实测 float32 的差异来自 oneDNN 按 batch 形状换卷积算法，半长轴约 63 cell 的 1 ulp 就是 3.8e-6，绝对阈值 1e-6 在 float32 下对任何实现都不可达。
3. `predict_trajectory` 在 80 个 station 上返回 80 个 Region，全部正面积，`station_inside` 全为 True。
4. 加速证据：80 station 的 stations/s，单线程 vs 批量，CPU 与 GPU 各一份；并给出 `half_precision` 开关的影响。
5. `third_party/iris_region`（wheel 解出的部署副本）作为默认后端可用，且同一批 station 上的输出与直接运行 `iris_region/iris_region` 一致；主项目原先并排的 `third_party/ray_iris` 与 `third_party/Neural-IRIS` 两棵参照树已删除，删除前最后一次对照是 80 个真实 station 上 A、bias、中心逐位相同。
6. `pytest iris_region/tests -q` 全绿。