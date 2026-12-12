# gauge-planner

2D 占据地图 + 起点 + 终点 → 轨迹 + 凸多边形走廊。

规划链由三部分组成，全部随包发布：DiPPeR 基础网络做前 20 步粗引导，field-guided search 把引导修成 0.3 m 净空的安全路径，Neural-IRIS 沿路径给出 80 个凸区域，Gauge 约束扩散在区域序列内完成剩余 80 步去噪。Gauge 参考中心默认为多边形面积质心（`centre_rule="centroid"`），两阶段 Chebyshev 仍可选。

## 安装

```powershell
pip install gauge_planner-0.1.0-py3-none-any.whl
```

## 权重

包只带代码不带权重，四个检查点按以下顺序查找：

1. 构造参数显式传入（`base_checkpoint=`、`side_checkpoint=` 等）；
2. 环境变量 `GAUGE_PLANNER_BASE_CHECKPOINT` / `GAUGE_PLANNER_NEURAL_IRIS_CHECKPOINT` / `GAUGE_PLANNER_SIDE_CHECKPOINT` / `GAUGE_PLANNER_FULL_STATE`；
3. 目录 `GAUGE_PLANNER_WEIGHTS` 与 `GAUGE_PLANNER_HOME`；
4. 包内 `gauge_planner/weights/`；
5. 从包目录向上找到仓库里的 `third_party/dipper/models`、`third_party/iris_region/iris_region/assets/models`、`outputs/gauge_train_160c_centroid_s0p1`、`outputs/gauge_train_160c_s0p1`、`outputs/constrained_low_noise_schedule_expanded`；
6. `~/.cache/gauge_planner`。

`gauge-planner doctor` 会打印每个检查点找到与否。

## 命令行

```powershell
gauge-planner doctor

gauge-planner plan `
  --map data/data_20230908-113959_10k_maps_100_traj/maze_occu_200.png `
  --start -2.45 1.05 --goal 2.90 -2.30 `
  --out outputs/plan_maze200 --device cuda
```

输出目录内容：

| 文件 | 内容 |
|---|---|
| `trajectory.npy` | (160, 2) 米制轨迹，世界坐标 |
| `trajectory.csv` | 同上，带序号 |
| `waypoints.csv` | 按 0.2 m 弧长降采样的航点，给飞控用 |
| `corridor.json` | 160 个凸区域：顶点、半空间、中心、面积、类型 |
| `corridor.geojson` | 同一批多边形，GeoJSON Polygon |
| `plan.json` | 配置、耗时、inside 比例、撞墙数、路径长度 |
| `preview.png` | 地图 + 走廊 + 轨迹预览 |

## Python

```python
from gauge_planner import GaugePlanner, load_occupancy

planner = GaugePlanner(device="cuda")          # 第一次 plan 时才加载权重
result = planner.plan_file("maze_occu_200.png", start=(-2.45, 1.05), goal=(2.90, -2.30))

result.trajectory_m            # (160, 2) 米
result.corridor.polygons()     # 160 个 (k, 2) 顶点数组，米
result.metrics                 # inside_fraction / wall_hits / length_m / seconds
result.save("outputs/plan_maze200")
```

## 地图约定

- 正方形占据地图，10 m × 10 m，0.1 m/像素，行索引随 y 增加，世界原点在地图左下角 `(-5, -5)`。
- 像素值 0 为自由、100 为占据；0/255 的 ROS 地图图像会被自动识别并换算。
- 起点与终点用世界坐标米制，必须落在自由格上，否则报错并指出最近的可自由格。
- 地图尺寸不是 10 m 时会直接报错，不做隐式缩放：先把它重采样到 100×100 再传。

## 引导搜索的权重

搜索优先级是 $J(n)=\alpha\hat d_G(n)-(1-\alpha)\hat F(n)+\beta R(n)$：$\hat d_G$ 到目标的距离、$\hat F$ 引导场、$R$ 净空风险。默认 `alpha=0`、`clearance_beta=0`，即只跟引导场，可行性由 0.3 m 膨胀栅格保证。要额外离墙远一点传 `--clearance-beta 0.10`，要让搜索更快收敛传 `--alpha 0.15`（实测路径基本不变，扩展节点少约一半）。

## 已知限制

- 起点或终点贴着墙（自由格但紧邻障碍）时，Neural-IRIS 在那一站给不出包含站点的凸区域，规划会以 `PlanError` 失败，报出是哪一站、以及建议；训练集里同类拒绝是 200/20000。把端点往空地挪 0.2 到 0.4 m 基本都能过。
- 地图尺寸固定 10 m × 10 m。其它尺寸直接报错，不做隐式缩放。
- 走廊多边形直接来自 Neural-IRIS 半空间与相邻交集，与墙有亚格级重叠，这是训练与评测口径本身的已知问题（见主方案文档第 6 节）。

## 模型选择

| 模型 | 调用数 | 检查点 | 状态 |
|---|---|---|---|
| `standard`（默认） | 20 + 80 | `gauge_side_branch.pt` | 与训练口径一致，配合面积质心重训过全量 13063 条 |
| `accelerated` | 2 + 8 | `full_state.pt` | 两步引导加八步约束蒸馏，仍在旧 Chebyshev 区域口径下蒸馏 |

`accelerated` 用手上现有权重能跑，但它的学生权重是在 Chebyshev 区域口径下蒸馏的；要在面积质心口径下用它，需要用 `scripts/distill_constrained_consistency.py` 再蒸馏一次。
