# gauge-planner

占据地图 + 起点 + 终点 → 轨迹 + 凸多边形走廊；再往下有两层执行：用 MPCC 跟踪走廊，以及带重规划线程的闭环实时会话。三层都在同一个包里，各自能单独用。

| 层 | 入口 | 依赖 |
|---|---|---|
| 规划 | `GaugePlanner`、`gauge-planner plan` | numpy、scipy、torch、matplotlib、shapely、pillow |
| 跟踪 | `replay_plan`、`gauge-planner track` | 上面这些 + `hpipm-python` |
| 闭环实时 | `GaugeRealtimeSession`、`run_closed_loop`、`gauge-planner sim` | 与跟踪相同 |
| 浏览器面板 | `gauge_planner.panel.serve`、`gauge-planner panel` | 与跟踪相同，另加 opencv（交互搜索用） |

规划链由三部分组成，全部随包发布：DiPPeR 基础网络做前 20 步粗引导，field-guided search 把引导修成 0.3 m 净空的安全路径，Neural-IRIS 沿路径给出 80 个凸区域，Gauge 约束扩散在区域序列内完成剩余 80 步去噪。Gauge 参考中心取每个区域多边形的面积质心。

## 安装

```powershell
pip install gauge_planner-0.2.0-py3-none-any.whl

# 需要 MPCC 跟踪、闭环实时或面板时
pip install "gauge-planner[control] @ file:///<repo>/gauge_planner-0.2.0-py3-none-any.whl"
```

可选依赖：`control` 装 `hpipm-python`，`panel` 再装 `opencv-python-headless`，`all` 等于 `panel`。`hpipm-python` 在 PyPI 上的分发名是 `hpipm-python`（0.2），import 名是 `hpipm_python`；它没有 Windows 轮子时只能从源码编译，缺它时规划和 `plan` 子命令照常可用，只有跟踪与实时接口会以 `SolverUnavailable` 报错。

## 权重

包只带代码不带权重，四个检查点按以下顺序查找：

1. 构造参数显式传入（`base_checkpoint=`、`side_checkpoint=` 等）；
2. 环境变量 `GAUGE_PLANNER_BASE_CHECKPOINT` / `GAUGE_PLANNER_NEURAL_IRIS_CHECKPOINT` / `GAUGE_PLANNER_SIDE_CHECKPOINT` / `GAUGE_PLANNER_FULL_STATE`；
3. 目录 `GAUGE_PLANNER_WEIGHTS` 与 `GAUGE_PLANNER_HOME`；
4. 包内 `gauge_planner/weights/`；
5. 从包目录向上找到仓库里的 `third_party/dipper/models`、`third_party/iris_region/iris_region/assets/models`、`outputs/gauge_train_160c_centroid_s0p1`、`outputs/gauge_train_160c_s0p1`、`outputs/constrained_low_noise_schedule_expanded`、`outputs/distill_centroid_guide2_constraint8/constrained`；
6. `~/.cache/gauge_planner`。

`gauge-planner doctor` 会打印每个检查点找到与否。

## 命令行

```powershell
gauge-planner doctor

gauge-planner plan `
  --map data/data_20230908-113959_10k_maps_100_traj/maze_occu_200.png `
  --start -2.45 1.05 --goal 2.90 -2.30 `
  --out outputs/plan_maze200 --device cuda

gauge-planner track --plan outputs/plan_maze200 --out outputs/track_maze200 --speed 0.4

gauge-planner sim --map data/data_20230908-113959_10k_maps_100_traj/maze_occu_200.png `
  --start -2.45 1.05 --goal 2.90 -2.30 --seconds 60 --speed 0.4 --out outputs/sim_maze200

gauge-planner panel --device cuda
```

| 子命令 | 做什么 | 产物 |
|---|---|---|
| `plan` | 扩散规划一次，写出轨迹与走廊 | `trajectory.npy/csv`、`waypoints.csv`、`corridor.json/geojson`、`plan.json`、`preview.png` |
| `track` | 把已有计划按 10 Hz 回放给 MPCC 跟踪，不重规划 | `trail.csv`、`steps.csv`、`track.json` |
| `sim` | 闭环实时：控制器在跑，规划器按需重规划 | `simulation.json`、`trail.csv` |
| `panel` | 起浏览器面板（`http://127.0.0.1:8765`） | 交互界面与 `/api/*` JSON |
| `doctor` | 报告四个权重的解析结果 | 终端输出或 `--json` |

`track` 与 `sim` 都会打印 `finished`、`reason`、飞行时间、轮廓误差与走廊违规步数；退出码 0 表示到达终点，1 表示没到。

## Python

```python
from gauge_planner import GaugePlanner, load_plan, load_occupancy, replay_plan

planner = GaugePlanner(device="cuda")          # 第一次 plan 时才加载权重
result = planner.plan_file("maze_occu_200.png", start=(-2.45, 1.05), goal=(2.90, -2.30))

result.trajectory_m            # (160, 2) 米
result.corridor.polygons()     # 160 个 (k, 2) 顶点数组，米
result.metrics                 # inside_fraction / wall_hits / length_m / seconds
result.save("outputs/plan_maze200")

replay = replay_plan(load_plan("outputs/plan_maze200"), speed=0.4)
replay.summary["finished"]     # 给同一份计划重放一遍，返回是否停稳在终点
replay.save("outputs/track_maze200")
```

闭环实时把重规划也接上：会话内部跑 10 Hz 控制线程，规划在工作线程里做，返回时校验压墙点数、区内比例与终点误差，不合格不采纳。

```python
from gauge_planner import GaugePlanner, GaugeRealtimeSession, load_occupancy, run_closed_loop

planner = GaugePlanner(device="cuda")
occupancy = load_occupancy("maze_occu_200.png")
session = GaugeRealtimeSession(planner, occupancy, speed=0.4, margin=0.10)
session.start((-2.45, 1.05), (2.90, -2.30))
run = run_closed_loop(session, max_seconds=60.0)
run["arrived"], run["goal_distance_m"], run["replans"]
```

`RealtimeSession` 本身不含规划器，把 `plan(start_m, goal_m)` 留给子类实现；面板用的 `gauge_planner.panel.LiveSession` 与这里的 `GaugeRealtimeSession` 都是它的子类，区别只在「谁产生候选路径」。

## 地图约定

- 正方形占据地图，10 m × 10 m，0.1 m/像素，行索引随 y 增加，世界原点在地图左下角 `(-5, -5)`。
- 像素值 0 为自由、100 为占据；0/255 的 ROS 地图图像会被自动识别并换算。
- 起点与终点用世界坐标米制，必须落在自由格上，否则报错并指出最近的可自由格。
- 地图尺寸不是 10 m 时会直接报错，不做隐式缩放：先把它重采样到 100×100 再传。

面板另外需要一个迷宫数据集 `data_20230908-113959_10k_maps_100_traj/`（每张图对应 `maze_occu_<mid>.png`，每条轨迹对应 `maze_<mid>_traj_<k>.npy`）。查找顺序是环境变量 `GAUGE_PLANNER_DATA`、当前工作目录与包上层的 `data/`、`~/.cache/gauge_planner/data/`；`doctor` 会报出实际找到的目录。找不到时面板照样启动，只提供随机地图，`/api/map` 与 `/api/traj` 返回「地图数据集不可用」。

面板用的 Neural-IRIS 是 ray-centre 算法，需要 `ray_center.pth`。它不在 wheel 里，运行时按 iris_region 自己的顺序查找：`IRIS_REGION_RAY_CENTER_CHECKPOINT`、包内 `iris_region/assets/models/`、仓库 `third_party/iris_region/iris_region/assets/models/`；`gauge_planner` 发现最后一处存在时会替你设好这个环境变量。

## 引导搜索的权重

搜索优先级是 $J(n)=\alpha\hat d_G(n)-(1-\alpha)\hat F(n)+\beta R(n)$：$\hat d_G$ 到目标的距离、$\hat F$ 引导场、$R$ 净空风险。默认 `alpha=0`、`clearance_beta=0`，即只跟引导场，可行性由 0.3 m 膨胀栅格保证。要额外离墙远一点传 `--clearance-beta 0.10`，要让搜索更快收敛传 `--alpha 0.15`（实测路径基本不变，扩展节点少约一半）。

## 已知限制

- 起点或终点贴着墙（自由格但紧邻障碍）时，Neural-IRIS 在那一站给不出包含站点的凸区域，规划会以 `PlanError` 失败，报出是哪一站、以及建议；训练集里同类拒绝是 200/20000。把端点往空地挪 0.2 到 0.4 m 基本都能过。
- 地图尺寸固定 10 m × 10 m。其它尺寸直接报错，不做隐式缩放。
- 走廊多边形直接来自 Neural-IRIS 半空间与相邻交集，与墙有亚格级重叠，这是训练与评测口径本身的已知问题（见主方案文档第 6 节）。
- 包的 `mpcc/` 与 `_vendor/safety_diffusion/` 是发布副本；改代码要改仓库的 `src/mpcc/`、`src/safety_diffusion/`，再同步进来，否则两份实现会分叉。

## 模型选择

| 模型 | 调用数 | 检查点 | 状态 |
|---|---|---|---|
| `standard`（默认） | 20 + 80 | `gauge_side_branch.pt` | 与训练口径一致，配合面积质心重训过全量 13063 条 |
| `accelerated` | 2 + 8 | `full_state.pt` | 两步引导加八步约束蒸馏，学生权重按已移除的两阶段中心规则口径蒸馏 |

`accelerated` 用手上现有权重能跑，但它的学生权重按已移除的两阶段中心规则口径蒸馏；要在面积质心口径下用它，需要用 `scripts/distill_constrained_consistency.py` 再蒸馏一次。

## 与仓库同步

`_vendor/safety_diffusion/`、`mpcc/` 与 `_vendor/third_party/` 都是发布副本，改动要在仓库的 `src/` 与 `third_party/` 里做，再同步进来。同步检查与复制：

```powershell
python packages/gauge_planner/sync_vendor.py           # 报告落后、缺失、多余的文件
python packages/gauge_planner/sync_vendor.py --write   # 仓库 → 包
```

打包前跑一次，然后 `python packages/gauge_planner/build_dist.py --out .` 重建 wheel 与 sdist。

## 文件说明

每个模块、每个静态资源文件做什么，见 `FILES.md`。面板的 JSON 契约写在 `gauge_planner/panel/server.py` 的模块 docstring 里。
