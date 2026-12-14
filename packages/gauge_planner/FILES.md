# gauge-planner 文件说明

包分五块：规划（顶层模块）、跟踪与闭环（`control/`）、控制器（`mpcc/`）、浏览器面板（`panel/`）、以及随包发布的依赖副本（`_vendor/`）。下面按目录逐个文件说明职责，最后列出打包与测试文件。

```
packages/gauge_planner/
├─ pyproject.toml           包元数据、依赖、可选 extras、package-data
├─ MANIFEST.in              sdist 追加的静态资源与文档
├─ build_dist.py            沙箱可用的手工打包脚本（wheel + sdist）
├─ README.md                安装、权重、命令行、Python 用法
├─ FILES.md                 本文件
├─ tests/                   包内测试，不需要权重
└─ gauge_planner/
   ├─ __init__.py           公开 API 汇总，面板按需导入
   ├─ __main__.py           `python -m gauge_planner` 入口
   ├─ cli.py                plan / track / sim / panel / doctor
   ├─ planner.py            扩散规划主链
   ├─ corridor.py           走廊数据结构与单位盒形式
   ├─ mapio.py              占据地图读取与坐标换算
   ├─ paths.py              权重与 vendor 路径解析
   ├─ viz.py                预览图绘制
   ├─ closed_loop.py        用本包规划器驱动的闭环会话
   ├─ control/              跟踪、重放、实时会话
   ├─ mpcc/                 MPCC 控制器（发布副本）
   ├─ panel/                浏览器面板后端与静态资源
   └─ _vendor/              安全区域采样、DiPPeR、iris_region、field-guided search
```

## 顶层模块

| 文件 | 做什么 |
|---|---|
| `gauge_planner/__init__.py` | 汇总公开 API：`GaugePlanner`、`PlanResult`、`Corridor`、`load_occupancy`、`load_plan`、`replay_plan`、`GaugeRealtimeSession`、`run_closed_loop` 与 `__version__`。面板类通过模块级 `__getattr__` 延迟导入，所以 `import gauge_planner` 不加载 torch 之外的面板依赖。 |
| `gauge_planner/__main__.py` | 三行入口，转调 `cli.main()`，支持 `python -m gauge_planner`。 |
| `gauge_planner/cli.py` | 五个子命令。`plan` 规划一次并写产物；`track` 把已存计划按 10 Hz 回放给 MPCC；`sim` 起闭环实时会话；`panel` 转调面板 `serve`；`doctor` 打印四个权重的解析结果。 |
| `gauge_planner/planner.py` | 规划主链：`GaugePlanner.plan` 依次跑站点选择、Neural-IRIS 区域、引导场搜索、Gauge 约束扩散，返回 `PlanResult`；`PlanResult.save` 写 `trajectory.npy/csv`、`waypoints.csv`、`corridor.json/geojson`、`plan.json`、`preview.png`；`_validate` 检查压墙、出界与地图尺寸。 |
| `gauge_planner/corridor.py` | `Corridor` 与 `CorridorRegion`：半空间、顶点、面积质心、`.polygons()`，以及训练与控制器共用的单位盒映射。 |
| `gauge_planner/mapio.py` | `load_occupancy`、`OccupancyMap`、`BLOCKED_COST`：读取 100×100 的 0/100 地图，兼容 0/255 的 ROS 图，把像素换算到 `[-5, 5]` 米制世界坐标。 |
| `gauge_planner/paths.py` | 权重查找顺序（显式参数、环境变量、`GAUGE_PLANNER_WEIGHTS`、包内 `weights/`、仓库 `third_party` 与 `outputs` 目录、`~/.cache/gauge_planner`），`resolve_checkpoint`、`resolve_iris_checkpoint`、`doctor`，以及把 vendor 目录插入 `sys.path` 的 `ensure_vendored_paths`。数据集用 `resolve_data_dir`（`GAUGE_PLANNER_DATA`、工作目录与包上层的 `data/`、`~/.cache`），`pairing_csv_for` 找配对表，`ensure_iris_assets` 在 wheel 不带权重时把 `IRIS_REGION_RAY_CENTER_CHECKPOINT` 指向仓库里的 `ray_center.pth`；`doctor` 一并报告数据集。 |
| `gauge_planner/viz.py` | 画 `preview.png`：地图底色、走廊多边形、轨迹、起终点。 |
| `gauge_planner/closed_loop.py` | `GaugeRealtimeSession`（把 `GaugePlanner.plan` 接成 `RealtimeSession.plan`）、`candidate_from_result`（把 `PlanResult` 折成可采纳/可拒绝的候选）、`run_closed_loop`（无 GUI 驱动会话并返回一次记录，含轨迹、状态、重规划次数与指标）。 |

## control/ — 跟踪与闭环

| 文件 | 做什么 |
|---|---|
| `control/__init__.py` | 导出 bridge 的常量与函数、`ReplayResult`、`replay_plan`、`RealtimeSession`。 |
| `control/bridge.py` | 计划与控制器之间的唯一接缝：`controller_config` 用巡航速度、时域、加速度上限造 `ControllerConfig`；`corridor_from_plan`、`update_request` 把计划折成 `ControlRequest`；`step` 调 `MPCCController` 并在无有效指令时抛 `ControlFault`；`advance` 做一阶速度滞后积分；`contour_error`、`arc_length_of`、`switch_overlay`、`jsonable` 是面板与回放共用的辅助函数；`load_plan`、`plan_from_result` 在「磁盘计划 / `PlanResult`」与「控制器输入」之间转换；`PlanCandidate` 记录一次候选路径的压墙数、区内比例、终点距离与告警。 |
| `control/replay.py` | `replay_plan` 把一条计划逐拍喂给控制器，10 Hz 推进，可选按 `replan_every` 调外部重规划器，处理换路制动、待接入路径重试与重规划请求；返回 `ReplayResult`（轨迹、换路、每拍步骤、汇总指标），`to_dict()` 供 JSON 输出，`save()` 写 `trail.csv`、`steps.csv`、`track.json`。 |
| `control/session.py` | `RealtimeSession`：10 Hz 后台控制线程 + 独立规划线程。控制器只在该线程推进；规划结果要过压墙点数、区内比例、终点距离三道校验才采纳；制动到停稳后重试一次，仍失败则请求重规划；`snapshot()` 给出面板与 `sim` 共用的状态字典。子类只需实现 `plan(start_m, goal_m)`。 |

## mpcc/ — 控制器

`mpcc/` 是仓库 `src/mpcc/` 的发布副本，内容逐字节一致。改控制器要改 `src/mpcc/`，再复制进来。

| 文件 | 做什么 |
|---|---|
| `mpcc/__init__.py` | 公开 `MPCCController`、`ControllerConfig`、`ControlRequest`、`Command`、`VehicleState`、`Corridor`、`Region`、`MPCCRequest`、`Reason`、`StepDebug`、`ControlResult`、`ControllerState`、`Polyline`、`RegionPlan`，以及路径侧的 `normalise_corridor`、`plan_regions`、`speed_profile`、`interval_violation` 与求解器侧的 `SolveOutcome`、`solve_hold`、`solve_tracking`、`InvalidPlan`。 |
| `mpcc/types.py` | 纯数据类型：`ControllerConfig`（`dt=0.1`、`horizon=30`、`tau=0.15`、速度与加速度上限、制动参数、`residual_tol=1e-5`、`budget_ms=90`）、`VehicleState`、`ControlRequest`/`Command`、`Corridor`/`Region`、`Reason`、`StepDebug`、`ControlResult`。 |
| `mpcc/path.py` | 折线几何与弧长参数化、走廊归一化、区域分配、速度剖面、连续时间区间违规检查。 |
| `mpcc/solver.py` | 用 HPIPM 组装跟踪与保持两类 QP；`hpipm_python` 在函数内延迟导入，缺失时抛 `SolverUnavailable`；每次求解后独立校验动力学残差、输入限幅与走廊面。 |
| `mpcc/controller.py` | 一个同步控制周期：接收路径更新、检查换路可行性、必要时制动、调求解器、事务式地采纳或拒绝新路径，产出 `ControlResult` 与 `StepDebug`。 |

## panel/ — 浏览器面板

| 文件 | 做什么 |
|---|---|
| `panel/__init__.py` | 导出 `PanelCore`、`LiveSession`、`PanelHandler`、`PanelServer`、`serve`、`serve_main`、`dump`、`model_config` 与面板常量。 |
| `panel/core.py` | 采样核心：加载 MazeDataset、Neural-IRIS 适配器与两个采样器（`centroid_ddpm` 20+80、`centroid_distilled` 2+8），`sample()` 跑完整规划链并给出 100 帧回放数据，`track()` 调 `replay_plan` 做离线跟踪；`LiveSession` 继承 `RealtimeSession` 并把 `sample()` 接成重规划入口。权重经 `paths.resolve_checkpoint` 解析，找不到时给出明确报错。数据集缺失时不阻断启动：`_open_dataset` 返回 None，面板只提供随机地图，取数据集地图的三个入口抛「地图数据集不可用」。 |
| `panel/maps.py` | 随机地图生成：`random_obstacle_map` 与 `obstacle_count`，做出带粘连与重叠形状的 10 m 地图，供面板"随机地图"按钮使用。 |
| `panel/server.py` | HTTP 层：`PanelServer` 与 `PanelHandler` 实现 `/api/health`、`/api/map`、`/api/random-map`、`/api/traj`、`/api/live`、`/api/track` 六个 GET 与 `/api/sample`、`/api/live/start`、`/api/live/stop`、`/api/live/speed`、`/api/live/goal` 五个 POST；`serve` 装参数并起服务，`dump` 无浏览器地跑一次采样，`main` 是 argparse 入口。每个端点的 JSON 契约写在模块 docstring 里。 |
| `panel/static/index.html` | 页面骨架：左侧地图与轨迹画布、右侧控制面板（模型、种子、速度、净空裕度、随机地图、闭环开关）与状态区。 |
| `panel/static/panel.css` | 页面样式：深色主题、画布布局、状态色与日志表。 |
| `panel/static/panel.js` | 前端全部逻辑：轮询 `/api/live` 画实时状态、发 `/api/sample` 触发规划、处理速度与目标点、绘制走廊与预测轨迹、渲染日志与指标。 |

仓库里的 `scripts/panel_server.py` 只剩一层薄壳：把 `packages/gauge_planner` 加进 `sys.path` 后转调 `gauge_planner.panel.serve_main`，方便不装包也能从仓库启动面板。

## _vendor/ — 随包发布的依赖副本

`_vendor/safety_diffusion/` 是仓库 `src/safety_diffusion/` 的副本，`_vendor/third_party/` 是三份第三方库的副本。它们不依赖仓库其余部分，由 `paths.ensure_vendored_paths()` 把 `dipper/src`、`iris_region`、`field-guided-search/src` 插入 `sys.path`。

| 文件 | 做什么 |
|---|---|
| `_vendor/__init__.py` | 使 `_vendor` 成为包，并说明为什么随包发布代码副本。 |
| `_vendor/safety_diffusion/__init__.py` | 安全区域采样与 Gauge 扩散规划的命名空间。 |
| `_vendor/safety_diffusion/data/gauge_dataset.py` | 构造一条训练/推理样本：地图、160 点连续轨迹窗口、160 个区域。 |
| `_vendor/safety_diffusion/data/maze_dataset.py` | `MazeDataset` 与 `DEFAULT_DATA_DIR`，按仓库根解析 maze_10k 数据集。 |
| `_vendor/safety_diffusion/data/traj_map.py` | 判定每条轨迹文件实际规划在哪张占据图上，修正文件名与配对的错位。 |
| `_vendor/safety_diffusion/data/sample_cache.py` | 样本的磁盘缓存。 |
| `_vendor/safety_diffusion/gauge/mapping.py` | 逐区域的 Gauge 函数，以及建立在它上面的前向与逆向映射。 |
| `_vendor/safety_diffusion/gauge/schedule.py` | 两阶段 Gauge 时间表：先是无约束引导，后是固定约束。 |
| `_vendor/safety_diffusion/geometry/halfspaces.py` | 半空间与多边形的基础运算。 |
| `_vendor/safety_diffusion/geometry/regions.py` | 由一条轨迹组装 160 个逐点凸区域。 |
| `_vendor/safety_diffusion/geometry/batch.py` | 上述几何辅助函数的批处理版本。 |
| `_vendor/safety_diffusion/models/gauge_policy.py` | `GaugeDiPPERPolicy`：冻结的基础 U-Net 加 Polygon-FiLM 侧支，含 `from_checkpoint`、`load_state_dict`、`load_side_branch`。 |
| `_vendor/safety_diffusion/models/polygon_encoder.py` | Polygon Encoder：把每个区域的边特征压成一个 128 维 token。 |
| `_vendor/safety_diffusion/models/film.py` | 多尺度 Polygon-FiLM 调制头。 |
| `_vendor/safety_diffusion/sampling/stations.py` | 沿轨迹按弧长选站点。 |
| `_vendor/safety_diffusion/sampling/neural_iris_adapter.py` | `NeuralIRISAdapter`：裁 2×2 m 片区、重采样 128×128、调 iris_region 的 free-center 算法，把像素半空间换算到米制。 |
| `_vendor/safety_diffusion/sampling/ray_iris_adapter.py` | 同一接口的 ray-center 版本，面板不使用。 |
| `_vendor/safety_diffusion/sampling/regions.py` | 由引导轨迹构造 160 个区域的序列。 |
| `_vendor/safety_diffusion/sampling/safe_guide.py` | 把可能撞墙的引导轨迹修成无碰撞路径。 |
| `_vendor/safety_diffusion/training/inference.py` | `GaugeSampler`：两阶段 Gauge 采样，含引导步数、约束步数与失败标记回调。 |
| `_vendor/safety_diffusion/training/noise_step.py` | 固定约束 Gauge 潜扩散目标的一次训练步。 |
| `_vendor/safety_diffusion/training/train.py` | 最小训练入口，含 `train_scope` 与注入参数。 |
| `_vendor/third_party/dipper/src/dipper/nets.py` | DiPPeR 的网络定义。 |
| `_vendor/third_party/dipper/src/dipper/schedule.py` | DiPPeR 的 DDPM 时间表：`squaredcos_cap_v2`、epsilon 预测、裁剪后的 $x_0$。 |
| `_vendor/third_party/dipper/src/dipper/checkpoint.py` | 以可读的失败信息加载官方权重。 |
| `_vendor/third_party/dipper/src/dipper/preprocess.py` | 占据图解码、坐标系与论文的归一化。 |
| `_vendor/third_party/iris_region/iris_region/predictor.py` | 统一预测入口，两种算法的唯一界面。 |
| `_vendor/third_party/iris_region/iris_region/region.py` | 库的唯一几何输出类型。 |
| `_vendor/third_party/iris_region/iris_region/accelerate.py` | 批量加速与轨迹片区抽取。 |
| `_vendor/third_party/iris_region/iris_region/assets.py` | 冻结权重的位置解析。 |
| `_vendor/third_party/iris_region/iris_region/common/{ellipse,halfspaces,metrics,raster,rays}.py` | 两种算法共享的椭圆、半空间、指标、栅格与射线工具。 |
| `_vendor/third_party/iris_region/iris_region/free_center/*` | free-center 算法：网络、训练入口与 `config.json`。 |
| `_vendor/third_party/iris_region/iris_region/ray_center/*` | ray-center 算法：特征、损失、网络、训练入口与 `config.json`。 |
| `_vendor/third_party/field-guided-search/src/field_guided_search/api.py` | 公开 API：地图加引导路径 → 引导场 → 引导搜索。 |
| `_vendor/third_party/field-guided-search/src/field_guided_search/search.py` | 普通 A\* 与 field-guided 最佳优先搜索族。 |
| `_vendor/third_party/field-guided-search/src/field_guided_search/field.py` | 引导场的构造。 |
| `_vendor/third_party/field-guided-search/src/field_guided_search/clearance.py` | 净空风险图：障碍距离变换与加到代价上的风险函数。 |
| `_vendor/third_party/field-guided-search/src/field_guided_search/grid.py` | 只带必要原语占据栅格。 |
| `_vendor/third_party/field-guided-search/src/field_guided_search/sources.py` | 由轨迹给出合法源点集。 |

## 打包与测试

| 文件 | 做什么 |
|---|---|
| `pyproject.toml` | 包名 `gauge-planner`、版本、依赖、四个 extras（`opencv`、`control`、`panel`、`all`）、console script、`package-data`（vendor 的 `.py` 与 `.json`、面板静态资源）。 |
| `MANIFEST.in` | sdist 追加 `_vendor/third_party` 的 `.py`、`panel/static` 的静态资源、`README.md` 与 `FILES.md`。 |
| `build_dist.py` | 不用 `pip wheel`：沙箱拒写 setuptools 的 0700 临时目录，所以直接写 wheel 的 `METADATA`、`WHEEL`、`entry_points.txt`、`top_level.txt`、`RECORD` 与 sdist 的 `PKG-INFO`。`--out` 指定输出目录。 |
| `sync_vendor.py` | 对比 `src/safety_diffusion`、`src/mpcc` 与三份第三方库和包内副本的哈希，报告落后、缺失与多余的条目；带 `--write` 时把源码复制进包。发布前跑一次，避免包里的副本落后于仓库（曾因此让安装后的 `plan` 报 `GuidanceField.search() got an unexpected keyword argument`）。 |
| `tests/test_package.py` | 规划包的单元测试：地图读取、走廊几何、CLI 冒烟，不需要权重。 |
| `tests/test_paths.py` | 数据集查找的测试：`GAUGE_PLANNER_DATA` 排在首位、既接受目录也接受数据集本身、显式路径缺失时报 `DataNotFound`、配对表优先取同级的 `traj_map_pairing.csv`。 |
| `tests/test_closed_loop.py` | 闭环与回放的测试：假规划器驱动 `GaugeRealtimeSession` 到终点、计划存盘再 `load_plan` 往返、走廊与点数不匹配时报 `ValueError`。用包内 `.pytest-scratch/` 当临时目录，因为沙箱拒写系统临时目录。 |

## 相关文档

- 仓库根 `README.md`：整个项目、数据、复现结果。
- `docs/` 下的主方案文档：规划链与 Gauge 调度的推导。
- `docs/mpcc_offline_validation.md` 与 `docs/mpcc_trajectory_switching.md`：控制器的离线验证与换路制动口径。