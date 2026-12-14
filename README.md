# Safety-Constrained Diffusion Planning

本项目把「Neural-IRIS 凸区域采样 → Gauge 坐标变换 → 轨迹扩散规划」这条链路所需的代码、数据与文档集中在这里，作为一个独立工程目录。目录内只放可复用的部分；大体量资产（数据集、模型权重、第三方仓库）用路径引用，不复制进来。

## 当前主方案

主线是**安全引导的 Gauge 凸区域扩散规划**，完整推导、训练配方、实测证据与运行命令见 `docs/主方案_安全引导Gauge扩散规划.md`。四条要点：

1. 官方 DiPPeR 前 20 步去噪给出粗引导；
2. field-guided 搜索把引导修成 0.3 m 净空地图上的安全路径（`src/safety_diffusion/sampling/safe_guide.py`）；
3. 安全路径编译成 160 个凸区域的 Gauge 约束序列；
4. 训练好的 side branch 在约束内完成剩余 80 步去噪，解码点逐点落在自己的区域内。

效果：缓存 3252 对上的碰撞率从 4.49% 降到 0%；maze_150 traj_3 的折痕从 0.496 m 降到 0.043 m、ADE 0.096 m；难样本 maze_233 traj_14 的 ADE 从 2.74 m 降到 0.46 m 且零穿墙。主入口：

```powershell
$env:PYTHONPATH="src"; & "E:\CondaEnvData\envs\GGMPC\python.exe" scripts\demo_safe_guide_pipeline.py --pairs "233:14,213:58,200:3"
```

面板式交互：加载 maze 地图并选择起终点，逐帧查看两步引导、引导搜索和八步约束扩散。面板使用 400 次续训后的低噪声八步权重 `outputs/constrained_low_noise_schedule_expanded/full_state.pt`，约束时刻固定为 `79 → 55 → 32 → 16 → 8 → 4 → 2 → 0`。 权重是本地训练产物，不随代码提交，启动前需放到上述路径。

双击仓库根目录的 `run_panel.bat` 即可（会打开浏览器），或手动启动：

```powershell
$env:PYTHONPATH="src"; & "E:\CondaEnvData\envs\GGMPC\python.exe" scripts\panel_server.py --device cuda
# 浏览器打开 http://127.0.0.1:8765
```

`run_panel.bat [port] [device]` 默认 `8765 cuda`，解释器可用环境变量 `GGMPC_PYTHON` 覆盖；设 `PANEL_NO_BROWSER=1` 则不自动开浏览器。同一端口只允许一个实例，第二个会直接退出报错。

面板的「区域中心」显示训练和评测所用的面积质心参考点；中心规则的切换项已随两阶段规则一并移除。在「生成 → 模型」中可以选择加速版（2+8，默认）或标准版（20+80）。每个模型使用自己的固定时间表。勾上「显示区域中心」可以查看这些参考点。

模型菜单还提供「质心重训 · 约束不加噪」（20+80）：加载 `outputs/gauge_train_160c_centroid_s0p1/gauge_side_branch.pt`，约束阶段不逐步注入后验噪声。面板仍使用安全引导搜索构造区域，与 `eval_hard.py` 直接根据引导构造区域的评测流程不同。

「质心蒸馏加速版」（2+8）加载 `outputs/distill_centroid_guide2_constraint8/constrained/full_state.pt`（1400 步长训版），使用两步蒸馏引导和八步约束采样；学生和蒸馏教师的约束阶段均不逐步加噪。

生成后会自动播放一遍扩散过程：每帧画两个点层，实心是这一步的干净预测 $\hat{x}_0$，空心环是进入这一步的噪声样本 $x_t$。噪声样本从 $t=99$（引导阶段，纯噪声，与预测平均相差 9.9 m）一直画到 $t=0$，约束开始之前同样在画；帧信息栏给出调度噪声 $\sqrt{1-\bar\alpha_t}$ 与当前帧到最终轨迹的平均偏差。由于约束阶段在切换时就已收敛到 0.2 m 以内、之后每步只精修几毫米，「偏差放大 ×10/×50」可以把这一过程按比例拉开展示（×1 为真实位置）。

面板一次采样在 RTX 4070 上约 0.15 秒（加速版，含每步动画数据；纯规划 0.11 秒），标准版约 0.95 秒。分阶段实测见「复现结果 → 单次生成耗时」。起终点可以直接点地图，也可以按 `--map` 对应的数据集轨迹前 160 点窗口的首尾快速填入。凸区域由采样器自己的引导经 field-guided 搜索得到，与上面的主入口同一条链路；因此任意起终点都可用，不依赖带标签轨迹。后端与前端共用 `scripts/panel_server.py` 顶部 docstring 里的 JSON 契约。

本节以下的内容记录工程结构与早期实验，其中 180 点 / 90 站点 / 776,640 参数等数字属于旧口径，以主方案文档为准。

## 目录结构

```
Safety-Constrained Diffusion Planning/
├─ README.md                    本文件
├─ requirements.txt             运行环境（与 E:\CondaEnvData\envs\GGMPC 对齐）
├─ .gitignore
├─ configs/
│   └─ paths.example.yaml       数据集、模型权重、第三方仓库的路径模板
├─ docs/
│   ├─ 主方案_安全引导Gauge扩散规划.md   当前主方案：推理链、方法、训练、证据、运行
│   ├─ 潜空间噪声尺度修订_s0p1.md        尺度修订与折痕定位的过程记录
│   ├─ INTERFACES.md            采样 / 模型 / 数据三个接口的契约
│   ├─ IMPLEMENTATION_NOTES.md  Gauge 条件扩散的实现说明与实测边界（部分为旧口径）
│   ├─ HANDOVER.md              2026-12 交接记录（历史）
│   └─ DiPPeR_Gauge_完整算法设计方案_V7_Gauge条件移入网络设计.md   设计依据（180 点旧口径）
├─ src/safety_diffusion/
│   ├─ sampling/
│   │   ├─ stations.py          沿线站点选取（等弧长、固定点数、自适应）
│   │   ├─ neural_iris_adapter.py  Neural-IRIS 推理封装，输出米制凸区域
│   │   ├─ regions.py           引导轨迹 → 80 原始区域 + 79 交集 → 160 序列
│   │   └─ safe_guide.py        膨胀地图上的 field-guided 安全搜索与路径平滑
│   ├─ geometry/
│   │   ├─ halfspaces.py        半空间 ↔ 顶点、面积、质心、单位框换算
│   │   └─ regions.py           160 区域的排序、面积质心与有效性检查
│   ├─ gauge/
│   │   ├─ mapping.py           g、正映射 F、逆映射 F⁻¹、GT 裕度
│   │   └─ schedule.py          两阶段调度 λ(n)、m_P(n)、扩散调度
│   ├─ models/
│   │   ├─ polygon_encoder.py   共享边 MLP + masked mean/max → 128 维区域 token
│   │   ├─ film.py              多尺度 Polygon-FiLM 调制头（零初始化）
│   │   ├─ gauge_policy.py      在既有特征接口挂 hook 的 GaugeDiPPERPolicy
│   │   └─ README.md            基础模型 dipper 的定位与调用契约
│   ├─ data/
│   │   ├─ traj_map.py          轨迹与地图配对解析（墙内点数判定）
│   │   ├─ maze_dataset.py      maze 图像 / 轨迹 / 配对的读取
│   │   └─ gauge_dataset.py     GaugePolygonSample 构建、保存与加载
│   └─ training/
│       ├─ noise_step.py        训练步：逆映射 GT → 区域相对隐变量加噪 → 正映射
│       ├─ inference.py         引导 → 建区域 → 切换重加噪 → 约束反向扩散
│       └─ train.py             训练循环与运行摘要
├─ src/mpcc/                    MPCC 走廊跟踪控制器（开发副本，发布副本在 packages/）
│   ├─ types.py                 配置、请求、结果与原因码
│   ├─ path.py                  折线几何、走廊归一化、区域分配、速度剖面
│   ├─ solver.py                HPIPM 组装与求解后的独立校验
│   └─ controller.py            一个同步控制周期与事务式换路
├─ packages/gauge_planner/      可安装包：规划 + MPCC 跟踪 + 闭环实时 + 浏览器面板
│   ├─ pyproject.toml / MANIFEST.in / build_dist.py   打包元数据与手工打包脚本
│   ├─ README.md / FILES.md     安装用法 / 逐文件说明
│   ├─ gauge_planner/mpcc/      控制器的发布副本（与 src/mpcc 一致）
│   ├─ gauge_planner/control/   bridge / replay / session：计划到控制器的接缝
│   ├─ gauge_planner/panel/     面板后端与静态资源（原 scripts/panel 已并入这里）
│   ├─ gauge_planner/_vendor/   safety_diffusion 与三份第三方库的副本
│   └─ tests/                   包内测试，不需要权重
├─ scripts/
│   ├─ demo_safe_guide_pipeline.py  主入口：安全引导 + 区域 + 采样，支持 --pairs 批量
│   ├─ panel_server.py          可视面板启动壳：转调 gauge_planner.panel，后端与前端都在包里
│   ├─ profile_pipeline.py      单次规划的分阶段计时（批次 1，逐段打印耗时与占比）
│   ├─ train_gauge.py           训练 side branch（--cache-dir / --epochs / --out）
│   ├─ audit_baseline_collisions.py / audit_gauge_on_collisions.py / audit_collision_stability.py  碰撞审计
│   ├─ visualise_regions.py / visualise_trained_model.py / visualise_sampling.py  可视化
│   ├─ demo_gauge_pipeline.py   端到端采样演示（100 步 + 区域图）
│   ├─ probe_oracle_sampler.py  采样环路的解析自检（不依赖网络权重）
│   ├─ probe_base_sampling.py   基础网络单独采样
│   ├─ probe_guide_regions.py   引导轨迹的区域有效性统计
│   └─ probe_region_unitbox.py  单位框半空间的顶点与掩码检查
├─ data/
│   └─ traj_map_pairing.csv     地图 200–249 的配对结果，5000 行
├─ tests/
│   ├─ verify_sampling.py       80 区间的覆盖率与相邻交集复现
│   ├─ smoke_geometry_gauge.py  几何 / Gauge / 调度的数值自检
│   └─ smoke_policy.py          网络结构与零初始化恒等性自检
└─ outputs/                     运行产物（.gitignore 忽略）
└─ third_party/
    ├─ README.md                保留哪些、删了哪些
    ├─ Neural-IRIS/             推理代码 + 权重 42.7 MB + 训练配置
    └─ dipper/                  网络代码 + 权重 319.7 MB + 脚本
```

## 三个部分怎么接起来

1. **采样**：给定一张占用图和一条轨迹，`sampling.stations.fixed_count_stations` 按弧长等距取 80 个站点；`sampling.neural_iris_adapter.NeuralIRISAdapter` 以站点为中心裁 $2\times2$ m 的片、重采样到 $128\times128$，调用 Neural-IRIS 得到内接椭圆与凸安全区域，并把像素半空间换算到米制世界坐标。
2. **模型**：基础模型是 DiPPeR 的原始权重，代码在仓库 `dipper/`，本目录只记录调用契约，见 `src/safety_diffusion/models/README.md`。
3. **数据**：`data/traj_map_pairing.csv` 修正「文件名里的地图号不等于轨迹实际规划的那张图」的配对问题；`src/safety_diffusion/data/traj_map.py` 是判定逻辑。训练样本取轨迹上**连续 160 个点**（`gauge_dataset.trajectory_window`，保留数据集约 0.05 m 的原始步长，与官方 `action_horizon=160` 一致）；点数不足 160 的轨迹直接拒绝，不做重采样。

## 可安装的规划与控制包

仓库根目录的 `gauge_planner-0.2.0-py3-none-any.whl` 把三件事打进同一个包：扩散规划（输入占据地图、起点、终点，输出 160 点轨迹与 160 个凸多边形走廊）、MPCC 走廊跟踪、以及带重规划线程的闭环实时会话；浏览器面板也随包发布。源码在 `packages/gauge_planner/`，包含 DiPPeR、Neural-IRIS、field-guided search 与 Gauge 采样的精简副本，只把四个权重文件和 `hpipm_python` 留作外部依赖。

```powershell
pip install gauge_planner-0.2.0-py3-none-any.whl
gauge-planner doctor
gauge-planner plan --map data\data_20230908-113959_10k_maps_100_traj\maze_occu_200.png --start -3.49 1.05 --goal -0.49 -3.30 --out outputs\plan_maze200
gauge-planner track --plan outputs\plan_maze200 --out outputs\track_maze200 --speed 0.4
gauge-planner sim --map data\data_20230908-113959_10k_maps_100_traj\maze_occu_200.png --start -3.49 1.05 --goal -0.49 -3.30 --seconds 60 --out outputs\sim_maze200
gauge-planner panel --device cuda
```

`plan` 的输出目录含 `trajectory.npy/csv`、`waypoints.csv`（0.2 m 弧长降采样，给飞控）、`corridor.json`、`corridor.geojson`、`plan.json` 与 `preview.png`；`track` 写 `trail.csv`、`steps.csv`、`track.json`；`sim` 写 `simulation.json` 与 `trail.csv`。安装、权重查找、五个子命令与 Python 接口见 `packages/gauge_planner/README.md`，逐文件职责见 `packages/gauge_planner/FILES.md`。`scripts/panel_server.py` 现在只是转调 `gauge_planner.panel` 的薄壳，从仓库直接启动面板仍然可用。重新打包前先跑 `python packages\gauge_planner\sync_vendor.py`，确认包内副本与 `src/`、`third_party/` 一致（带 `--write` 可自动同步），再执行 `python packages\gauge_planner\build_dist.py --out .`。

## 目录内的第三方代码

| 内容 | 位置 | 体量 |
|---|---|---|
| 凸安全区域库 `iris_region`（源码见 `iris_region/`）+ 两份算法权重 | `third_party/iris_region/` | 90.5 MB |
| DiPPeR 网络复现代码 + 权重 | `third_party/dipper/` | 320.7 MB |

`third_party/iris_region/` 是 `iris_region/` 的安装副本，原来的 `Neural-IRIS` 与 `ray_iris` 两棵参照树已在 2026-12 并入它并删除；`third_party/dipper/` 是本项目对上游 DiPPeR 的纯 Python 推理复现，不是上游源码副本。保留了哪些、删了哪些，见 `third_party/README.md`。

## 目录外的资产

| 用途 | 路径 | 体量 |
|---|---|---|
| maze 数据集，10000 张图 × 100 条轨迹 | `data\data_20230908-113959_10k_maps_100_traj`（仓库内，由 `DEFAULT_DATA_DIR` 解析） | 3.8 GB |

数据集已复制进仓库；路径由 `src/safety_diffusion/data/maze_dataset.py` 的 `DEFAULT_DATA_DIR` 以相对仓库根的方式解析，换机器不用改代码。`_find_dir("Neural-IRIS")` 先命中本目录里的副本。

## 环境

解释器固定用 `E:\CondaEnvData\envs\GGMPC\python.exe`（Python 3.10.19、torch 2.9.1+cu126）。仓库默认的 python3.14 里 torch 装坏了，python312 缺 torchvision 与 shapely，两者都不能用。

## 数据事实

- `maze_occu_<id>.png`：$100\times100$ uint8，取值 ${0,100}$，非 0 为障碍，$0.1$ m/像素，覆盖 $[-5,5]^2$ m。
- `maze_<id>_traj_<k>.npy`：float64，形状 $(2,N)$，世界坐标米。
- 配对结果：5000 条里 `own` 4865（97.3%）、`shifted` 64（1.28%）、`unresolved` 71（1.42%）。

## 复现结果

> 下面两张表和「已知问题」里的实测数字都是**改动前**的口径（整条轨迹按弧长重采样成 180 点、90 个站点、180 个区域）。现在改成 160 点连续窗口 + 80 站点 + 160 个区域，这些数字需要重新统计。

`tests/verify_sampling.py`，GGMPC 解释器，每条轨迹 $80$ 个站点：

| 样本 | 覆盖率 | 断裂 | 相邻交集中位 | 最小 | 面积中位 | 耗时 |
|---|---|---|---|---|---|---|
| maze_0 → 0 | 100.00% | 0 | 1.835 m² | 1.201 m² | 2.00 m² | 695 ms |
| maze_4813 → 4812 | 100.00% | 0 | 1.733 m² | 1.184 m² | 2.00 m² | 559 ms |
| maze_9776 → 9775 | 100.00% | 0 | 1.794 m² | 1.149 m² | 1.92 m² | 535 ms |
| maze_3372 → 3371 | 100.00% | 0 | 1.632 m² | 1.065 m² | 1.99 m² | 493 ms |

判定口径：轨迹按 2 cm 密采样，未覆盖连续段超过 5 cm 才记一段断裂；相邻交集取 shapely 真实二维多边形相交面积。

### 单次生成耗时

单条轨迹、batch 1、顺序执行（RTX 4070 空闲，`maze_233` 轨迹 14，种子 0，加速版 2+8 调度）：

| 阶段 | 耗时 |
|---|---|
| 约束阶段网络前向（8 次） | 59.5 ms |
| IRIS 区域预测（ray_iris，80 站，含 80 次裁剪） | 29.9 ms |
| 引导阶段网络前向（2 次） | 12.3 ms |
| 区域序列与中心计算（160 区） | 5.8 ms |
| 安全路径搜索 + 平滑 + 条件编码 | 5.8 ms |
| 正映射解码、调度、杂项 | 4.0 ms |
| 合计（纯规划） | 约 0.11 s |

面板还要额外付约 29 ms 的每步动画记录与 124 KB JSON 打包，这部分只服务可视化，规划本身不需要。标准版（20+80）的约束阶段是 80 次前向，纯规划约 0.75 s。

复现命令（`--runs` 是参与稳定值统计的样本数，首轮含约 0.5 s 预热）：

```powershell
$env:PYTHONPATH="src"; & "E:\CondaEnvData\envs\GGMPC\python.exe" scripts\profile_pipeline.py --device cuda --runs 5 --model accelerated
```

区域构建走批量实现：80 站一次裁剪、一次 ray_iris 前向、一次解码，160 区一次装配，没有逐站或逐区的 Python 循环。批量路径不覆盖的情况（区域不可用、需要复制前一个区域、顶点求交退回 shapely）会自动退回原来的逐区实现；两条路径在 7 组真实数据上逐位相同，`tests/test_batch_geometry.py` 守着这个等价性。

## Gauge 条件扩散

按 `docs/DiPPeR_Gauge_完整算法设计方案_V7_Gauge条件移入网络设计.md` 实现，分三层：

1. **几何层**：`sampling/regions.py` 把引导轨迹变成 $80$ 个均匀站点、每站点一个 Neural-IRIS 凸区域，再按 $A_1,O_1,A_2,\dots,O_{79},A_{80}$ 排成 $160$ 个区域，末端复制 $A_{80}$；`geometry/regions.py` 负责中心与有效性检查：原始区域与交集统一用**多边形面积质心**作 Gauge 中心（`geometry/halfspaces.py` 的 `centroid`），参考点只由几何决定。中心规则不改多边形，只有 Gauge 映射的参考点由它决定；原先可选的两阶段规则已从实现中移除。
2. **Gauge 层**：`gauge/mapping.py` 计算 $g_{i}(v)=\max_j a_{ij}^{\top}v/d_{ij}$、正映射 $F_{P_i,\lambda}$ 与逆映射 $F^{-1}_{P_i,\lambda}$；`gauge/schedule.py` 给出两阶段调度：前 $20$ 个反向步（$t=99\to80$）无约束，$\lambda=+\infty$、$m_P=0$；后 $80$ 步（$t=79\to0$）固定 $\lambda=1$、$m_P=1$。
3. **网络层**：`models/polygon_encoder.py` 把每个区域的半空间压成 $128$ 维 token，`models/film.py` 在 $5$ 个尺度上做 Polygon-FiLM，`models/gauge_policy.py` 用 forward hook 改既有特征输出，调制头零初始化。尺度固定为 $\lambda=1$，因此没有 Gauge Scale Encoder，也没有时变融合模块。

```powershell
& "E:\CondaEnvData\envs\GGMPC\python.exe" tests\smoke_geometry_gauge.py   # 几何 / Gauge / 调度
& "E:\CondaEnvData\envs\GGMPC\python.exe" tests\smoke_policy.py           # 网络结构与零初始化恒等性
& "E:\CondaEnvData\envs\GGMPC\python.exe" scripts\probe_oracle_sampler.py # 采样环路的解析自检
& "E:\CondaEnvData\envs\GGMPC\python.exe" scripts\demo_gauge_pipeline.py --seed 0
```

复现数字（maze_0 → map 0，GGMPC 解释器，CPU）：

| 项 | 数值 |
|---|---|
| 区域序列 | $180$ 个，$89$ 个交集，原始面积中位 $1.9997\ \mathrm{m^2}$ |
| 交集面积 | 中位 $1.8352\ \mathrm{m^2}$，最小 $1.2013\ \mathrm{m^2}$ |
| 区域中心到边界的最近距离 | $0.4786\ \mathrm{m}$ |
| GT 的 $g$ | 最大 $0.8085$，$180/180$ 个点 $\delta>0$ |
| 约束阶段 $\lambda$ | 固定 $1$（$t\le79$），引导阶段 $+\infty$ |
| 正逆映射往返误差 | $8.882\times10^{-16}$ |
| 参数量 | 基础 $83{,}783{,}746$，新增 $776{,}640$，合计 $84{,}560{,}386$ |
| 零初始化偏差 | 与原始网络逐元素差 $0$；扰动调制头后 $5.173\times10^{-3}$ |
| 解析自检（用固定 GT 潜变量反推噪声） | 100 步后与 GT 最大偏差 $2.9\times10^{-7}\ \mathrm{m}$ |

自检脚本 `probe_oracle_sampler.py` 把网络的输出噪声反解成「应该产生哪条干净轨迹」，因此只要采样环路的 $\lambda$ 索引、坐标切换或噪声代数有一处错，误差就是米级；实测 $2.9\times10^{-7}\ \mathrm{m}$ 说明环路本身正确。

（以上 180 点 / 776,640 参数属于旧口径。）side branch 现已训练：最终存档 `outputs/gauge_train_160c_s0p1/gauge_side_branch.pt`，100 epoch、81,300 步、末 epoch 平均 loss 0.0845，实测见主方案文档。下面这段数字来自已删除的时变 Gauge 方案（每步重建 $\hat X_0$ 后重新加噪），保留作对照：`demo_gauge_pipeline.py` 在 maze_0 traj_0 上跑三个随机种子，轨迹点 $100\%$ 落在各自区域内、碰墙 $2/4/1$ 个（引导轨迹是 $11/11/15$ 个），但路径长度 $112.7\ \mathrm{m}$（引导约 $12\ \mathrm{m}$）、起点偏差最大 $6.80\ \mathrm{m}$，$g$ 最大 $0.998$。把 $\lambda_{\max}$ 放大 $10^4$ 倍后结果几乎不变，说明偏差来自未训练网络本身。改成两阶段固定约束后需要重新统计。

## 已知问题

- **坐标约定**：`NeuralIRISAdapter.patch` 用 `(origin + coords) / resolution_m` 索引地图，即假定地图左下角在 $(0,0)$。而数据集轨迹是 $[-5,5]^2$ 的世界坐标，必须先加 $5$ m 再传进去。直接传世界坐标会静默裁到地图外的错误区域，实测 maze_0 覆盖率掉到 $82.01\%$、4 段断裂；加上偏移后四条配对样本都是 $100.00\%$。这是调用侧约定，不是模型问题。
- **椭圆中心偏移**：$2$ m 裁片下，预测椭圆中心相对片中心的中位偏差约 20 像素（$0.32$ m）；训练尺度是 $0.25$ m/像素，同样的偏差只对应 2.5 像素。`generate_safe_region` 以预测中心为种子构造半空间，所以多边形围绕预测中心展开。四条样本实测 90 个站点全部落在各自区域内（`station_covered` 均值 $1.00$）。Gauge 中心不使用这个偏移中心：取多边形面积质心。下面这组实测是 3252 条缓存样本上已移除的两阶段规则与更早的椭圆中心/交集质心口径的对照（质心口径的全量缓存重训结果见 `docs/主方案_安全引导Gauge扩散规划.md` 第 4 节）：中心序列抖动均值从旧规则（椭圆中心/交集质心）的 $0.081\ \mathrm{m}$ 升到 $0.232\ \mathrm{m}$（3252/3252 条全部变大，GT 自身 $0.004\ \mathrm{m}$），单点放大上限均值 $5.85\to5.59$、中位 $2.09\to2.15$，GT 的 $g$ 最大值均值 $0.557\to0.578$。第二阶段在这些样本上几乎不生效：517,068 个区域里只有 6 个被第二阶段移动，3247 条样本的最大内接圆圆心处处唯一，引导点 $q_i$ 实际不起作用。
- **逆映射的数值护栏**：$F^{-1}$ 只在 $g<\lambda$ 上有定义，靠近边界时放大系数趋于无穷。`gauge/mapping.py` 的 `MAX_AMPLIFICATION=1e3` 把放大倍数超过该值或越出定义域的点原样保留，并计入 `invalid_points`（未训练的端到端演示里约 $4.5\%$ 的点命中）。训练数据用 GT 时不会触发。
- **引导轨迹的区域修复**：引导轨迹不保证无碰撞。实测 maze_0 有 $6/90$ 个站点落在墙格（先 snap 到最近自由格），另有 $10$ 个区域或交集无效（相邻区域不相交、预测椭圆中心跑出 $2$ m 裁片），`on_invalid="copy_previous"` 把它们替换成最近的有效邻居并记入 `copied_regions`；`on_invalid="raise"` 仍是默认，训练数据可用它筛样本。
