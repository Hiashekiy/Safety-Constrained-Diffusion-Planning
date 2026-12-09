# Safety-Constrained Diffusion Planning

本项目把「Neural-IRIS 凸区域采样 → Gauge 坐标变换 → 轨迹扩散规划」这条链路所需的代码、数据与文档集中在这里，作为一个独立工程目录。目录内只放可复用的部分；大体量资产（数据集、模型权重、第三方仓库）用路径引用，不复制进来。

## 目录结构

```
Safety-Constrained Diffusion Planning/
├─ README.md                    本文件
├─ requirements.txt             运行环境（与 E:\CondaEnvData\envs\GGMPC 对齐）
├─ .gitignore
├─ configs/
│   └─ paths.example.yaml       数据集、模型权重、第三方仓库的路径模板
├─ docs/
│   ├─ INTERFACES.md            采样 / 模型 / 数据三个接口的契约
│   ├─ IMPLEMENTATION_NOTES.md  Gauge 条件扩散的实现说明与实测边界
│   ├─ Time_Varying_Gauge_Coordinate_Diffusion_算法说明.md
│   ├─ DiPPeR_Gauge_PolygonFiLM_网络设计方案_V1.md
│   └─ DiPPeR_Gauge_完整算法设计方案_V7_Gauge条件移入网络设计.md   当前实现依据
├─ src/safety_diffusion/
│   ├─ sampling/
│   │   ├─ stations.py          沿线站点选取（等弧长、固定点数、自适应）
│   │   ├─ neural_iris_adapter.py  Neural-IRIS 推理封装，输出米制凸区域
│   │   └─ regions.py           引导轨迹 → 90 原始区域 + 89 交集 → 180 序列
│   ├─ geometry/
│   │   ├─ halfspaces.py        半空间 ↔ 顶点、面积、质心、单位框换算
│   │   └─ regions.py           180 区域的排序、中心规则与有效性检查
│   ├─ gauge/
│   │   ├─ mapping.py           g、正映射 F、逆映射 F⁻¹、GT 裕度
│   │   └─ schedule.py          λ(n)、m_P(n)、Gauge Scale 编码、扩散调度
│   ├─ models/
│   │   ├─ polygon_encoder.py   共享边 MLP + masked mean/max → 128 维区域 token
│   │   ├─ gauge_encoder.py     [ℓ_λ, a_λ] → 128 维尺度 token
│   │   ├─ fusion.py            区域 token 与尺度 token 融合
│   │   ├─ film.py              多尺度 Polygon-FiLM 调制头（零初始化）
│   │   ├─ gauge_policy.py      在既有特征接口挂 hook 的 GaugeDiPPERPolicy
│   │   └─ README.md            基础模型 dipper 的定位与调用契约
│   ├─ data/
│   │   ├─ traj_map.py          轨迹与地图配对解析（墙内点数判定）
│   │   ├─ maze_dataset.py      maze 图像 / 轨迹 / 配对的读取
│   │   └─ gauge_dataset.py     GaugePolygonSample 构建、保存与加载
│   └─ training/
│       ├─ noise_step.py        训练步：逆映射 GT → 加噪 → 正映射
│       └─ inference.py         引导 → 建区域 → Gauge 坐标反向扩散
├─ scripts/
│   ├─ demo_gauge_pipeline.py   端到端采样演示（100 步 + 区域图）
│   ├─ probe_oracle_sampler.py  采样环路的解析自检（不依赖网络权重）
│   ├─ probe_base_sampling.py   基础网络单独采样
│   ├─ probe_guide_regions.py   引导轨迹的区域有效性统计
│   └─ probe_region_unitbox.py  单位框半空间的顶点与掩码检查
├─ data/
│   └─ traj_map_pairing.csv     地图 200–249 的配对结果，5000 行
├─ tests/
│   ├─ verify_sampling.py       90 区间的覆盖率与相邻交集复现
│   ├─ smoke_geometry_gauge.py  几何 / Gauge / 调度的数值自检
│   └─ smoke_policy.py          网络结构与零初始化恒等性自检
└─ outputs/                     运行产物（.gitignore 忽略）
└─ third_party/
    ├─ README.md                保留哪些、删了哪些
    ├─ Neural-IRIS/             推理代码 + 权重 42.7 MB + 训练配置
    └─ dipper/                  网络代码 + 权重 319.7 MB + 脚本
```

## 三个部分怎么接起来

1. **采样**：给定一张占用图和一条轨迹，`sampling.stations.fixed_count_stations` 按弧长等距取 90 个站点；`sampling.neural_iris_adapter.NeuralIRISAdapter` 以站点为中心裁 $2\times2$ m 的片、重采样到 $128\times128$，调用 Neural-IRIS 得到内接椭圆与凸安全区域，并把像素半空间换算到米制世界坐标。
2. **模型**：基础模型是 DiPPeR 的原始权重，代码在仓库 `dipper/`，本目录只记录调用契约，见 `src/safety_diffusion/models/README.md`。
3. **数据**：`data/traj_map_pairing.csv` 修正「文件名里的地图号不等于轨迹实际规划的那张图」的配对问题；`src/safety_diffusion/data/traj_map.py` 是判定逻辑。

## 目录内的第三方代码

| 内容 | 位置 | 体量 |
|---|---|---|
| Neural-IRIS 推理代码 + 权重 + 训练配置 | `third_party/Neural-IRIS/` | 43.3 MB |
| DiPPeR 网络代码 + 权重 + 脚本 | `third_party/dipper/` | 320.7 MB |

两者都是副本：以后在仓库根那份改动不会同步到这里，反之亦然。保留了哪些、删了哪些，见 `third_party/README.md`。

## 目录外的资产

| 用途 | 路径 | 体量 |
|---|---|---|
| maze 数据集，1000 张图 × 100 条轨迹 | `D:\ProjectDirectory\Gauge_Diffusion_Convex_Polygon\data\data_20230908-113959_10k_maps_100_traj\data_20230908-113959_10k_maps_100_traj` | 8.8 GB |
| 旧凸区域包（仅 `stations.select_stations` 用到） | `D:\ProjectDirectory\Gauge_Diffusion_Convex_Polygon\pathsafe_ellipse-3.0.0` | 21.9 MB |

数据集太大不复制；`sampling/stations.py` 的 `_find_dir("pathsafe_ellipse-3.0.0")` 会向上搜到仓库根那份。`_find_dir("Neural-IRIS")` 先命中本目录里的副本。

## 环境

解释器固定用 `E:\CondaEnvData\envs\GGMPC\python.exe`（Python 3.10.19、torch 2.9.1+cu126）。仓库默认的 python3.14 里 torch 装坏了，python312 缺 torchvision 与 shapely，两者都不能用。

## 数据事实

- `maze_occu_<id>.png`：$100\times100$ uint8，取值 ${0,100}$，非 0 为障碍，$0.1$ m/像素，覆盖 $[-5,5]^2$ m。
- `maze_<id>_traj_<k>.npy`：float64，形状 $(2,N)$，世界坐标米。
- 配对结果：5000 条里 `own` 4865（97.3%）、`shifted` 64（1.28%）、`unresolved` 71（1.42%）。

## 复现结果

`tests/verify_sampling.py`，GGMPC 解释器，每条轨迹 $90$ 个站点：

| 样本 | 覆盖率 | 断裂 | 相邻交集中位 | 最小 | 面积中位 | 耗时 |
|---|---|---|---|---|---|---|
| maze_0 → 0 | 100.00% | 0 | 1.835 m² | 1.201 m² | 2.00 m² | 695 ms |
| maze_4813 → 4812 | 100.00% | 0 | 1.733 m² | 1.184 m² | 2.00 m² | 559 ms |
| maze_9776 → 9775 | 100.00% | 0 | 1.794 m² | 1.149 m² | 1.92 m² | 535 ms |
| maze_3372 → 3371 | 100.00% | 0 | 1.632 m² | 1.065 m² | 1.99 m² | 493 ms |

判定口径与 `dipper/scripts/viz_neural_iris_regions.py` 一致：轨迹按 2 cm 密采样，未覆盖连续段超过 5 cm 才记一段断裂；相邻交集取 shapely 真实二维多边形相交面积。

## Gauge 条件扩散

按 `docs/DiPPeR_Gauge_完整算法设计方案_V7_Gauge条件移入网络设计.md` 实现，分三层：

1. **几何层**：`sampling/regions.py` 把引导轨迹变成 $90$ 个均匀站点、每站点一个 Neural-IRIS 凸区域，再按 $A_1,O_1,A_2,\dots,O_{89},A_{90}$ 排成 $180$ 个区域，末端复制 $A_{90}$；`geometry/regions.py` 负责中心规则（原始区域用椭圆中心、交集用面积质心）与有效性检查。
2. **Gauge 层**：`gauge/mapping.py` 计算 $g_{i}(v)=\max_j a_{ij}^{\top}v/d_{ij}$、正映射 $F_{P_i,\lambda}$ 与逆映射 $F^{-1}_{P_i,\lambda}$；`gauge/schedule.py` 给出 $\lambda(n)$、门控 $m_P(n)$ 与尺度编码 $[\ell_\lambda,a_\lambda]$。
3. **网络层**：`models/polygon_encoder.py` 把每个区域的半空间压成 $128$ 维 token，`models/gauge_encoder.py` 编码尺度，`models/fusion.py` 融合，`models/film.py` 在 $5$ 个尺度上做 Polygon-FiLM，`models/gauge_policy.py` 用 forward hook 改既有特征输出，调制头零初始化。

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
| 标定的 $\lambda_{\max}$ | $68.449$ |
| 正逆映射往返误差 | $8.882\times10^{-16}$ |
| 参数量 | 基础 $83{,}783{,}746$，新增 $776{,}640$，合计 $84{,}560{,}386$ |
| 零初始化偏差 | 与原始网络逐元素差 $0$；扰动调制头后 $5.173\times10^{-3}$ |
| 解析自检（用固定 GT 潜变量反推噪声） | 100 步后与 GT 最大偏差 $2.9\times10^{-7}\ \mathrm{m}$ |

自检脚本 `probe_oracle_sampler.py` 把网络的输出噪声反解成「应该产生哪条干净轨迹」，因此只要采样环路的 $\lambda$ 索引、坐标切换或噪声代数有一处错，误差就是米级；实测 $2.9\times10^{-7}\ \mathrm{m}$ 说明环路本身正确。

网络未训练，端到端采样的结果不能当轨迹用。`demo_gauge_pipeline.py` 在 maze_0 traj_0 上跑三个随机种子：轨迹点 $100\%$ 落在各自区域内、碰墙 $2/4/1$ 个（引导轨迹是 $11/11/15$ 个），但路径长度 $112.7\ \mathrm{m}$（引导约 $12\ \mathrm{m}$）、起点偏差最大 $6.80\ \mathrm{m}$，$g$ 最大 $0.998$ 说明点被推到区域边界上。把 $\lambda_{\max}$ 放大 $10^4$ 倍后结果几乎不变，所以这不是 Gauge 映射造成的，而是未训练网络配合文档规定的「每步重建 $\hat X_0$ 后重新加噪」采样式。

## 已知问题

- **坐标约定**：`NeuralIRISAdapter.patch` 用 `(origin + coords) / resolution_m` 索引地图，即假定地图左下角在 $(0,0)$。而数据集轨迹是 $[-5,5]^2$ 的世界坐标，必须先加 $5$ m 再传进去。直接传世界坐标会静默裁到地图外的错误区域，实测 maze_0 覆盖率掉到 $82.01\%$、4 段断裂；加上偏移后四条配对样本都是 $100.00\%$。这是调用侧约定，不是模型问题。
- **椭圆中心偏移**：$2$ m 裁片下，预测椭圆中心相对片中心的中位偏差约 20 像素（$0.32$ m）；训练尺度是 $0.25$ m/像素，同样的偏差只对应 2.5 像素。`generate_safe_region` 以预测中心为种子构造半空间，所以多边形围绕预测中心展开。四条样本实测 90 个站点全部落在各自区域内（`station_covered` 均值 $1.00$）。
- `stations.select_stations` 依赖 `pathsafe_ellipse-3.0.0` 的 `ellipsenet`，其余函数（`uniform_stations`、`fixed_count_stations`）只依赖 numpy。
- **逆映射的数值护栏**：$F^{-1}$ 只在 $g<\lambda$ 上有定义，靠近边界时放大系数趋于无穷。`gauge/mapping.py` 的 `MAX_AMPLIFICATION=1e3` 把放大倍数超过该值或越出定义域的点原样保留，并计入 `invalid_points`（未训练的端到端演示里约 $4.5\%$ 的点命中）。训练数据用 GT 时不会触发。
- **引导轨迹的区域修复**：引导轨迹不保证无碰撞。实测 maze_0 有 $6/90$ 个站点落在墙格（先 snap 到最近自由格），另有 $10$ 个区域或交集无效（相邻区域不相交、预测椭圆中心跑出 $2$ m 裁片），`on_invalid="copy_previous"` 把它们替换成最近的有效邻居并记入 `copied_regions`；`on_invalid="raise"` 仍是默认，训练数据可用它筛样本。
