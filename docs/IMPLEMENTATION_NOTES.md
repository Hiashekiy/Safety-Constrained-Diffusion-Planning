# Gauge 条件扩散实现说明

本文件说明 `src/safety_diffusion/` 里各模块与 `docs/DiPPeR_Gauge_完整算法设计方案_V7_Gauge条件移入网络设计.md`（下称 V7）的对应关系、可复现的数值、以及已知边界。全部实验在 `E:\CondaEnvData\envs\GGMPC\python.exe`（Python 3.10.19、torch 2.9.1+cu126）上跑，CPU。

## 1. 模块与条款对应

| V7 条款 | 实现位置 | 说明 |
|---|---|---|
| §2 区域序列 | `geometry/regions.py` | $180$ 个槽位：$A_1,O_1,\dots,A_{90}$ 后复制 $A_{90}$；中心 $c_{2i-1}=c_i^{e}$、$c_{2i}=\mathrm{Centroid}(O_i)$、$c_{180}=c_{179}$ |
| §2 数据接口 | `data/gauge_dataset.py` | `GaugePolygonSample`，几何全部在 $[-1,1]^2$ 单位框 |
| §3 区域来源 | `sampling/regions.py` | 引导轨迹 → $90$ 个均匀站点 → Neural-IRIS 预测 → 交集 |
| §4 Gauge 函数 | `gauge/mapping.py` | $g_i(v)=\max_j a_{ij}^{\top}v/d_{ij}$，$d_{ij}=b_{ij}-a_{ij}^{\top}c_i$ |
| §4 正映射 | `gauge/mapping.py: forward_map` | $F_{P,\lambda}(z)=c+(z-c)/(1+g(z-c)/\lambda)$ |
| §4 逆映射 | `gauge/mapping.py: inverse_map` | $F^{-1}_{P,\lambda}(x)=c+\lambda/(\lambda-g(x-c))\,(x-c)$ |
| §5 调度 | `gauge/schedule.py` | $S(u)=6u^5-15u^4+10u^3$，$\lambda(n)=\lambda_{\max}^{1-m_P(n)}$，$n<10$ 时为恒等 |
| §5 尺度编码 | `gauge/schedule.py: gauge_scale_code` | $[\ell_\lambda,a_\lambda]$，$\ell_\lambda=\log\lambda/\log\lambda_{\max}$ |
| §8 区域编码 | `models/polygon_encoder.py` | 边特征 $[a_x,a_y,d]$，共享 MLP $3\to64\to128$，masked mean/max 后拼中心 |
| §9 多尺度调制 | `models/film.py`、`models/gauge_policy.py` | $h'=(1+m_P\gamma)\odot h+m_P\beta$，$\gamma,\beta$ 零初始化 |
| §6 训练步 | `training/noise_step.py` | 逆映射 GT → 加噪 → 正映射得网络输入 |
| §7 推理 | `training/inference.py` | 前 $10$ 步走原网络，$t=90$ 取 $\hat X_0$ 作引导，之后逐步切换坐标 |

调制挂点用 `register_forward_hook` 改既有模块的输出，不改任何层定义：

| 尺度 | 模块路径 | 通道 × 长度 |
|---|---|---|
| encoder1 | `noise_pred_net.down_modules.0.1` | $256\times180$ |
| encoder2 | `noise_pred_net.down_modules.1.1` | $512\times90$ |
| bottleneck | `noise_pred_net.down_modules.2.1` | $1024\times45$ |
| decoder1 | `noise_pred_net.up_modules.0.2` | $512\times90$ |
| decoder2 | `noise_pred_net.up_modules.1.2` | $256\times180$ |

## 2. 可复现的数值

`tests/smoke_geometry_gauge.py`（maze_0 traj_0）：

- $180$ 个区域，`kinds` 前四位为 `original, overlap, original, overlap`，末两位 `original, terminal_copy`；
- 每个区域最多 $10$ 个半空间；交集 $89$ 个，面积中位 $1.8352\ \mathrm{m^2}$、最小 $1.2013\ \mathrm{m^2}$；
- 中心到各边界的最小距离 $0.4786\ \mathrm{m}$；
- GT 的 $g$：最小 $0.0071$、中位 $0.0705$、最大 $0.8085$，$180/180$ 个点 $\delta_i=1-g_i>0$；
- $\lambda_{\max}=68.449$；正逆映射往返误差 $8.882\times10^{-16}$；
- 尺度编码 $(n=0,10,50,89,99)$ 为 $(0,0),(1,1),(0.4881,1),(0,1),(0,1)$。

`tests/smoke_policy.py`：

- 权重加载 $1.0\ \mathrm{s}$；参数量 基础 $83{,}783{,}746$、新增 $776{,}640$、合计 $84{,}560{,}386$；
- 门控为 $0$ 时与原始网络逐元素差 $0$；零初始化时与原始网络逐元素差 $0$；
- 扰动调制头后差 $5.173\times10^{-3}$，说明 hook 真的生效。

`scripts/probe_oracle_sampler.py`：把固定 GT 的干净潜变量反解成每一步应输出的噪声。环路正确时 $100$ 步后仍等于 GT；实测最大偏差 $2.9\times10^{-7}\ \mathrm{m}$（$\approx$ float32 精度），$g$ 最大值与 GT 完全一致，`invalid_points` 为 $0$。

## 3. 已知边界

### 3.1 逆映射的数值护栏

$F^{-1}$ 只在 $g<\lambda$ 上有定义，$g\to\lambda^-$ 时放大系数 $\lambda/(\lambda-g)\to\infty$。未训练的迭代会漂出当前定义域，因此 `inverse_map` 在 `strict=False` 时：

- 分母 $\lambda-g\le0$，或放大系数超过 `MAX_AMPLIFICATION=1e3` 的点原样保留；
- 这些点计入 `GaugeStats.invalid_indices`，每步数量累加到采样日志的 `invalid_points`。

训练用 GT 时不会触发（GT 的 $g$ 最大 $0.8085$，$\lambda$ 最小为 $1$）。

### 3.2 引导轨迹的区域修复

引导轨迹是网络在 $t=90$ 的一次预测，不保证无碰撞，也不保证相邻站点区域相交。实测 maze_0 traj_0：

- $6/90$ 个站点落在墙格，`snap_stations_to_free` 把它们移到最近的自由格中心（最多 $3$ 格）；
- 原始区域退化 $0$ 个，但相邻区域不相交导致 $10$ 个交集为空；
- `on_invalid="copy_previous"` 用最近的有效邻居填充，记入 `failed_regions` 与 `copied_regions`。

maze_4813 traj_0 是 $4$ 个站点落墙、$7$ 个区域被填充、交集最小 $0.821\ \mathrm{m^2}$。默认仍是 `on_invalid="raise"`，训练数据可以用它把这类样本整条剔除。

### 3.3 未训练时的端到端采样

`scripts/demo_gauge_pipeline.py --seed 0/1/2`（maze_0 traj_0）测得：

| 种子 | 区域内比例 | 碰墙 | $g$ 最大 | 路径长度 | 起点偏差 | `invalid_points` |
|---|---|---|---|---|---|---|
| 0 | $100\%$ | $2$ | $0.998$ | $112.7\ \mathrm{m}$ | $6.80\ \mathrm{m}$ | $812$ |
| 1 | $100\%$ | $4$ | $0.999$ | — | $0.31\ \mathrm{m}$ | $780$ |
| 2 | $100\%$ | $1$ | $0.998$ | — | $6.73\ \mathrm{m}$ | $775$ |

引导轨迹自身碰墙 $11/11/15$ 个点。轨迹点确实被压进各自区域（$g<1$），但顺序被打破、端点漂移，路径长度是引导的约 $9$ 倍。把 $\lambda_{\max}$ 放大 $10^4$ 倍（映射近似恒等）后结果几乎不变，说明偏差来自未训练的网络本身，而不是 Gauge 映射或采样环路。

## 4. 复现命令

```powershell
$py = "E:\CondaEnvData\envs\GGMPC\python.exe"
& $py tests\smoke_geometry_gauge.py
& $py tests\smoke_policy.py
& $py scripts\probe_oracle_sampler.py
& $py scripts\probe_guide_regions.py
& $py scripts\demo_gauge_pipeline.py --seed 0 --out outputs\gauge_demo
```

`demo_gauge_pipeline.py` 写出 `outputs/gauge_demo/sampling.npz`、`summary.json` 与 `sampling.png`（占用图 + 绿区域 + 橙色引导 + 红色最终轨迹）。