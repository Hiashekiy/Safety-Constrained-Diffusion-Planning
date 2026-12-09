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
- 扰动调制头后差 $5.031\times10^{-3}$，说明 hook 真的生效；
- 送入策略的区域几何是 `to_unit_box` 归一化后的单位框数据。

`scripts/probe_oracle_sampler.py`：把固定 GT 的干净潜变量反解成每一步应输出的噪声。环路正确时 $100$ 步后仍等于 GT；实测最大偏差 $2.9\times10^{-7}\ \mathrm{m}$（$\approx$ float32 精度），$g$ 最大值与 GT 完全一致，`invalid_points` 为 $0$。

## 3. 已知边界

### 3.1 逆映射的数值护栏

$F^{-1}$ 只在 $g<\lambda$ 上有定义，$g\to\lambda^-$ 时放大系数 $\lambda/(\lambda-g)\to\infty$。未训练的迭代会漂出当前定义域，因此 `inverse_map` 在 `strict=False` 时：

- 分母 $\lambda-g\le0$，或放大系数超过 `MAX_AMPLIFICATION=1e3` 的点原样保留；
- 这些点计入 `GaugeStats.invalid_indices`，每步数量累加到采样日志的 `invalid_points`。

训练用 GT 时不会触发（GT 的 $g$ 最大 $0.8085$，$\lambda$ 最小为 $1$）。

采样环路不再容忍这种失败：每一步检查 `stats.valid`，默认 `on_inverse_failure="raise"` 抛出 `InverseMapFailure`（带 $t$、$\lambda$、无效点索引）；`"mark"` 只把失败样本标记为无效并把其轨迹置为 NaN，未转换的坐标不会进入下一阶段，也不会污染同批其它样本。

### 3.2 引导轨迹的区域修复

引导轨迹是网络在 $t=90$ 的一次预测，不保证无碰撞，也不保证相邻站点区域相交。无效区域一律显式拒绝，不再回退到裁剪矩形这类未做障碍分离的“假安全区域”：

- 站点落在墙格时，`snap_stations_to_free` 把它们移到最近的自由格中心（最多 $3$ 格）；半径内找不到自由格的站点会被报告，调用方必须拒绝该样本；
- Neural-IRIS 输出无效（无半空间、非有限、不是有界多边形、面积非正）或种子站点不在生成区域内时，`NeuralIRISAdapter.infer` 抛出带 station 索引的 `NeuralIRISError`；
- `on_invalid="copy_previous"` 复制的区域必须通过验证（覆盖被替换站点的站点、不触碰障碍格）；无法验证（例如复制的是交集区域，或没传站点与地图）时 `seq.valid=False`，样本作废；
- 训练数据构建使用默认的 `on_invalid="raise"`，无效样本整条剔除。

实测 maze_0 traj_0（未训练分支的引导轨迹）：$6/90$ 个站点落墙并被吸附；吸附后第 $4$ 个站点的区域不覆盖站点，样本被拒绝。maze_4813 traj_0 同样在第 $54$ 个站点被拒绝。

### 3.3 未训练时的端到端采样

修复后 `scripts/demo_gauge_pipeline.py`（maze_0 traj_0，seed 0）在区域生成阶段即被拒绝并以退出码 $1$ 结束：

```text
sample rejected: the guide trajectory produced no usable safe regions
  NeuralIRISError: station 55: seed station [3.3, 2.6] m is outside the generated safe region
```

也就是说，未训练分支在 $t=90$ 给出的引导轨迹会产出不覆盖种子站点的区域；按当前策略这类样本必须拒绝，不能用未验证的区域继续采样。修复前该样本会被静默接受并继续采样（引导轨迹自身碰墙 $11$ 个点、端点漂移、路径长度约为引导的 $9$ 倍），说明偏差来自未训练的网络本身。训练分支权重后需要重新统计该演示。

## 4. 复现命令

```powershell
$py = "E:\CondaEnvData\envs\GGMPC\python.exe"
& $py tests\smoke_geometry_gauge.py
& $py tests\smoke_policy.py
& $py scripts\probe_oracle_sampler.py
& $py scripts\probe_guide_regions.py
& $py scripts\demo_gauge_pipeline.py --seed 0 --out outputs\gauge_demo
```

`demo_gauge_pipeline.py` 在样本被接受时写出 `outputs/gauge_demo/sampling.npz`、`summary.json` 与 `sampling.png`（占用图 + 绿区域 + 橙色引导 + 红色最终轨迹）；引导区域无效时直接拒绝并退出。

新增的针对性测试：

```powershell
& $py -m pytest tests -q
```