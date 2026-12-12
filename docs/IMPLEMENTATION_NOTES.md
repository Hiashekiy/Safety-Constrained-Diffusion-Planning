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
| §5 调度 | `gauge/schedule.py` | 两阶段：$n<20$（$t=99\to80$）时 $\lambda=+\infty$、$m_P=0$；$n\ge20$（$t=79\to0$）时 $\lambda=1$、$m_P=1$ |
| §5 尺度编码 | 已删除 | 尺度固定为 $\lambda=1$：Gauge Scale Encoder、时变融合模块与 `gauge_scale_code` 一并删除 |
| §8 区域编码 | `models/polygon_encoder.py` | 边特征 $[a_x,a_y,d]$，共享 MLP $3\to64\to128$，masked mean/max 后拼中心 |
| §9 多尺度调制 | `models/film.py`、`models/gauge_policy.py` | $h'=(1+m_P\gamma)\odot h+m_P\beta$，$\gamma,\beta$ 零初始化 |
| §6 训练步 | `training/noise_step.py` | 固定 $z_0=F^{-1}_{P,1}(X_{GT})$ → 潜空间加噪 → 正映射得网络输入；只采样 $t\in\{0,\dots,79\}$ |
| §7 推理 | `training/inference.py` | 前 $20$ 步走原网络，$t=80$ 取 $\hat X_0$ 建区域；后 $80$ 步固定 $\lambda=1$，只用正映射构造网络输入、潜变量按标准 DDPM 后验更新，循环结束后解码一次 |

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
- 约束阶段 $\lambda=1$；正逆映射往返误差 $8.882\times10^{-16}$；
- 门控/$\lambda$ $(n=0,19,20,99)$ 为 $(0,+\infty),(0,+\infty),(1,1),(1,1)$。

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

训练用 GT 时不会触发（GT 的 $g$ 最大 $0.8085$，$\lambda$ 固定为 $1$）。

采样环路不再容忍这种失败：约束阶段每一步检查端点逆映射的 `stats.valid`，默认 `on_inverse_failure="raise"` 抛出 `InverseMapFailure`（带 $t$、$\lambda$、无效点索引）；`"mark"` 只把失败样本标记为无效并把其轨迹置为 NaN，未转换的坐标不会进入下一阶段，也不会污染同批其它样本。循环内不再有轨迹级逆映射，因此不再有逐步的 `invalid_points`。

### 3.2 引导轨迹的区域修复

引导轨迹是网络在 $t=90$ 的一次预测，不保证无碰撞，也不保证相邻站点区域相交。无效区域一律显式拒绝，不再回退到裁剪矩形这类未做障碍分离的“假安全区域”：

- 站点落在墙格时，`snap_stations_to_free` 把它们移到最近的自由格中心（最多 $3$ 格），输入输出都保持 $[0,10]$ 地图坐标系（修复前误减 $5\ \mathrm{m}$，会让被吸附的站点在错误位置取局部地图）；半径内找不到自由格的站点会被报告，调用方必须拒绝该样本；
- 障碍检查覆盖所有与多边形相交的栅格，而不只是顶点、边中点与中心；
- Neural-IRIS 输出无效（无半空间、非有限、不是有界多边形、面积非正）或种子站点不在生成区域内时，`NeuralIRISAdapter.infer` 抛出带 station 索引的 `NeuralIRISError`；
- `on_invalid="copy_previous"` 复制的区域必须通过验证（覆盖被替换站点的站点、不触碰障碍格）；无法验证（例如复制的是交集区域，或没传站点与地图）时 `seq.valid=False`，样本作废；
- 训练数据构建使用默认的 `on_invalid="raise"`，无效样本整条剔除。

实测 maze_0 traj_0（未训练分支的引导轨迹）：$6/90$ 个站点落墙并被吸附，吸附后 90 个 Neural-IRIS 区域全部有效且覆盖各自站点；样本最终因 $4$ 个相邻区域交集为空、其复制区域无法验证覆盖性而被拒绝。maze_4813 traj_0 仍在第 $54$ 个站点被拒绝（该站点未被吸附，属于 Neural-IRIS 输出不覆盖种子点）。

### 3.3 未训练时的端到端采样

修复后 `scripts/demo_gauge_pipeline.py`（maze_0 traj_0，seed 0）在区域阶段被拒绝并以退出码 $1$ 结束：

```text
sample rejected: the guide trajectory produced no usable safe regions
  RegionValidityError: guide regions contain unverified copies: [...]
```

修复站点吸附的坐标系后，原先“第 55 个站点的区域不覆盖种子点”已消失（该站点此前被错误地放到 $(3.3,2.6)$，实际应为 $(8.3,7.6)$）。当前拒绝原因是未训练引导轨迹的 $4$ 对相邻区域交集为空，其复制区域无法验证覆盖性。修复前这类样本会被静默接受并继续采样（引导轨迹自身碰墙 $11$ 个点、端点漂移、路径长度约为引导的 $9$ 倍），说明偏差来自未训练的网络本身。训练分支权重后需要重新统计该演示。

## 3.4 训练工程闭环

- `collate_samples` 把每个样本的半空间轴补齐到 Batch 最大值（`A=0`、`bias=0`、`mask=False`），因此不同地图、不同区域的边数可以同批；补齐行对 $g$ 与 Polygon Encoder 没有影响。
- `train()` 按 `batch_size` 取小批量，不再一次性送入全部样本；只支持 $100$ 步扩散配置（`TrainConfig.num_timesteps` 与 `alphas_cumprod` 长度都会被校验），因为 Gauge 调度的 20/80 两阶段是固定的。
- 训练结束用 `policy.save_side_branch(path)` 保存分支权重；`policy.load_side_branch(path)`（或 `from_checkpoint(..., side_checkpoint=...)`）严格校验缺失/多余参数、拒绝任何 `base.*` 条目，并验证原始权重未被改动。尺度固定为 $\lambda=1$，因此权重文件不再携带 `lambda_max`，加载返回 `None`，推理不需要复用任何标定值。
- 配对状态为 `unresolved` 或 `map_used` 上仍有撞墙点的样本，在 `build_gauge_sample` 中抛 `InvalidMapPairError`，不会进入训练集；`wall_hits` 现在把地图外的点直接计为碰撞，不再裁剪到边界。
- 逆映射把非有限输入（NaN）纳入无效判定，`broadcast_lambda` 要求 $\lambda>0$ 或 $+\infty$。

## 4. 中心规则：面积质心（默认）/ V1 两阶段 Chebyshev（可选）

当前默认规则是**多边形面积质心**：`centre_rule` 缺省即 `"centroid"`，原始区域与交集都取各自多边形的质心，参考点与引导点无关。下面这一段记录 V1 两阶段 Chebyshev 口径的实现细节，用 `centre_rule="chebyshev_guide"` 时仍然生效。

V7 文档写的是「不通过 Chebyshev Center 或最大面积内接椭圆重新计算中心，原始区域沿用预测椭圆中心、交集使用面积质心」。V1 的两阶段 Chebyshev 方案对原始区域与交集统一适用：

1. 第一阶段求最大内接圆：$\max_{c_i,r_i} r_i$ s.t. $a_{ij}^{\top}c_i+r_i\le b_{ij}$（法向量已归一化），得 $r_i^*$；
2. 第二阶段在 $C_i^*=\{c:a_{ij}^{\top}c+r_i^*\le b_{ij}\}$ 中取 $c_i=\arg\min_{c\in C_i^*}\|c-q_i\|_2^2$，$q_i$ 为对应引导轨迹点：原始区域用自身站点，交集用相邻两站点中点。

实现位置 `geometry/chebyshev.py`：两个阶段都用枚举精确求解，不依赖迭代求解器。第一阶段的最优点是 $(c_x,c_y,r)$ 可行多面体的顶点（三个约束同时紧），枚举三元组即可；第二阶段是 $q_i$ 到凸集 $C_i^*$ 的投影，候选只有 $q_i$ 本身（若在 $C_i^*$ 内）、$q_i$ 在各约束直线上的投影、以及约束直线的两两交点。中心只由多边形几何决定，引导点只在圆心不唯一时消除任意性；多边形本身不变，因此安全集不变，且每个中心的边界距离 $d_{ij}=b_{ij}-a_{ij}^{\top}c_i$ 都不小于 $r_i^*$。最大内接圆半径 $\le 0$（空多边形或退化多边形）时显式拒绝该区域。

`RegionSequence` 新增 `radius` 数组（Chebyshev 口径下是每个区域的 $r_i^*$，质心口径下是质心到边界的最小距离，未启用任何规则时为 $0$），`diagnostics` 新增 `chebyshev_radius_min`、`chebyshev_radius_median`、`stage2_moved`、`guide_distance_median`、`guide_distance_max`（这些只在 Chebyshev 口径下写入），`centre_rule` 取 `"centroid"`、`"chebyshev_guide"` 或 `"adapter"`，`radius_kind` 相应取 `"centroid_margin"` 或 `"chebyshev"`。

在现有 3252 条缓存样本上只替换中心点（多边形、标签、训练配置都不变）实测：

| 指标 | 旧规则（椭圆中心 / 交集质心） | 两阶段 Chebyshev |
|---|---|---|
| 中心序列抖动均值 | $0.081\ \mathrm{m}$ | $0.232\ \mathrm{m}$ |
| 中心抖动变大的样本 | — | $3252/3252$ |
| 单点放大上限均值 / 中位 | $5.85$ / $2.09$ | $5.59$ / $2.15$ |
| GT 的 $g$ 最大值均值 | $0.557$ | $0.578$ |
| $\lambda=1$ 下逆映射失效样本 | $1$ | $3$ |

第二阶段在这些样本上几乎不生效：$517{,}068$ 个区域中只有 $6$ 个被第二阶段移动，$3247$ 条样本的最大内接圆圆心处处唯一。求解开销约 $110\ \mu\mathrm{s}$/区域。

## 5. 复现命令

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