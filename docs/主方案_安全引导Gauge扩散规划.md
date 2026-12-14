# 主方案：安全引导的 Gauge 凸区域扩散规划

本文件是当前的主要运行方案说明。它取代 `docs/潜空间噪声尺度修订_s0p1.md` 作为主线读物（那份文件保留为修订过程记录），并补上 V7 设计文档没有覆盖的两件事：区域相对隐变量的噪声尺度，以及阶段切换与安全引导的处理。

一句话概括：用官方 DiPPeR 的前 20 步去噪给出粗引导，用 field-guided 搜索把它修成障碍地图上的安全路径，把这条路径编译成 160 个凸区域的 Gauge 约束序列，再用训练好的 side branch 在约束内完成剩余 80 步去噪。最终轨迹逐点落在自己的凸区域里，因此不穿墙。

关键数字（全部可复现，命令见第 7 节）：

| 指标 | 官方 DiPPeR | 本方案 |
| --- | --- | --- |
| 缓存 3252 对上的碰撞率 | 4.49% | 0%（146 个碰撞样本重跑 0 碰撞） |
| maze_150 traj_3 的 ADE | 基线 0.024 m | 0.096 m |
| maze_150 traj_3 的二阶差分（折痕） | 0.004 m | 0.043 m |
| 难样本 maze_233 traj_14 的 ADE | 2.74 m，159 段穿墙 | 0.46 m，0 段穿墙 |

## 1 数据与环境

- 地形数据：`data\data_20230908-113959_10k_maps_100_traj`（仓库内，`DEFAULT_DATA_DIR` 相对仓库根解析），10000 张 `maze_occu_<id>.png`（100×100，取值 0 与 100）与 1,000,000 个 `maze_<id>_traj_<k>.npy`。
- 像素分辨率 0.1 m，地图覆盖 $[0,10]^2$ m；轨迹存的是以地图中心为原点的 $[-5,5]$ m 坐标。
- 配对表 `data/traj_map_pairing.csv` 5000 行：own 4865、unresolved 71、shifted 64。
- 轨迹长度（重采样前）：中位 220 点，p5 44，p95 496；67.7% 的点数不少于 160。模型固定输出 160 点，短于 160 点的轨迹不是有效查询。
- 训练缓存 `outputs/sample_cache_160c`：3252 对，每对存 `occupancy/blocked/gt_trajectory/A/bias/centre/mask/start/goal`，几何在 $[-1,1]^2$ 单位框。
- 环境：`E:\CondaEnvData\envs\GGMPC\python.exe`（Python 3.10.19、torch 2.9.1+cu126、numpy 2.2.6、shapely 2.1.2），GPU 为 RTX 4070 12 GB。
- 基座权重：`third_party/dipper/models/model_logg_epoch_5_batch_71999.pth`，全程冻结，指纹校验 2829005.632938 训练前后不变。

坐标约定：单位框与米制之间是 $x_m=5(x_u+1)$，即 1 个隐空间单位等于 5 m；`wall_hits` 需要传 $[-5,5]$ 帧的点，即单位框米的坐标再减 5。

## 2 完整推理链

这一节按时间顺序记录我们怎样一步步定位问题，每一步都给出当时的测量，因为结论成立靠的是这些数字而不是直觉。

### 2.1 折痕不是网络没学会映射

旧配置（$s=1$、$lambda=1$、$t=80$ 切换）在 maze_150 traj_3 上采样，最终轨迹二阶差分均值 0.496 m、最大 1.462 m，真值 0.004 m，ADE 0.363 m。

表面上像是网络把条件信息丢了，但训练噪声 MSE 在 $t$ 上几乎平坦：$t$ 0–9 为 0.152，20–29 为 0.164，40–49 为 0.172，70–79 为 0.181，零预测基线是 1.0。进一步直接实测 $t=79$：$\lvert\hat\epsilon\rvert=15.2$ 对 $\lvert\epsilon\rvert=18.9$，相关系数 0.871（$t=2$ 时 0.776）。映射 $F$ 可逆，网络学到了约 83% 的方差。信息没有丢。

### 2.2 折痕在第一个约束步一次性注入

逐 $t$ 记录 ADE：$t=80$（引导阶段最后一步）0.084 m；$t=79$（第一个约束步）0.698 m；之后 80 步只回到 0.633 m。误差不是逐渐累积，而是在阶段切换那一步一次性长出来。

这一步的机制是噪声水平不匹配。引导阶段结束时隐变量已经是接近干净的轨迹，而反向链在 $t=79$ 假定状态含 $\sqrt{1-\bar\alpha_{79}}=0.95$ 的噪声；后验均值 $(z-\sqrt{1-\alpha_t}\,\epsilon)/\sqrt{\alpha_t}$ 的除数是 $\sqrt{0.094}=0.31$，干净的轨迹被放大三倍，再减去约 3 倍标准差的噪声。这一步的修补见 2.4。

### 2.3 隐空间的噪声尺度与区域尺寸不匹配

同时存在另一个独立问题。残差 $\sqrt{0.17}=0.41$ 隐空间单位即 2.05 m，而区域内切半径只有 0.12 单位即 0.6 m，残差是整个区域的 3.5 倍。末端隐变量误差 $\delta=z-z_{\mathrm{gt}}$ 的二阶差分是 1.88 单位，真值只有 0.046 单位，说明误差是白噪声而不是漂移。采样末端 160 点里有 65 点 $g>1$（真值 5 点），$g$ 的 p90 为 16.2、最大 52.8，解码增益 $1/(1+g)$ 覆盖 1 到 0.019，曲率与 $g$ 的相关系数 0.51。相邻点被压向区域中心的位置不同，于是出现锯齿。

修法是把扩散变量从物理隐变量 $z$ 换成区域相对隐变量 $u=(z-c)/s$，取 $s=0.1$。依据是逐点偏移 $\lvert z_0-c\rvert$ 的中位数 0.107 单位、p90 0.155 单位，这样数据与单位噪声同量级。约束强度 $\lambda=1$ 不变。

改完后训练行为立刻正常：旧尺度跑满 6 万步 MSE 才到 0.15 到 0.18 且随 $t$ 上升，新尺度 8750 步就到 0.148，并且分层排序恢复为 $t$ 0–9 0.2095、20–29 0.1432、40–59 0.0905、60–79 0.0853，也就是噪声越大越容易预测，符合扩散模型的一般规律。

但尺度修订本身没有消掉折痕，这一点必须说清楚：$s=0.1$ 的 epoch 30 与 epoch 50 两个存档采样出来的轨迹几乎逐点相同（ADE 0.645 对 0.645 m，折痕 1.36 对 1.38 m），而同一时期 loss 从 0.1191 降到 0.0989。尺度改动是必要的（条件数正常、收敛快），但它不是折痕主因。

### 2.4 折痕的真正来源：切换处重新加噪

在切换步把“引导阶段得到的干净轨迹”按目标时间步重新加噪，而不是把干净隐变量直接通过除法换成噪声态。设切换后第一个约束步为 $t$，写入的隐变量是

$$
u_{t}=\sqrt{\bar\alpha_{t-1}}\,u_0^{\mathrm{switch}}+\sqrt{1-\bar\alpha_{t-1}}\,\epsilon,\qquad u_0^{\mathrm{switch}}=\frac{\hat{x}_0-c}{s}
$$

实现位置是 `src/safety_diffusion/training/inference.py` 的 `at_switch` 分支。修后同一存档（epoch 50）、同一探针、四个种子：ADE 0.09 到 0.19 m，二阶差分 0.03 到 0.055 m，最大单步 0.20 到 0.25 m，零撞墙。最终 100 epoch 存档给出 ADE 0.096 m、折痕 0.043 m。

代价是明确的：$t=79$ 处重新加噪到 0.95 相当于放弃引导阶段的细节重建，所以残余 ADE 高于基线 0.024 m。

### 2.5 残余误差与“引导本身错了怎么办”

上面的实验都用真值轨迹当引导（GT-guide），这是 oracle 臂。真实运行时引导来自网络本身，而官方模型在缓存 3252 对上有 4.49% 会穿墙，在难样本上引导的 ADE 可以到 2.74 m 并穿墙 159 段。把这些错误轨迹直接当作区域构建的引导，区域序列会跟着跑到墙里。

所以主方案在引导和区域之间加一层地图搜索：把网络引导当“意图”，在障碍地图上求一条贴近意图但绝对安全的路径，再把它编译成区域。这一步用 `third_party/field-guided-search` 的 GuidanceField。

## 3 方法

### 3.1 区域序列

沿着一条引导折线按弧长等分取 80 个 station，每个 station 用 Neural-IRIS 预测一个凸区域 $A_i$（最大内接圆 + 边界半空间），相邻两个区域求交得到 $O_i$，最终序列是 80 个原始区域加 79 个交叠区域，末尾复制最后一个，共 160 个槽位，与轨迹点一一对应。

中心取多边形的**面积质心**：$c_i$ 就是该区域多边形的质心，与引导点无关，参考点只由几何决定。在 13063 条全量缓存样本上实测：质心与已移除的两阶段规则所给中心的距离中位 $0.383\ \mathrm{m}$、95 分位 $0.499\ \mathrm{m}$；质心到区域边界的最小距离中位 $0.500\ \mathrm{m}$、最小 $0.226\ \mathrm{m}$；13063 条样本的 GT 仍逐点落在各自区域内，原始区域中位面积 1.99 m²、内切半径中位 0.526 m。中心规则不改多边形，安全集不变。原两阶段规则（第一阶段取最大内接圆圆心，第二阶段在半径不变的前提下向引导点靠拢）已从实现中移除。

### 3.2 Gauge 映射与硬约束

对区域 $i$ 的第 $j$ 条半空间 $a_{ij}^{\top}v\le b_{ij}$，定义

$$
g_i(v)=\max_j\frac{a_{ij}^{\top}v}{d_{ij}},\qquad d_{ij}=b_{ij}-a_{ij}^{\top}c_i
$$

$g_i(c_i)=0$，区域边界上 $g_i=1$。正映射把任意点收进区域：

$$
F_{P,\lambda}(z)=c+\frac{z-c}{1+g(z-c)/\lambda}
$$

$\lambda=1$ 时，越界 1 倍的点被压到边界内侧；$\lambda\to\infty$ 时退化成恒等映射。解码永远在 $F$ 之后，所以输出点逐点落在自己的区域里，这就是“硬约束”的含义，不靠惩罚项。逆映射

$$
F^{-1}_{P,\lambda}(x)=c+\frac{\lambda}{\lambda-g(x-c)}\,(x-c)
$$

用于把区域内的点还原成隐变量。

### 3.3 区域相对隐变量与 side branch

扩散变量是 $u=(z-c)/s$，$s=0.1$，前向过程

$$
u_t=\sqrt{\bar\alpha_t}\,u_0+\sqrt{1-\bar\alpha_t}\,\epsilon
$$

网络输入是 $x_t=F_{P,1}(c+s\,u_t)$，训练目标是预测 $\epsilon$，损失是标准 MSE。因为噪声标签仍是标准高斯，MSE 基线与旧实验可比。

side branch 在冻结的 DiPPeR 特征上挂 Polygon-FiLM 调制，参数量 718,720（基座 83,783,746）。区域几何经共享边 MLP 与 masked mean/max 编成 128 维 token，再零初始化调制各尺度特征。代码位置：`src/safety_diffusion/models/gauge_policy.py`、`models/polygon_encoder.py`、`models/film.py`。

### 3.4 采样流程

1. $t=99$ 到 $80$：不施加区域约束，得到干净估计 $\hat{x}_0$ 作为引导。
2. 用 field-guided 搜索把引导修成安全路径（第 3.5 节）。
3. 路径平滑与重采样后，按弧长取 80 个 station，建 160 个区域。
4. 切换步按 2.4 重新加噪。
5. $t=79$ 到 $0$：每步输入 $F_{P,1}(c+s\,u_t)$，解码 $X=F_{P,1}(c+s\,u_{\mathrm{final}})$。这 80 步只取后验均值、不再注入噪声（`CONSTRAINED_NOISE_SCALE = 0`），因为注入的噪声逐点独立，解码器会把相邻点的差异放大成锯齿；实测八样本上二阶差分从 0.0286 m 降到 0.0107 m，ADE 从 0.101 m 降到 0.087 m。引导阶段（$t=99$ 到 $80$）仍按原样随机采样，多样性来自那里。

端点处理：起点终点被 clamp 到 `start`/`goal`，与区域序列的首尾端点重合。

### 3.5 安全引导

膨胀：把障碍图按 8 邻域膨胀 3 次，等价于 $(2\cdot3+1)^2$ 的方形结构元，得到 0.3 m 净空。边界不外扩，所以地图边缘的走廊仍然通行。

搜索：把引导折线转成 $[\mathrm{row},\mathrm{col}]$ 栅格序列，允许穿墙，交给 `GuidanceField.build`；起点终点若落在膨胀带内，吸附到半径 8 格内最近的自由格。优先级是 $J(n)=\alpha\hat d_G(n)-（1-\alpha)\hat F(n)+\beta\,R(n)$，其中 $\hat d_G$ 是到目标格的归一化距离、$\hat F$ 是引导场、$R$ 是净空风险。$\mathrm{lam}\cdot L\approx1.5$（$L$ 是引导路径格数，`lam` 被裁到 0.005 到 0.05），曼哈顿距离。

两个权重默认都关：`alpha=0`、`clearance_beta=0`，搜索只跟着引导场走，可行性由 0.3 m 膨胀栅格硬保证。实测（6 张图 × 2 种引导，共 12 组）：关掉后 12 组全部搜到路径并建出 160 个有效区域；路径离墙中位距离从 $0.518\ \mathrm{m}$ 降到 $0.480\ \mathrm{m}$、最小从 $0.317\ \mathrm{m}$ 降到 $0.267\ \mathrm{m}$，也就是贴着膨胀边界走；$\alpha$ 几乎不改路径（12 组里 11 组路径完全一致，1 组变长 $8.34\to8.87\ \mathrm{m}$），主要作用是加速搜索，关掉后扩展节点中位多约五成、最坏 $169\to384$。要恢复旧口径传 `alpha=0.15, clearance_beta=0.10`。

平滑与重采样：搜索结果先做 3 次 Chaikin 角切去掉 0.1 m 栅格楼梯，再 Douglas-Peucker 0.05 m，然后按弧长均分 80 个 station。消融显示平滑对最终指标几乎没有影响（233:14 两种处理的 ADE 都是 0.463 m，213:58 是 0.377 对 0.378 m，218:24 是 0.227 对 0.232 m），保留它是因为它把路径压到 16 个点、站点间距均匀。

代码：`src/safety_diffusion/sampling/safe_guide.py`（`inflate_occupancy`、`search_safe_path`、`smooth_path`、`simplify_path`）。

## 4 训练

- 数据：`outputs/sample_cache_160c` 的 13063 个样本，覆盖 maze 200–399 共 200 张图；配对表 `data/traj_map_pairing_200maps.csv` 的 20000 对里拒绝 6937 对（`trajectory_too_short` 6439、`neural_iris` 200、`map_pairing` 289、`gt_outside_regions` 9），可用 13059。缓存由 `scripts/build_training_set.py` 生成。
- 可训练参数只有 side branch 的 718,720 个；基座冻结，训练前后指纹一致。
- 优化：AdamW，学习率 $1\times10^{-4}$，weight decay $1\times10^{-6}$，warmup 500 步后余弦衰减，batch 4，$\epsilon$-预测 MSE，`min_margin=0.001`（解码前把点留 1 mm 边际）。
- 调度：60 epoch，每 epoch 3265 步，共 195,900 步；RTX 4070 上 29.5 步/秒，全程约 1.8 小时，CUDA 峰值显存 434.5 MB。
- 折角增强：`--off-label-prob 0.5 --off-label-min-timestep 40` 把一半的高 $t$ 样本的输入隐变量沿路径法向推出一条平滑凸起，epsilon 标签同步改写以保持 $u_0$ 不变；`--smooth-mu 1.0` 的解码平滑项实测梯度只有噪声项的千分之一，属惰性正则。详见 `docs/折角修复方案_错引导增强.md`。
- 收敛：step 25050（epoch 30）平均 loss 0.1191，step 41400（epoch 50）0.0989，末 epoch 0.0845，最后一步 0.0773。
- 守卫：side branch 存档写入 `latent_noise_scale`，加载时与代码常量不一致直接抛错，避免用旧尺度权重跑新尺度推理。旧存档（$s=1$）现在会被拒绝，报 `was trained with latent_noise_scale=1, but the code now diffuses with 0.1`。
- 中心规则换成面积质心后重训的版本：数据换成 `outputs/sample_cache_160c_centroid`（同一批 13063 条样本，中心由已存半空间重算为质心，实测与新规则全量重建差 $10^{-15}$ 量级），60 epoch × 3265 步 = 195,900 步，13,059 条可用（4 条被 `min_margin` 剔除），首步 loss 0.870、末步 0.044，基座指纹未变（$2829005.632938$ 前后相同）。存档 `outputs/gauge_train_160c_centroid_s0p1/gauge_side_branch.pt`。
- 复现（质心口径，当前默认）：

```
# 缓存重算脚本（scripts\recentre_cache.py）已随两阶段中心规则移除，质心缓存不再单独重算
$env:PYTHONPATH="src"; & "E:\CondaEnvData\envs\GGMPC\python.exe" scripts\train_gauge.py --cache-dir outputs\sample_cache_160c_centroid --device cuda --epochs 60 --out outputs\gauge_train_160c_centroid_s0p1
```

换中心规则前后的四臂对照（`scripts/eval_hard.py`，19 对固定样本 × 4 种子，2+4 调用）：

| 权重 | 区域口径 | 成功 / 失败 | ADE | 折痕 | 落区 | 撞墙 |
| --- | --- | --- | --- | --- | --- | --- |
| 旧（两阶段规则重训） | 两阶段规则（已移除） | 67 / 9 | 0.305 m | 0.216 m | 1.00 | 0 |
| 旧 | 面积质心 | 67 / 9 | 0.307 m | 0.205 m | 1.00 | 0 |
| 新（质心重训） | 面积质心 | 76 / 0 | 0.443 m | 0.188 m | 1.00 | 0 |
| 新 | 两阶段规则（已移除） | 76 / 0 | 0.459 m | 0.229 m | 1.00 | 0 |

按 67 个共同样本配对比较才有可比性：旧权重质心口径 ADE $0.307$、折痕 $0.205$，新权重质心口径 ADE $0.295$、折痕 $0.186$，也就是 ADE 降 4%、折痕降 9%，同时把旧权重的 9 次失败全部变成有效解（这 9 次都是难样本，把全体 76 次的 ADE 拉到 $0.443$）。新权重配质心区域优于配已移除的两阶段规则区域（$0.443$ 对 $0.459$，折痕 $0.188$ 对 $0.229$），说明训练与推理口径一致确实有收益。

## 5 实测证据

### 5.1 折痕与 ADE 的演进

| 配置 | ADE | 二阶差分 | 撞墙 |
| --- | --- | --- | --- |
| $s=1$，epoch 42 | 0.363 m | 0.496 m | 有 |
| $s=0.1$，epoch 30（未修切换） | 0.633 m | 1.36 m | 2 到 3 段 |
| $s=0.1$，epoch 50（修切换） | 0.171 m | 0.043 m | 0 |
| $s=0.1$，100 epoch（最终） | 0.096 m | 0.043 m | 0 |

最终存档的逐 $t$：$t=79$ 0.257 m，$t=60$ 0.171 m，$t=20$ 0.108 m，$t=0$ 0.096 m，单调下降，inside 100%。

### 5.2 切换点扫描（GT 引导，区域固定）

| 切换点 | 均值 ADE | 折痕 |
| --- | --- | --- |
| 80（当前） | 0.095 m | 0.043 m |
| 40 | 0.041 m | 0.015 m |
| 20 | 0.032 m | 0.015 m |

下移切换点还能再降误差，因为重新加噪的强度 $\bar\alpha_t$ 在 $t=20$ 是 0.889、在 $t=79$ 只有 0.094。当前保留 20 步引导阶段，理由是 20 步约束去噪在引导本身偏掉时是否够用还没有测过。

### 5.3 碰撞审计（`outputs/collision_audit/`）

- 缓存 3252 对：官方模型 146 对碰撞，4.49%，invalid 0。严重度：点命中中位 4、最大 12；段命中中位 27、最大 80。
- 碰撞样本的 ADE 中位 1.326 m，不碰撞样本 0.016 m。首次穿墙段号中位 13，24 对在出发两步内穿墙。
- 用最终 side branch 重跑这 146 对：0 碰撞，ADE 中位 0.120 m，inside 100%，$g_{\max}$ 中位 0.844。
- 配对表全量 5000 对：30.34% 碰撞；点数不少于 160 的 3351 对是 4.03%；点数不足 160 的 1649 对是 83.81%（短轨迹本身不是有效查询，只作记录）。
- 稳定性：223 个候选用三个与样本编号绑定的种子重跑，robust 41、marginal 96、三个种子都不碰撞 86。之前那份 146 对名单里近四成是 batch 12 那次抽样的偶然结果，碰撞率本身稳定。

### 5.4 安全引导链路（`outputs/safe_guide_demo/summary.json`）

| 样本 | 网络引导 | 搜索 | 最终 |
| --- | --- | --- | --- |
| 233:14 | ADE 2.74 m，159 段穿墙 | success，92 扩展，19 ms，路径 9.28 m（引导 15.27 m） | ADE 0.46 m，0 撞墙，inside 100% |
| 213:58 | ADE 1.83 m，121 段穿墙 | success | ADE 0.38 m，0 撞墙，inside 100% |
| 200:3 | ADE 0.07 m，0 穿墙 | success，94 扩展，17 ms | ADE 0.09 m，0 撞墙，inside 100% |

GT-guide 的对照臂在 233:14 上是 0.44 m，安全引导是 0.46 m，差 2 cm，也就是用地图搜索替代 oracle 引导的代价。

### 5.5 训练后模型的样本（`outputs/trained_model_cases/`）

| 样本 | 官方 ADE / 撞墙段 | Gauge ADE / 撞墙段 |
| --- | --- | --- |
| 213:58 | 2.73 m / 18 | 0.36 m / 0 |
| 233:14 | 2.53 m / 78 | 0.44 m / 0 |
| 218:24 | 0.38 m / 37 | 0.20 m / 0 |
| 200:3 | 0.011 m / 0 | 0.070 m / 0 |
| 225:1 | 0.052 m / 0 | 0.052 m / 0 |
| 230:5 | 0.018 m / 0 | 0.096 m / 0 |

在本来就不困难的样本上，硬约束让 ADE 涨 5 到 8 cm，这是约束的正常代价。

### 5.6 polygon 注入消融（`outputs/eval_hard/ablation_no_side.json`）

把约束阶段的 Polygon-FiLM 注入关掉（`GaugeSampler(side_branch=False)`，等价于 gate 恒为 0），Gauge 映射、隐变量单位、端点固定与最终解码全部不变。19 对冻结样本 × 4 种子，2 引导 + 4 约束：

| 臂 | 成功 / 失败 | ADE 均值 | ADE 中位 | 折痕 | 落区 | 撞墙 | 延迟 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 注入开（`baseline_2plus4.json`） | 74 / 2 | 0.412 m | 0.164 m | 0.188 m | 1.00 | 0 | 217 ms |
| 注入关（`ablation_no_side.json`） | 74 / 2 | 0.699 m | 0.494 m | 1.074 m | 1.00 | 2 | 220 ms |

两臂共用同一批 (map, traj, seed)，74 对逐样本比较：73 对变差、1 对变好，ADE 中位差 $+0.326$ m，折痕中位差 $+0.889$ m。落区仍为 100%，说明区域约束由 Gauge 映射而非网络保证；注入负责的是形状，去掉后轨迹在走廊里抖成锯齿（`outputs/ablation_viz/gate_off/maze_250_traj_1.png`，250:1 seed 1 ADE 0.41 m）。同一对样本上纯 DiPPeR 环路（`mode="baseline"`）是 0.018 m，即喂了 Gauge 映射输入却去掉注入，比什么都不做更差。

复现：

```
$env:PYTHONPATH="src"; & "E:\CondaEnvData\envs\GGMPC\python.exe" scripts\eval_hard.py --side-checkpoint outputs\gauge_train_160c_centroid_s0p1\gauge_side_branch.pt --guidance-steps 2 --constrained-steps 4 --device cuda --out outputs\eval_hard --tag baseline_2plus4
$env:PYTHONPATH="src"; & "E:\CondaEnvData\envs\GGMPC\python.exe" scripts\eval_hard.py --side-checkpoint outputs\gauge_train_160c_centroid_s0p1\gauge_side_branch.pt --guidance-steps 2 --constrained-steps 4 --device cuda --out outputs\eval_hard --tag ablation_no_side --no-side
```

## 6 已知限制

- 引导依赖基座网络。官方模型 4% 的样本会穿墙，安全引导层能救回可行性，但救不回精度：难样本最终 ADE 仍在 0.4 m 量级。
- 折痕残余 0.043 m 主要来自逐点区域：相邻 station 只有 0.1 m 间距，而区域中心是局部自由空间的阶跃函数，实测相邻原始区域中心间距中位 0.044 m、87% 小于 0.1 m（maze_200 traj_3），但个别跳变可到 1 m 级。换成单一冻结区域时折痕为 0。
- 区域与墙有亚格级重叠：160 个区域全部与障碍格有交集，中位 0.0007 到 0.0088 m²、最大 0.0323 m²，因为半空间直接落在障碍边界像素上。后果是 `geometry/regions.py` 的 `_is_obstacle_free` 对所有这些区域都返回 False，该检查只在复制区域时使用，所以永远报告“未验证”。是否需要加容差是设计决策，尚未改。
- inside 指标必须对“实际使用的区域”计算。早先版本对缓存里的 GT 区域计算，会在 233:14 上误报 98.75%；改对之后三对都是 100%。
- 切换点保持 20 步。下移到 40 或 20 能再降 ADE 到 0.03 到 0.04 m，但会让约束阶段承担更多结构，未验证。
- 平滑处理对指标无影响，只影响站点分布与路径点数。
- 真实配对表里点数不足 160 的轨迹占 33%，这批数据目前只记录不评估。

## 7 运行

安全引导主链路（单个样本或批量）：

```
$env:PYTHONPATH="src"; & "E:\CondaEnvData\envs\GGMPC\python.exe" scripts\demo_safe_guide_pipeline.py --pairs "233:14,213:58,200:3"
```

`--inflation` 膨胀格数（默认 3，即 0.3 m）、`--stations` 站点数（默认 80）、`--every` 每几个区域画一个（默认 8）、`--draw` 噪声抽样编号、`--out` 输出目录。批量时额外写 `summary.json`。

GT 引导的对照与逐 $t$ 记录：

```
$env:PYTHONPATH="src"; & "E:\CondaEnvData\envs\GGMPC\python.exe" scripts\visualise_sampling.py --map 150 --traj 3 --side-checkpoint outputs\gauge_train_160c_s0p1\gauge_side_branch.pt
```

碰撞审计三件套（基座碰撞、约束管线在碰撞样本上的表现、稳定性）：

```
& "E:\CondaEnvData\envs\GGMPC\python.exe" scripts\audit_baseline_collisions.py
& "E:\CondaEnvData\envs\GGMPC\python.exe" scripts\audit_gauge_on_collisions.py
& "E:\CondaEnvData\envs\GGMPC\python.exe" scripts\audit_collision_stability.py
```

区域与数据集的检查图：

```
& "E:\CondaEnvData\envs\GGMPC\python.exe" scripts\visualise_regions.py --maps 200:3,225:1 --count 6
& "E:\CondaEnvData\envs\GGMPC\python.exe" scripts\visualise_trained_model.py --pairs "213:58,233:14,218:24,200:3,225:1,230:5" --paired-seeds --draw 0
```

## 8 文件地图

| 关注点 | 文件 |
| --- | --- |
| 区域相对隐变量与 $s$ | `src/safety_diffusion/gauge/schedule.py`（`LATENT_NOISE_SCALE`） |
| 训练步构造 | `src/safety_diffusion/training/noise_step.py` |
| 采样器与切换重加噪 | `src/safety_diffusion/training/inference.py` |
| 训练循环 | `src/safety_diffusion/training/train.py`、`scripts/train_gauge.py` |
| side branch 与存档守卫 | `src/safety_diffusion/models/gauge_policy.py` |
| 区域构建 | `src/safety_diffusion/sampling/regions.py`、`sampling/neural_iris_adapter.py`、`geometry/regions.py` |
| Gauge 映射 | `src/safety_diffusion/geometry/halfspaces.py`、`gauge/mapping.py` |
| 安全引导 | `src/safety_diffusion/sampling/safe_guide.py`、`scripts/demo_safe_guide_pipeline.py` |
| 缓存 | `src/safety_diffusion/data/sample_cache.py`、`scripts/build_training_set.py` |
| 审计 | `scripts/audit_*.py`、`outputs/collision_audit/README.md` |
| 训练产物 | `outputs/gauge_train_160c_s0p1/`（两阶段规则口径，规则已移除）、`outputs/gauge_train_160c_centroid_s0p1/`（面积质心口径） |
| 缓存重算中心 | 已移除：`scripts/recentre_cache.py` 随两阶段中心规则一并删除，质心缓存不再单独重算 |
| 可安装包（规划 + 跟踪 + 闭环） | `packages/gauge_planner/`，产物 `gauge_planner-0.2.0-py3-none-any.whl`，逐文件说明见 `packages/gauge_planner/FILES.md` |
| MPCC 控制器 | `src/mpcc/`（`types` / `path` / `solver` / `controller`），发布副本在 `packages/gauge_planner/gauge_planner/mpcc/` |
| 闭环实时模式 | `packages/gauge_planner/gauge_planner/control/`（`bridge` / `replay` / `session`）与 `closed_loop.py`、面板的 `LiveSession` |
| 可视化 | `scripts/visualise_regions.py`、`scripts/visualise_sampling.py`、`scripts/visualise_trained_model.py`、`scripts/diagnose_gauge_snr.py` |

## 9 与 V7 设计文档的差异

- 扩散变量：V7 用物理隐变量 $Z_t$；本方案用区域相对隐变量 $U_t=(Z_t-c)/s$，$s=0.1$。V7 里的公式未改，差异登记在此。
- 区域数量：V7 用 180 个槽位、90 个 station；现实现是 160 个槽位、80 个 station。
- 阶段切换：V7 没有规定切换处如何继承引导结果；本方案按 $\bar\alpha_{t-1}$ 重新加噪。
- 引导来源：V7 假定引导来自上游轨迹；本方案在主链路里插入了 field-guided 安全搜索，使引导可以在穿墙时被修正。
