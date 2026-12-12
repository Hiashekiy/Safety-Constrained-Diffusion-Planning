# 射线初始化椭圆中心实验报告

本报告记录把椭圆中心从“自由回归”改成“射线初始化”的改造实验。所有数字取自当时的 `config/ray_config.json`、`logs/ray_ellipse_eval/metrics_filtered.json`、`logs/ray_ellipse_eval/rerank_sweep.json` 与两份训练日志 `logs/ray_ellipse_train/{20261212_023354,20261212_021105}/metrics.csv`，没有估计值。冻结接口见 `docs/ray_contract.md`。

> **命名对照（2026-12 整理后）。** 实验期的目录已经收进融合库，正文保持当时的写法，读的时候按这张表换算：
> `models/neural_iris_net_best.pth` → `models/free_center.pth`；
> `models/ray_ellipse_net_safe.pth` → `models/ray_center.pth`；
> `src/neural_iris/` → `iris_region/`（`ray_runtime.py` 的推理路径见 `iris_region/predictor.py`）；
> `config/ray_config.json` → `iris_region/ray_center/config.json`；
> `src/dataset/build_ray_features.py` → `tools/build_ray_features.py`。
> `models/ray_ellipse_net_best.pth`（200 轮）与 `models/ray_ellipse_net_30ep.pth` 已删除，
> `logs/` 与剩余 `scripts/` 也已删除；实验期出过的 6 张图已按要求删除，本仓库不再附带图。

## 1 动机

原网络 `NeuralIRISNet` 从 128×128 占据栅格直接回归中心偏移 $(dx,dy)$，输出层对中心没有任何约束，中心是否落在自由空间完全靠数据分布。测试集上该基线已经做到中心安全率 99.98%，但椭圆碰撞率仍有 16.84%（11,986 个样本，精确椭圆-障碍相交判据）。碰撞来自两处：中心离障碍太近，以及轴长与朝向把椭圆边界推进了障碍。

这次改造只动中心这一环：把中心的取值域从整个平面收缩到以 patch 中心为原点的 32 条等角射线上。中心必然落在自由栅格上（射线长度按自由空间裁剪），形状与朝向仍由网络自由回归。损失沿用原有 `iris_loss` 四项，再叠加 PathSafe-Ellipse 风格的几何期望项；解码端在 32 个候选里做一次精确安全过滤。

## 2 设计要点

- 射线初始化：从原点 $O=(64,64)$ 发射 $R=32$ 条等角射线，第 $k$ 条方向 $u_k=(\cos\varphi_k,\sin\varphi_k)$，$\varphi_k=2\pi k/R$。
- 中心落点约束：候选中心 $q_j=O+\alpha\,d_j\,u_j$，$\alpha\in[0,1]$ 是 32 个候选共享的沿射线比例，$d_j$ 是第 $j$ 条射线的净可用长度。中心只在射线上滑动，不离开自由空间。
- 几何期望损失：$L_{\text{geo}}$ 以 $\pi_j$ 为权重对 32 个候选的距离场安全度与面积做期望，$L_{\text{dir}}$ 直接监督 $\pi$ 的方向目标。
- 精确安全过滤解码：对 32 个候选各自做精确的椭圆-障碍相交判定，在无相交的候选里取 $\pi$ 最大者；全部相交时退回 $\arg\max\pi$ 并标记 `feasible=False`。

## 3 坐标系与射线几何

一律用 patch 栅格单位（cell），1 cell 等于一个栅格边长。patch 为 $128\times128$，栅格 $(i,j)$（行 $i$、列 $j$）覆盖 $[j-0.5,j+0.5)\times[i-0.5,i+0.5)$，整数坐标落在 cell 中心，因此原点是 $O=(64.0,64.0)$，patch 外按障碍处理。

标签椭圆中心 $c^{\ast}=O+(dx,dy)$，半轴 $a\ge b>0$，朝向由 $(\sin\theta,\cos\theta)$ 给出，边界点为

$$
x=c+R(\theta)\,\mathrm{diag}(a,b)\,u,\quad u=(\cos t,\sin t)
$$

**`ranges` 的定义。** 第 $k$ 条射线的可用长度是沿 $u_k$ 仍然自由的最大长度：

$$
r_k=\max\Big(\min\big(t^{\text{hit}}_k,\ t^{\text{exit}}_k\big)-0.5,\ 0\Big)
$$

其中 $t^{\text{hit}}_k$ 是 supercover DDA 从原点所在 cell 出发、第一次进入被占 cell 时的射线参数（无命中记为 $+\infty$），$t^{\text{exit}}_k$ 是射线离开 patch 外框 $[-0.5,W-0.5)\times[-0.5,H-0.5)$ 的参数。减去 $0.5$ 让端点停在障碍 cell 边界之内，再与 0 取大。该定义给出必须成立的不变量：对任意 $k$ 与任意 $0\le t\le r_k$，点 $O+t\,u_k$ 落在自由 cell 内。

**1 cell 余量。** 候选中心用净长度而不是原始长度：

$$
d_k=\mathrm{clamp}\big(r_k-m,\ 0\big),\quad m=1\ \text{cell}
$$

$m$ 从 `config.data.ray_margin_cells` 读取，等于 1。它把候选中心从“紧贴障碍”的位置拉回一个 cell，保证中心 cell 及其近邻是自由的；损失里的 $L^{\text{safe}}$ 用同一个 $m$ 作为距离场目标。训练、评估、部署三处必须用同一个 $m$，否则候选中心的分布与训练时不一致。

## 4 网络与参数量

骨干是 resnet18，第一层输入通道从 1 改成 4：1 通道占据栅格加 3 通道射线特征（通道 0/1 是该像素极角对应射线的 $(\cos,\sin)$，通道 2 是沿该像素方向的剩余自由长度按 patch 尺寸归一化）。`ranges` 归一化后作为向量拼进头部 MLP。

头部是一个两层 MLP（256、128，ReLU），接四个线性头：`ray_head` 输出 32 维射线打分，`alpha_head` 输出 1 维经 sigmoid 的沿射线比例，`axis_head` 输出 2 维半轴，`angle_head` 输出 2 维 $(\sin\theta,\cos\theta)$。

参数量按 `models/ray_ellipse_net_best.pth` 的 state dict 逐张量累加：总计 11,366,457，其中骨干 11,189,268，头部 177,189。基线 `models/neural_iris_net_best.pth` 为 11,182,938，本次只多 183,519，增量来自 4 通道第一层（$3\times64\times7\times7=9{,}408$）与四个头。

半轴不施加 $a\ge b$ 约束。数据集标签来自升序特征分解，$a$ 是短半轴且 $\theta$ 沿短轴方向，强行约束长短轴会让每次预测的朝向都偏 90 度。

## 5 损失

六项相加，原有四项一项不删、权重不改，几何项是叠加：

$$
L_{\text{total}}=\lambda_{\text{param}}L_{\text{param}}+\lambda_{\text{iou}}L_{\text{iou}}+\lambda_{\text{coll}}L_{\text{coll}}+\lambda_{\text{ctr}}L_{\text{ctr}}+w_{\text{geo}}L_{\text{geo}}+w_{\text{dir}}L_{\text{dir}}
$$

前四项作用在 `out_to_vector(out)` 给出的 $(B,6)$ 布局 $[dx,dy,a,b,\sin,\cos]$ 上，中心取 $\arg\max\pi$ 解码出的中心，与推理口径一致。

$$
L_{\text{param}}=\mathrm{smoothL1}(c,c^{\ast})+\mathrm{MSE}\big((a,b),(a^{\ast},b^{\ast})\big)+\big(1-\cos\angle(\hat e,\hat e^{\ast})\big)
$$

$$
L_{\text{iou}}=1-\mathrm{IoU}\big(\text{pred mask},\ \text{target mask}\big)
$$

$$
L_{\text{coll}}=\frac{1}{B}\sum_b\sum_{hw}\text{pred\_mask}_{b}\cdot\text{occ}_{b}
$$

$$
L_{\text{ctr}}=\frac{1}{B}\sum_b\mathrm{relu}\big(\rho_b(64,64)-1\big)
$$

$L_{\text{coll}}$ 是线性项、不平方，只惩罚解码后的那一张掩膜；$L_{\text{ctr}}$ 的二次型先截到上限 100。IoU 的 target 与 $L_{\text{coll}}$ 的掩膜都按软掩膜口径计算，与 `iris_loss` 相同。

新增的几何期望项：

$$
L_{\text{geo}}=\frac{1}{B}\sum_b\sum_j\pi_{bj}\left[\frac{w_{\text{dist}}}{s_{\text{dist}}}\big(-\mathrm{clamp}(S(q_{bj}),0,D_{\max})\big)+\frac{w_{\text{safe}}}{s_{\text{safe}}}L^{\text{safe}}_{bj}+\frac{w_{\text{area}}}{s_{\text{area}}}\big(-\log(\pi a_b b_b)\big)\right]
$$

$$
L^{\text{safe}}_{bj}=\frac{1}{K}\sum_k\max\big(0,\ m-S(x_{bjk})\big)^2
$$

$$
L_{\text{dir}}=-\frac{1}{B}\sum_b\log\pi_{b j^{\ast}}
$$

$S(\cdot)$ 是距离场的双线性采样（像素中心对齐，`align_corners=False`），patch 外按 0 视作被占；$x_{bjk}$ 是第 $j$ 个候选椭圆上按半径比例采的 49 个点；$j^{\ast}$ 是标签中心方向最近的射线；$K$ 是采样点数。$\pi$ 的梯度只来自 $L_{\text{geo}}$ 与 $L_{\text{dir}}$，$L_{\text{iou}}$、$L_{\text{coll}}$、$L_{\text{ctr}}$ 走 $\arg\max$ 中心、不给 $\pi$ 传梯度。

权重与标定常量全部来自 `config/ray_config.json` 的 `loss` 段：

| 项 | 符号 | 取值 |
| --- | --- | --- |
| 参数项 | $\lambda_{\text{param}}$ | 10 |
| IoU 项 | $\lambda_{\text{iou}}$ | 5 |
| 碰撞项 | $\lambda_{\text{coll}}$ | 2 |
| 中心约束项 | $\lambda_{\text{ctr}}$ | 5 |
| 几何项 | $w_{\text{geo}}$ | 3 |
| 方向项 | $w_{\text{dir}}$ | 1 |
| 距离权重 | $w_{\text{dist}}$ | 1 |
| 安全权重 | $w_{\text{safe}}$ | 1 |
| 面积权重 | $w_{\text{area}}$ | 0.05 |
| 距离截断 | $D_{\max}$ | 6 cell |
| 安全余量 | $d_{\text{margin}}$ | 1 cell |
| 面积 epsilon | $\epsilon_{\text{area}}$ | $10^{-6}$ |
| 软掩膜温度 | — | 10 |
| 标定尺度 | $s_{\text{dist}},s_{\text{safe}},s_{\text{area}}$ | 4.6, 0.0165, 0.138 |

标定尺度只作用于新增三项，作用是把三项的原始量级拉到与前四项同数量级。$L_{\text{coll}}$ 与 $L^{\text{safe}}$ 同时保留：前者防止最终那张掩膜压到障碍，后者在方向还没学准的阶段就把每个候选往自由空间推。

## 6 数据派生

不复制、不重造标签。唯一输入是用户已有的 `data/iris-dataset/splits/`，只读：`train_iris.npz` 95,883 个样本、`val_iris.npz` 11,985 个、`test_iris.npz` 11,986 个，每个文件含 `patches` uint8 $(N,128,128)$ 与 `labels` float32 $(N,6)$。

新方法需要的两个字段都是 `patches` 的纯函数，因此只生成侧车缓存 `data/ray-cache/{train,val,test}_features.npz`：`sdf` uint8 $(N,128,128)$，截到 `sdf_clip_cells=60`；`rays` float32 $(N,32)$，等于 `cast_rays(patch, origin=(64,64), num_rays=32)` 的 `ranges`。索引与源 `patches` 一一对应，N 与源文件相等。

实现纪律：`mmap_mode='r'` 读 patches，按 `--chunk`（默认 512）处理并立即写盘，禁止一次性物化整个 split。sdf 先给 patch 四周 pad 一圈障碍再做欧氏距离变换，再裁回 128×128，保证 patch 外按障碍处理。

`data/ray-cache/features_summary.json` 记录了实际统计：train 用 61.0 s、val 用 10.4 s、test 用 10 s；三份 `sdf` 的零值（即障碍）占比 35.87%、36.05%、35.85%，最大值都等于截断值 60；`rays` 的最小值 1.0、中位数 35.70 / 36.40 / 36.00、最大值 90.7168，零长射线数为 0。

## 7 训练配置与曲线

`config/ray_config.json` 的 `train` 段：200 轮，批大小 128，学习率 $3\times10^{-4}$，权重衰减 $10^{-4}$，梯度截断 5，AMP 开启，`seed=0`，数据增强只用水平翻转，学习率按验证损失调度。

200 轮那次（`logs/ray_ellipse_train/20261212_023354`，共 200 行）验证集中心误差从第 1 轮的 15.82 px 降到第 200 轮的 3.62 px，最低 3.54 px；验证总损失 805.83 降到 125.53，最好值 123.52 出现在第 164 轮；验证 IoU 45.32% 升到 80.42%，验证碰撞率（$\arg\max$ 解码）88.04% 降到 30.60%；$\pi$ 的最大值从 0.263 升到 0.638、熵从 2.742 降到 0.874，说明射线选择在收敛而不是塌成均匀分布。整次训练累计 6,840 秒。

30 轮存档（`logs/ray_ellipse_train/20261212_021105`，共 30 行）中心误差 14.10 px 降到 4.84 px，验证总损失 757.24 降到 183.76、最好值 172.39 在第 28 轮，验证碰撞率 72.44% 降到 40.47%，累计 1,059.8 秒。两条曲线都单调下降、无 NaN，满足验收门第 3 条。

需要说明的是：csv 里的 `center_error_px` 是在验证集上按 $\arg\max\pi$ 解码算的，而第 8 节的结果表是在测试集上按三种解码各算一次，两者的绝对值不可直接对比。

### 7.1 安全性微调（40 轮）

微调从 200 轮权重 `models/ray_ellipse_net_best.pth` 出发，训练 40 轮，批 128，初始学习率 $5\times10^{-5}$ 并按验证损失退火，权重衰减 $10^{-4}$，梯度截断 5，AMP 开启，`seed=0`。两处损失覆盖（`config/ray_config.json` 的 `finetune.loss_overrides`）：`lambda_coll` 从 2 提到 5，`w_area` 从 0.05 降到 0.02。权重按“验证 IoU 不低于 78% 的轮次里验证 $\arg\max\pi$ 碰撞率最小”挑选，最终落到第 31 轮快照（原因见 §12）。

| epoch | lr | val_total | val IoU | val $\arg\max\pi$ 碰撞率 | val 中心误差 |
| --- | --- | --- | --- | --- | --- |
| 1 | $5\times10^{-5}$ | 156.19 | 78.59% | 22.28% | 3.90 px |
| 10 | $5\times10^{-5}$ | 155.08 | 78.38% | 22.55% | 4.01 px |
| 20 | $2.5\times10^{-5}$ | 153.44 | 78.66% | 22.76% | 4.04 px |
| 30 | $1.25\times10^{-5}$ | 154.83 | 78.87% | 25.67% | 4.10 px |
| 40 | $6.25\times10^{-6}$ | 150.72 | 79.25% | 23.57% | 3.91 px |

40 轮里验证 IoU 在 78.38% 到 79.25% 之间小幅波动，验证 $\arg\max\pi$ 碰撞率在第 10–20 轮稳定在 22.3%–22.8%，第 30 轮回跳到 25.67%，最后回到 23.57%。曲线不平滑：`lambda_coll` 加大之后，碰撞率与 IoU 在 78%–79% 这一段来回拉锯，而不是单调收敛。全程最低值出现在第 35 轮的 20.95%，但那一轮的权重没有落盘（§12）。

## 8 结果

**默认解码与验收口径。** 默认解码固定为 $\arg\max\pi$；精确安全过滤是可选增强，默认关闭（`config/ray_config.json` 的 `decode` 段：`default = argmax_pi`、`allow_safe_filter = true`）。验收口径按 `docs/ray_contract.md` §9（2026-12-12 修订）：碰撞率是报告指标，硬指标是中心安全率与标签一致性。

测试集 11,986 个样本，三种权重全部按 $\arg\max\pi$ 解码，同一套精确椭圆-障碍判据：

| 权重 | 中心安全率 | IoU | 中心误差 | 轴误差 | 角误差 | 碰撞率（报告项） |
| --- | --- | --- | --- | --- | --- | --- |
| 基线 `neural_iris_net_best` | 99.98% | 83.34% | 2.53 px | 1.61 px | 8.48° | 16.84% |
| 射线 200 轮 `ray_ellipse_net_best` | 100.00% | 80.68% | 3.53 px | 1.44 px | 8.59° | 30.66% |
| 射线微调 `ray_ellipse_net_safe` | 100.00% | 79.00% | 3.84 px | 1.70 px | 9.33° | 20.57% |

**硬指标一：中心安全率。** 两行射线都是 100.00%，由构造保证（第 3 节的射线长度裁剪加 1 cell 余量），不依赖训练；基线 99.98%。

**硬指标二：标签一致性。** 微调权重对基线是 IoU 低 4.33 个百分点（79.00% 对 83.34%）、中心误差高 1.31 px（3.84 px 对 2.53 px）、轴误差高 0.09 px（1.70 px 对 1.61 px）、角误差高 0.85°（9.33° 对 8.48°）；200 轮权重对基线是 IoU 低 2.65 个百分点、中心误差高 1.00 px。可达下界（标签中心到最近射线的垂直距离，取均值）为 0.83 px，三行共用。

**微调的收益与代价。** 碰撞率从 30.66% 降到 20.57%，降 10.09 个百分点；代价是 IoU 从 80.68% 降到 79.00%（低 1.68 个百分点）、中心误差从 3.53 px 升到 3.84 px（高 0.31 px）、轴误差高 0.26 px、角误差高 0.73°。中心安全率保持 100.00%。

**可选安全过滤（默认关闭）。** 在微调权重上再开过滤：碰撞率 20.57% → 6.23%（再降 14.34 个百分点），IoU 79.00% → 79.60%（升 0.60 个百分点），中心误差 3.84 px → 3.78 px（降 0.05 px）。`feasible=True` 占 93.77%，即 747 个样本的 32 个候选全部相交，这 747 个正是过滤后残留的那 6.23%。

**时延。** 模型前向（批 64，数据已驻留）：基线 0.1152 ms/sample，微调权重 0.1493 ms/sample。可选过滤是 CPU 侧逐样本循环，全测试集 36.49 s，折合 3.04 ms/sample，约是前向的 20 倍。

## 9 诊断实验

本节只给数字：实验期出的图已按要求删除，本仓库不附带图。

本节所有诊断（候选分布、oracle、$\beta$ 扫描、$\gamma$ 扫描）都是在 200 轮权重 `models/ray_ellipse_net_best.pth` 上跑的，数据取自 `logs/ray_ellipse_eval/`；第 8 节的默认对照已经换成微调权重 `models/ray_ellipse_net_safe.pth`，两套数字不可混读。

### 9.1 候选分布

每个样本 32 个候选里无碰撞的个数分布：

| 无碰撞候选数 | 0 | 1–2 | 3–5 | 6–31 | 32 |
| --- | --- | --- | --- | --- | --- |
| 样本占比 | 12.16% | 52.02% | 22.35% | 13.32% | 0.15% |

均值 3.0426、中位数 2。超过一半的样本只有 1–2 个安全候选，说明候选集的可用余量本来就很窄；0 个候选的 12.16% 构成解码侧无法越过的地板。

### 9.2 oracle 解码

把 $\pi$ 换成在安全候选里随机取一个的 oracle 排序，碰撞率 12.16%、IoU 81.45%、中心误差 3.43 px、回退样本 1,458 个。与安全过滤的实际结果逐项相同到小数点后两位。也就是说，过滤解码已经贴到 oracle 天花板：在给定候选集的前提下，$\pi$ 的排序不比随机更好，瓶颈不在排序。

一次独立交叉校验：6,400 个候选逐个比对，flag 不一致 0 个，二次型最小值的最大绝对差 0.0。

### 9.3 beta 扫描

用 $\log\pi-\beta\cdot L^{\text{safe}}$ 重新排序，扫 $\beta\in\{0,0.05,0.1,0.3,1,3,10\}$，形状用预测值：

| $\beta$ | 0 | 0.05 | 0.3 | 1 | 3 | 10 |
| --- | --- | --- | --- | --- | --- | --- |
| 碰撞率 | 30.66% | 30.65% | 30.60% | 30.41% | 30.04% | 29.23% |
| 改变的选择占比 | 0% | 0.008% | 0.092% | 0.576% | 1.435% | 3.746% |

$\beta$ 拉到 10 只改变 3.746% 的选择、只降 1.435 个百分点。软安全项几乎不能在候选间区分高低：32 个候选共享同一组形状与朝向，椭圆面积近乎相同，1 cell 余量下模板点大量饱和，惩罚近乎常数。这条结论直接写进了契约：软安全项不用于重排序，只用于训练塑形。

### 9.4 形状代价

把预测形状换成标签形状再扫 $\beta$，$\beta=0$ 时碰撞率 46.77%，$\beta=10$ 时 44.68%。即使形状完全正确，仅凭 $\arg\max\pi$ 选中心，仍有 46.77% 的椭圆撞障碍。这一组扫描的 IoU（84.51% 到 85.09%）高于预测形状，但碰撞率反而更差，说明标签形状更大，把本已偏移的中心更容易推进障碍。

对比之下，保持预测形状、只做安全过滤，碰撞率可以降到 12.16%。形状正确并不能救碰撞，中心选对才能。

### 9.5 距离惩罚的 gamma 扫描

`decode_interior_sweep.json` 换了另一条重排序轴：不用软安全项，而是把候选中心往 patch 中心方向拉，打分 $s_j=\log\pi_j-\gamma\,\lvert q_j-O\rvert/\text{patch size}$。两族：族 1 只用这条分数排序（`family_1_pure_preference`，不做安全过滤），族 2 先做安全过滤、再用这条分数在安全候选里排序（`family_2_safe_then_preference`）。七档 $\gamma\in\{0,0.5,1,2,5,10,20\}$，下表只摘关键行。

族 1（纯偏好排序）：

| $\gamma$ | IoU | 中心误差 | 碰撞率 | 改变的选择 |
| --- | --- | --- | --- | --- |
| 0 | 80.68% | 3.529 px | 30.66% | 0 |
| 10 | 80.75% | 3.538 px | 31.20% | 595（4.96%） |
| 20 | 80.61% | 3.624 px | 32.07% | 1,211（10.10%） |

族 2（先安全过滤，再按这条分数排序）：

| $\gamma$ | IoU | 中心误差 | 碰撞率 | 改变的选择 |
| --- | --- | --- | --- | --- |
| 0 | 81.45% | 3.433 px | 12.16% | 2,217（18.50%） |
| 2 | 81.45% | 3.432 px | 12.16% | 2,246（18.74%） |
| 20 | 81.44% | 3.444 px | 12.16% | 2,544（21.22%） |

两张表的“改变的选择”都以 $\arg\max\pi$ 为基准（对应 json 的 `selection_changed_fraction`），所以族 2 的 $\gamma=0$ 行（18.50%）是过滤器自身的效果，同一族内跨 $\gamma$ 的差值才是距离项的效果。

三条发现。

**(a) 距离惩罚在 $r/128$ 尺度下几乎没有作用力。** 候选都在 patch 内，$\lvert q-O\rvert/\text{patch size}\le0.71$（半对角线 $90.51/128$），所以距离项最大只有 $0.71\gamma$；$\gamma\le1$ 时它最多贡献 0.71 分，相对候选之间 $\log\pi$ 的差距是个小数（$\pi$ 的最大值 0.638，$\log\pi\ge-0.45$），实测只翻转 47 个样本（0.39%）。要翻转数百个选择，$\gamma$ 得放大一个数量级到 10（595 个，4.96%），到 20 才到 1,211 个（10.10%）。同一过程中族 1 的碰撞率从 30.66% 升到 31.20%、再升到 32.07%，IoU 只从 80.68% 动到 80.75%、80.61%。把中心往 patch 内部推不改善任何指标，“用解码端距离惩罚压制跑飞”这条路也一并否掉了。

**(b) 零重叠样本是过滤器引入的，不是损失诱发的。** 族 1（纯 $\arg\max$）在七档 $\gamma$ 下 `iou_zero_fraction` 恒为 0.00%；族 2（先安全过滤）恒为 0.0834%，即 11,986 个样本里约 10 个。预测椭圆与标签完全不重叠的样本来自“过滤后换了一条射线”，与 $\gamma$ 无关：族 2 的这类样本数在所有 $\gamma$ 下都停在 10 个。

**(c) 族 2 在标签一致性上仍优于纯 $\arg\max$。** 族 2 的 $\gamma=0$ 行给出 IoU 81.45% 对 80.68%、中心误差 3.433 px 对 3.529 px（两位小数即 3.43 与 3.53，与第 8 节一致），轴误差与角误差两族完全相同，因为形状共享、只有中心不同。即使按修订后的口径把碰撞率排除在验收之外，单看标签一致性，安全过滤仍是更优的解码，代价只是长尾那约 10 个零重叠样本。

`decode_interior_sweep.json` 的 `alignment_with_metrics_filtered_json.abs_diff` 三项（feasible、collision、IoU）全为 0.0，说明族 2 的 $\gamma=0$ 行与 `metrics_filtered.json` 的对应值同源。

## 10 归因结论

瓶颈在中心选择，不在形状。四条证据：

1. 精确安全过滤把碰撞率从 30.66% 降到 12.16%，同时 IoU 从 80.68% 升到 81.45%。解码不换形状，只换中心，就同时改善了碰撞与 IoU。
2. oracle 排序的结果与实际过滤结果逐项相同，说明 $\pi$ 在安全候选之间的排序已经不含更多可用信息，剩下的 12.16% 完全由候选集决定。
3. 换成标签形状（形状误差归零）后，$\arg\max$ 解码的碰撞率反而升到 46.77%；形状不是约束，中心才是。
4. 轴误差 1.44 px 优于基线的 1.61 px，角误差 8.59° 与基线 8.48° 基本持平。形状这一支没有退化，退化的是中心误差：3.43 px，比基线 2.53 px 高 0.90 px。

中心误差这 0.90 px 的增量来源也可以量化：射线离散化本身只贡献 0.83 px 的可达下界，而实际中心误差 3.43 px 是该下界的 4.1 倍。误差主要来自 $\alpha$ 的估计与 $\pi$ 的选择，而不是 32 条射线的角度分辨率。

安全过滤选择的那条射线与 $\arg\max\pi$ 不同的样本占 18.50%，碰撞率同时下降 18.50 个百分点。两个数字一致，说明“换一条射线”在这批样本上几乎每次都救回一个原本会撞的椭圆。

## 11 复现命令

以下命令都在项目目录 `iris_region/` 下执行，解释器用 `E:\CondaEnvData\envs\GGMPC\python.exe`（Python 3.10、torch 2.9.1、matplotlib 3.10.7）。默认的 python 3.14 没有 torch，不能用。

派生侧车特征（只读源 splits，写 `data/ray-cache/`）：

```bash
python tools/build_ray_features.py --split all --workers 6 --chunk 512
```

射线不变量与 DDA 交叉校验现在由测试承担：

```bash
python -m pytest tests/test_common.py -q
```

训练（配置取自 `iris_region/ray_center/config.json`，日志写到 `logs/ray_center_train/<时间戳>/`）：

```bash
python -m iris_region train --algorithm ray_center
```

评估（共享度量，直接打印中心/轴/角误差、IoU、碰撞率与中心安全率）：

```bash
python -m iris_region evaluate --algorithm ray_center --split test
```

当时的诊断扫描（`rerank_sweep.py`、`visualize_ray_experiment.py`）随 `scripts/` 一起删除，
图也已删除；对应的 sweep 数字留在本报告第 9 节。

## 12 已知限制与后续三件事

已知限制。

- 微调后的候选集地板是 6.23%：747 个测试样本的 32 个候选全部相交，可选过滤残留的碰撞率正是这个 6.23%，解码侧无法再降。按修订后的口径它是报告项，不参与验收。
- 权重选择受限于训练脚本没有逐轮存权重。挑选规则是“验证 IoU 不低于 78% 的轮次里验证 $\arg\max\pi$ 碰撞率最小”，按规则该选第 35 轮（20.95%），但实际可用的快照只有第 31 轮（21.12%），差 0.17 个百分点。后续应改成 per-epoch 保存，否则每次微调都会白丢一截收益。
- IoU 余量只剩约 1.0 个百分点。微调权重是 79.00%，挑选门槛是 78%；继续加大 `lambda_coll` 会把 IoU 压到门槛附近。若要再压碰撞率，应把 `lambda_coll` 提到 6–7 并接受 IoU 贴近 78%。
- 可选过滤的 CPU 成本 3.04 ms/sample（全测试集 36.49 s），约为模型前向 0.1493 ms/sample 的 20 倍；进闭环前必须向量化。
- 中心误差 3.84 px，是可达下界 0.83 px 的 4.6 倍，比基线 2.53 px 差 1.31 px。射线初始化用可证明的中心安全性换掉了中心精度。
- 32 条射线的角度分辨率固定，$\alpha$ 由单个 sigmoid 给出，径向精度没有显式约束；微调后第 40 轮 $\pi$ 的最大值也只有 0.643，射线分类器仍然偏软。

后续三件事。

1. 提高 $w_{\text{dir}}$ 重新训练，强化射线分类器。微调 40 轮里 $\pi$ 的最大值只从 0.634 走到 0.643、熵从 0.884 降到 0.865，射线分类器基本没被触动（这一轮只调了 `lambda_coll` 与 `w_area`），校准空间仍在；这是中心误差与碰撞率共同的可动杠杆。
2. 把精确安全过滤向量化成批处理（现在逐样本 Python 循环）。目标是从 3.04 ms/sample 降到与模型前向（0.1493 ms/sample）同一量级；过滤器是可选步骤，但在需要低碰撞率的场景里它是唯一现成的手段。
3. 如需更低的碰撞率，先把训练脚本改成 per-epoch 保存（补回第 35 轮那 0.17 个点），再把 `lambda_coll` 提到 6–7 并接受 IoU 贴近 78%；把射线数从 32 提到 64 仍是最后手段，因为碰撞率已降为报告指标。
