# 射线初始化椭圆实验：冻结接口契约

> 本文件成文于目录改名之前：文中出现的 `Neural-IRIS/` 指当时的项目目录，该目录现已改名为
> `iris_region/`，正文按当时原貌保留，不再逐处改写。

本文件是这次改造实验的接口契约，由 Lead 冻结。任一实现子任务只能按这里的签名与语义实现，不得改动签名。改动签名要先回到 Lead。

## 1 目标与边界

现有的 `NeuralIRISNet` 直接从 128×128 占据栅格回归椭圆中心偏移 $(dx,dy)$，中心是否落在自由空间没有任何保证。这次改成：**以地图中心（当前数据集里就是 patch 中心）为原点发射 $R$ 条等角间隔射线，椭圆中心只允许落在射线上**，因此中心必然位于自由栅格上。

- 参考 `PathSafe-Ellipse/` 的射线建模方式与几何期望损失，但**不搬它的网络结构**（两个 ResUNet + 注意力 + 路径级链式损失），本次只预测单个椭圆且仍有标签。
- 当时只在 `Neural-IRIS/` 内改动，`third_party/Neural-IRIS`、`packages/gauge_planner/_vendor`、`src/safety_diffusion/sampling/neural_iris_adapter.py` 一律不动。这棵参照树已在 2026-12 删除，本节作为历史契约保留；现有 `NeuralIRISNet`、`src/neural_iris/model.py`、`geometry.py`、`runtime.py`、`safe_region.py` 的既有函数签名与行为保持原样，新能力只允许新增模块。

## 2 坐标与单位

- 一律用 patch 栅格单位（cell），1 cell = 1 个栅格边长；不引入米制换算。
- 列索引是 $x$，行索引是 $y$；栅格 $(i,j)$（行 $i$、列 $j$）的中心坐标是 $(x,y)=(j,i)$，即整数坐标落在 cell 中心。
- patch 尺寸 $128\times128$，原点 $O=(64.0,64.0)$。patch 外一律视为障碍。
- 标签椭圆：中心 $c^{\ast}=O+(dx,dy)$，半轴 $a\ge b>0$，旋转角 $\theta$ 由 $(\sin\theta,\cos\theta)$ 给出。椭圆边界点 $x=c+R(\theta)\,\mathrm{diag}(a,b)\,u$，$u$ 是单位圆上的点。
- 候选中心：$q_j=O+\alpha\,d_j\,u_j$，其中 $u_j$ 是第 $j$ 条射线的单位方向，$d_j$ 是该射线可用的净长度（见 §4），$\alpha\in[0,1]$ 是所有候选共享的沿射线比例。

## 3 `src/neural_iris/rays.py`（numpy，无 torch）

```python
def cast_rays(occupancy, origin=(64.0, 64.0), num_rays=32, angle_offset=0.0):
    """-> (dirs (R,2) float64, ranges (R,) float64)"""
```

- `dirs[k] = (cos phi_k, sin phi_k)`，`phi_k = angle_offset + 2*pi*k/num_rays`。
- `ranges[k]` 是沿射线方向仍然自由的最大长度，单位 cell。取 `min(t_hit, t_exit) - 0.5`，再与 0 取大：
  - `t_hit`：supercover DDA 从原点 cell 出发，第一次进入 `occupancy > 0` 的 cell 时的射线参数；
  - `t_exit`：射线离开 patch 外框 $[-0.5, W-0.5)\times[-0.5, H-0.5)$ 时的参数；
  - 无命中时 `t_hit = +inf`。
- 不变量（必须写测试）：对任意 $k$ 与任意 $0\le t\le ranges[k]$，点 $O+t\,u_k$ 落在 `occupancy == 0` 的 cell 内。
- DDA 的语义与 `PathSafe-Ellipse/ellipsenet/geometry/exact.py::supercover_ray_cast` 完全一致（cell 覆盖 $[i-0.5,i+0.5)$，整数坐标是 cell 中心，返回进入被占 cell 的参数，角点对角线情况检查两个正交邻格）。实现可独立重写，但**必须在测试里与该函数逐条对齐**。

## 4 `src/neural_iris/ray_geometry.py`（torch）

```python
def d_eff_from_ranges(ranges, ray_margin_cells):
    """(B,R) [cell] -> (B,R) 净可用长度 clamp(ranges - margin, min=0)。"""

def cand_centers(alpha, d_eff, dirs, origin):
    """alpha (B,), d_eff (B,R), dirs (B,R,2), origin (2, 或 (B,2)) -> (B,R,2)。"""

def ray_feature_map(dirs, ranges, grid_x, grid_y):
    """dirs (B,R,2), ranges (B,R) cell, grid_x/grid_y (B,H,W) 像素坐标 -> (B,3,H,W)。
    通道 0/1：该像素极角对应射线的 (cos, sin)；通道 2：(沿该像素自己方向的可用长度 - 像素到原点距离) / patch_size，
    clip 到 [0,1]。像素半径 < 1e-6 时三通道填 0。沿角度的插值必须是周期线性的（首尾相接）。"""

def direction_target(label_center, dirs, d_eff, origin):
    """label_center (B,2) -> (j_star (B,) long, alpha_star (B,))。
    j_star 取垂直偏差最小的射线（偏差相同时取投影更大的），alpha_star = clamp(投影/d_eff, 0, 1)。"""

def ellipse_template_points(center, a, b, theta, template):
    """center (B,R,2), a/b/theta (B,), template (K,2) -> (B,R,K,2)。"""

def ellipse_soft_mask(center, a, b, theta, grid_x, grid_y, temperature):
    """center (B,2) -> (B,H,W)，与 geometry.render_soft_ellipse_mask 同口径（sigmoid(temperature*(1-rho))）。"""

def sample_scalar(field, points):
    """field (B,1,H,W) -> points (B,...,2) -> (B,...)，像素中心对齐的双线性采样，align_corners=False。"""
```

`sample_scalar` 与 `ray_feature_map` 的像素中心对齐约定必须与 `sample_scalar`（即 `grid_sample`,`align_corners=False`）一致，训练与推理共用同一实现。

## 5 `src/neural_iris/ray_model.py`

```python
class RayEllipseNet(torch.nn.Module):
    def __init__(self, num_rays=32, patch_size=128): ...
    def forward(self, occupancy, ray_feats, ranges):
        """occupancy (B,1,H,W) float, ray_feats (B,3,H,W) float, ranges (B,R) float [cell]
        -> dict"""
```

返回 dict 的直接键（形状按 $B$ 批次）：

| 键 | 形状 | 语义 |
| --- | --- | --- |
| `logits` | (B,R) | 射线选择打分 |
| `pi` | (B,R) | `softmax(logits)` |
| `alpha` | (B,) | 沿射线比例，`sigmoid` 输出，$\in[0,1]$ |
| `a`, `b` | (B,) | 半轴，两者都严格为正（cell）。**不施加 `a >= b`**：数据集标签来自升序特征分解，`a` 是短半轴且 `theta` 沿短轴，强行约束长轴会让每次预测都偏离标签朝向 90 度 |
| `theta` | (B,) | 旋转角，弧度 |
| `dirs`, `ranges`, `d_eff` | (B,R,2), (B,R), (B,R) | 透传 + 净长度 |
| `cand` | (B,R,2) | 候选中心 $q_j$ |
| `center` | (B,2) | 推理用中心，取 `argmax(pi)` 对应候选，**绝不取期望平均** |
| `index` | (B,) long | 选中的射线编号 |
| `sin`, `cos` | (B,) | $\sin\theta,\cos\theta$ |

### 5.1 解码规则（安全过滤为可选，非验收门槛）

训练用的 `center`（argmax(pi)）只是损失项的口径。**部署与评估用下面这条规则**，因为离线诊断证明它严格占优（见 §9）：

1. 对 32 个候选各自用**精确**判据判断其椭圆是否与障碍 cell 相交（不放宽、不采样）；
2. 在无相交的候选集合里取 `pi` 最大者；
3. 若 32 个候选全部相交，退化为 `argmax(pi)`，并把该样本标记 `feasible = False`。

实测（test 全量 11,986）：`argmax(pi)` 碰撞率 30.66% → 安全过滤后 12.16%，IoU 80.68 → 81.45，中心误差 3.529 → 3.432 px。12.16% 是"32 个候选里一个安全成员都没有"的样本占比，属于训练侧地板，解码侧无法再降。

注意软安全项 $	ilde L^{	ext{safe}}$ **不能**用来重排序：共享形状下 32 个候选的椭圆面积几乎相同，1 cell 余量下模板点大量饱和，惩罚在候选间近乎恒定，$eta$ 加到 10 只改变 3.75% 的选择、只降 1.43 个点。

- 骨干用 resnet18，输入通道改成 4（1 通道占据栅格 + 3 通道射线特征）。`ranges` 归一化（除以 patch 尺寸）后作为向量拼进头部 MLP。
- `geometry.parse_neural_iris_output` 的入参布局是 `[dx,dy,a,b,sin,cos]`，新模型额外提供 `as_vector()` 或用独立函数把 dict 转成该布局，方便复用 `geometry.get_ellipse_points`、`render_soft_ellipse_mask`。

## 6 `src/neural_iris/ray_loss.py`

```python
class RayEllipseLoss(torch.nn.Module):
    def __init__(self, cfg): ...            # cfg 是 ray_config.json 的 "loss" 段
    def forward(self, out, batch):          # -> (total Tensor, logs dict[str, float])
```

`batch` 键：`occ` (B,1,H,W) float、`sdf` (B,1,H,W) float（单位 cell，被占 cell 为 0，自由 cell 为到最近被占 cell 中心的距离）、`labels` (B,6)、`grid_x`/`grid_y` (B,H,W)。

### 6.1 总损失：原有四项一项不删，几何项是叠加

$$
L_{\text{total}}=\lambda_{\text{param}}L_{\text{param}}+\lambda_{\text{iou}}L_{\text{iou}}+\lambda_{\text{coll}}L_{\text{coll}}+\lambda_{\text{ctr}}L_{\text{ctr}}+w_{\text{geo}}L_{\text{geo}}+w_{\text{dir}}L_{\text{dir}}
$$

前四项**逐字沿用** `Neural-IRIS/scripts/train/train_neural_iris.py::iris_loss` 的实现与默认权重（`lambda_param=10`、`lambda_iou=5`、`lambda_coll=2`、`lambda_center_constraint=5`）。它们作用在 `out_to_vector(out)` 给出的 `(B,6)` 布局 `[dx,dy,a,b,sin,cos]` 上，中心取 argmax 射线解码出的中心，与推理口径一致。

| 项 | 定义（与 iris_loss 相同） |
| --- | --- |
| $L_{\text{param}}$ | $\mathrm{smoothL1}(c,c^{\ast})+\mathrm{MSE}((a,b),(a^{\ast},b^{\ast}))+\big(1-\cos\angle(\hat e,\hat e^{\ast})\big)$ |
| $L_{\text{iou}}$ | $1-\mathrm{IoU}\big(\texttt{render\_soft\_ellipse\_mask}(\text{pred},grid_x,grid_y,128),\ \text{target mask}\big)$，target detach |
| $L_{\text{coll}}$ | $\frac{1}{B}\sum_b\sum_{hw}\text{pred\_mask}_{b}\cdot\text{occ}_{b}$，线性，不平方 |
| $L_{\text{ctr}}$ | $\frac{1}{B}\sum_b\mathrm{relu}\big(\rho_b(64,64)-1\big)$，$\rho$ 的二次型先 clamp 到上限 100 |

### 6.2 新增两项

$$
L_{\text{geo}}=\frac{1}{B}\sum_b\sum_j\pi_{bj}\Big(\frac{w_{\text{dist}}}{s_{\text{dist}}}\big(-\mathrm{clamp}(S(q_{bj}),0,D_{\max})\big)+\frac{w_{\text{safe}}}{s_{\text{safe}}}L^{\text{safe}}_{bj}+\frac{w_{\text{area}}}{s_{\text{area}}}\big(-\log(\pi a_b b_b)\big)\Big)
$$

$$
L_{\text{dir}}=-\frac{1}{B}\sum_b\log\pi_{b j^{\ast}}
$$

- $S(\cdot)$ 由 `sample_scalar` 双线性采样 `sdf`，patch 外按 0（视作被占）。
- $L^{\text{safe}}_{bj}=\frac{1}{K}\sum_k\max(0,\,m-S(x_{bjk}))^2$，$x_{bjk}$ 是 `ellipse_template_points` 采的椭圆内/边界点，$m$ 取 `d_margin_cells`。
- $j^{\ast}$ 来自 `direction_target`。
- $L_{\text{geo}}$ 与 $L_{\text{dir}}$ 都以 $\pi$ 加权或直接读 $\pi$，因此 $\pi$ 的梯度来自这两项；$L_{\text{iou}}$、$L_{\text{coll}}$、$L_{\text{ctr}}$ 用 argmax 中心，不给 $\pi$ 传梯度（与推理一致）。$\alpha$、$(a,b)$、$\theta$ 四项都收梯度。

### 6.3 安全为什么有两处

- $L_{\text{coll}}$ 是原有的像素级碰撞项，作用在**解码后的那一张**预测掩膜上，线性、不平方，只惩罚选中的椭圆。
- $L^{\text{safe}}_{bj}$ 是新增的距离场安全项，作用在**每一条射线候选**的椭圆采样点上，可微且带 1 cell 余量，因此在方向还没学准的阶段就能把每个候选往自由空间里推。

两者同时保留，前者防止最终结果压到障碍上，后者塑形候选空间。

### 6.4 量纲与标定

`scales` 只作用于新增的几何项（原有四项有它们自己的 $\lambda$，不再缩放）。实现时必须先在真实训练批上测出 $\mathrm{clamp}(S(q),0,D_{\max})$、$L^{\text{safe}}$、$-\log(\pi ab)$ 三项的原始量级，把 `scales` 调成使 $w_{\text{geo}}L_{\text{geo}}$ 与前四项同数量级，并把实测数字写进 `logs`。

### 6.5 logs 要求

至少 `total, param, iou, coll, ctr, geo, dir`，加上 raw 量级 `raw_dist, raw_safe, raw_area, pi_entropy, pi_max, area_mean, center_clearance_mean, collision_pixels`。

### 6.6 关卡校验

把 `w_geo` 与 `w_dir` 置 0 时，`RayEllipseLoss.forward` 的 total 必须与 `iris_loss(out_to_vector(out), labels, occ, grid_x, grid_y)` 在 $10^{-6}$ 内相等。这是"原有损失没被删、没被改"的硬证据。

## 7 数据集：在用户已有的 iris 数据集上派生

不复制、不重造标签。用户已把训练用的数据集放在 `Neural-IRIS/data/iris-dataset/splits/`，这是本次唯一的输入，**只读**：

| 文件 | 样本数 | 键 |
| --- | --- | --- |
| `train_iris.npz` | 95,883 | `patches` uint8 (N,128,128)、`labels` float32 (N,6) |
| `val_iris.npz` | 11,985 | 同上 |
| `test_iris.npz` | 11,986 | 同上 |

新方法需要的两个字段都是 `patches` 的纯函数，因此只生成**侧车缓存**，不复制 patches / labels：

输出 `Neural-IRIS/data/ray-cache/{train,val,test}_features.npz`：

| 键 | dtype | 形状 | 含义 |
| --- | --- | --- | --- |
| `sdf` | uint8 | (N,128,128) | 到最近障碍 cell 中心的距离（cell）；被占 cell 为 0；patch 外按障碍处理；上限 `sdf_clip_cells` |
| `rays` | float32 | (N,32) | `cast_rays(patch, origin=(64,64), num_rays=32)` 的 `ranges` |

索引与源 `patches` 一一对应，N 必须与源文件相等。另写 `data/ray-cache/features_summary.json`（每 split 的 N、耗时、sdf 零值占比与最大值、rays 的 min/p50/max 与零长射线数）。

实现要求：

- 脚本 `src/dataset/build_ray_features.py`，支持 `--split all|train|val|test`、`--workers`、`--chunk`。
- 内存纪律：用 `np.load(..., mmap_mode='r')` 读 patches，按 chunk（默认 512 样本）处理并立即写盘累加，**禁止**一次性物化整个 split 的 patch 数组或自由栅格索引数组。单进程常驻内存目标 < 2 GB。
- sdf 先给 patch 四周 pad 一圈障碍再 `scipy.ndimage.distance_transform_edt`，再裁回 128×128，保证 patch 外按障碍处理；结果 `np.clip(..., 0, sdf_clip_cells)` 后转 uint8。
- rays 用已有 `src/neural_iris/rays.py::cast_rays`，不要另写一份。
- 旧的 `src/dataset/generate_ray_dataset.py`（从 MovingAI 地图反解标签的废弃路线）删除。

## 8 运行环境（重要）

- 解释器固定 `E:\CondaEnvData\envs\GGMPC\python.exe`（Python 3.10.19、torch 2.9.1+cu126、CUDA 可用、RTX 4070 12 GB、cvxpy 1.7.5、scipy 1.15.3、matplotlib 3.10.7）。默认 `python` 是 3.14，torch 不可用，**不要用**。
- 沙箱下 PowerShell 直接捕获原生程序 stdout 会失败（命名管道被拒）。一律这样跑：

```powershell
$out = Join-Path $env:TEMP 'dshprobe\run.txt'; $err = Join-Path $env:TEMP 'dshprobe\runerr.txt'
$p = Start-Process -FilePath 'E:\CondaEnvData\envs\GGMPC\python.exe' -ArgumentList @('"' + $script + '"') -NoNewWindow -Wait -PassThru -RedirectStandardOutput $out -RedirectStandardError $err -WorkingDirectory $wd
Get-Content $out -Raw; Get-Content $err -Raw
```

长任务用 `run_in_background` 的 pwsh 作业，再用 `job_output` 取结果，不要 sleep 轮询。

## 9 验收门

**验收口径（2026-12-12 按用户要求修订）**：用户明确表示**不要求椭圆完全无碰撞**，因此 `collision_rate` 降为**报告指标**，不再作为硬门槛。硬指标只有两条：

1. `center_safe_rate = 100.00%`（射线构造保证，这是本次改造的核心主张）；
2. 标签一致性：`iou_percent`、`center_error_px`、`axis_error_px`、`angle_error_deg` 与基线在同一 test 集上对比，且中心误差必须与可达下界 `center_reachable_px` 并列报出。

`collision_rate` 仍必须报告三种解码（基线 / `argmax(pi)` / 安全过滤）的数值，仅用于说明过滤器的代价与收益，不作为通过与否的依据。


1. 射线不变量：对全测试集任意 $j$ 与任意 $t\le ranges_j$ 的点，占据栅格采样全为 0；预测中心碰撞率必须为 0.00%。
2. DDA 交叉校验：与 `PathSafe-Ellipse` 的 `supercover_ray_cast` 在至少 500 条随机射线上参数一致（容差 $10^{-6}$）。
3. 训练收敛：30 epoch 内 loss 单调下降趋势、无 NaN；验证集指标写入 csv。
4. 与基线同测试集对照：中心误差、轴误差、角误差、IoU、椭圆碰撞率、单样本时延。中心误差必须同时报告**可达下界**（标签中心到最近射线的垂直距离），把"射线离散化造成的那部分误差"和"网络误差"分开。
5. 中心安全率 100% 是硬指标（构造保证）；椭圆碰撞率只报告、不设门槛（见本节开头的修订口径）；IoU 与中心误差允许略低于基线，但必须并列给出可达下界以区分离散化代价与网络误差。