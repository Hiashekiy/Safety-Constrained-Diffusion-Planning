# 接口契约

三个模块的边界都固定成下面这样，改内部实现不影响调用方。

## 1. 采样接口 `safety_diffusion.sampling`

```python
from safety_diffusion.sampling import (
    fixed_count_stations,     # (pts, count) -> (count, 2) 采样点
    uniform_stations,         # (pts, spacing_m) -> (n, 2) 等弧长采样点
    uniform_indices,          # (pts, spacing_m) -> (n,) 索引
    NeuralIRISAdapter, NeuralIRISRegion,
)
```

坐标一律为米制世界坐标，与 `maze_occu_<id>.png` 的 `[-5,5]^2` 对齐。

### 站点

```python
stations = fixed_count_stations(pts, 90)   # 按弧长等距取 90 点，含首尾
```

约束：`count==1` 返回首点；单点路径返回重复点。站距随轨迹长度变化，实测 0.14–0.30 m。

### 区域

```python
adapter = NeuralIRISAdapter(crop_m=2.0, patch_size=128, device="cpu")
regions = adapter.infer(blocked, stations, resolution_m=0.1, batch_size=64)
```

- 输入 `blocked`：$(H,W)$ 布尔或 0/1 栅格，非 0 为障碍。
- `regions` 是 `NeuralIRISRegion` 列表，每个元素对应一个站点，含 `centre`（预测椭圆中心，米）、`a`/`b`（半轴，米）、`theta`、`A`/`bias`（半空间 $Ax\le b$，米制）、`vertices`（多边形顶点，米）、`station_covered`（站点是否在区域内）。
- `contains(points)` 与 `area()` 都在米制下计算。
- 语义要点：区域由预测椭圆中心做种子构造，`station_covered` 可能为 `False`，调用方需要自己处理（见 README「已知问题」）。

### Gauge 映射（设计文档 §2、§3.4）

对第 $i$ 个多边形 $P_i=\{x: a_{ij}^\top x\le b_{ij}\}$ 与中心 $c_i$，定义

$$g_{P_i}(x)=\max_j \frac{a_{ij}^\top (x-c_i)}{d_{ij}},\qquad d_{ij}=b_{ij}-a_{ij}^\top c_i>0$$

映射 $F_{P,\lambda}(z)=c+\dfrac{z-c}{1+g_P(z-c)/\lambda}$ 与逆映射 $F^{-1}_{P,\lambda}(x)=c+\dfrac{\lambda}{\lambda-g_P(x-c)}(x-c)$ 要求 $g_P(x-c)<\lambda$。$d_{ij}$ 必须先归一化 $\lVert a_{ij}\rVert=1$，否则 $g$ 没有长度意义。

## 2. 模型接口 `dipper`

代码在 `third_party/dipper/src`，先把该目录加进 `sys.path`。

```python
from dipper.checkpoint import load_policy
policy = load_policy(ckpt, device="cpu")
obs  = policy.encode_obs(image, start, goal)  # image (B,3,100,100)；start/goal (B,2) 归一化到 [-1,1]
eps  = policy.predict_noise(noisy, t, obs)    # noisy (B,T,2) -> eps (B,T,2)
```

- `OBS_DIM=516`（512 视觉 + 2 起点 + 2 终点），`ACTION_DIM=2`，`OBS_HORIZON=1`，`down_dims=(256,512,1024)`。
- 预处理在 `third_party/dipper/src/dipper/preprocess.py`：`load_map` 出 $(3,100,100)$ 张量，`world_to_normalized` 做米到 $[-1,1]$。
- 权重 `third_party/dipper/models/model_logg_epoch_5_batch_71999.pth`。

## 3. 数据接口

### 目录布局

```
<data_dir>/maze_occu_<mid>.png          # 100x100 uint8, {0,100}, 0.1 m/px, 非 0 为障碍
<data_dir>/maze_<mid>_traj_<k>.npy       # float64 (2,N), 世界米
```

### 配对表 `data/traj_map_pairing.csv`

列：`traj_file,map_in_name,traj_index,map_used,hits_own,hits_used,status`。

- `status="own"`：文件名里的地图号就是轨迹实际规划用的图。
- `status="shifted"`：不是。用 `map_used` 那张图。
- `status="unresolved"`：窗口内没有零冲突候选，`map_used` 保持文件名里的值。

### 解析

```python
from safety_diffusion.data import MapResolver
res = MapResolver(data_dir, window=3)
blocked = res.blocked(map_id)
pts = res.traj(map_id, k)
map_used, hits_own, hits_used, status = res.resolve(map_id, k)
```

判定依据是轨迹点落在障碍格内的数量 `wall_hits(blocked, pts)`，全零才算匹配。`MapResolver` 内缓存已加载的地图。

- `MazeDataset.sample(mid, k)` 返回的占据图来自配对结果 `map_used`，轨迹仍读原始文件；配对地图缺失时抛 `FileNotFoundError`，不回退到未配对地图。
- 网络条件输入统一走 `MazeDataset.condition_image(map_id)`（0~100 原始占据代价，`(H,W,3)` float32），训练与推理共用；`blocked()` 二值图只用于碰撞检测与 Neural-IRIS。
## 4. Gauge 条件扩散接口

实现见 `docs/IMPLEMENTATION_NOTES.md`。入口：

```python
from safety_diffusion.sampling.regions import regions_from_guide, regions_to_unit_box
from safety_diffusion.gauge import (CONSTRAINED_LAMBDA, GUIDANCE_STEPS, diffusion_schedule,
                                    gauge_values, phase_table)
from safety_diffusion.models import GaugeDiPPERPolicy
from safety_diffusion.training import GaugeSampler, build_gauge_step

seq, stations_m = regions_from_guide(guide_m, blocked, adapter, stations=90,
                                     on_invalid="copy_previous")
A, bias, centre, mask = regions_to_unit_box(seq)          # 全部在 [-1,1] 单位框

policy = GaugeDiPPERPolicy.from_checkpoint(ckpt, device="cpu")
eps = policy(sample=x_t, timestep=t, obs_cond=obs,
             region_A=A, region_bias=bias, region_centre=centre, region_mask=mask,
             polygon_gate=gate)
```

- 区域几何、轨迹、起终点统一在 $[-1,1]^2$ 单位框里；`regions_to_unit_box` 是均匀缩放，$g$ 与 $\lambda$ 的判据不变。
- `region_A (B,180,M,2)`、`region_bias (B,180,M)`、`region_centre (B,180,2)`、`region_mask (B,180,M)`；`M` 是序列内的最大半空间数，短区域用 `mask` 标出无效行。
- 调度只有两个阶段（`gauge/schedule.py`）：反向步 $n<20$（$t=99\to80$）为无约束引导，$\lambda=+\infty$、$m_P=0$；$n\ge20$（$t=79\to0$）为固定约束扩散，$\lambda=1$、$m_P=1$。没有 $\lambda_{\max}$、没有连续收缩、没有尺度编码。
- `polygon_gate` 是标量 $m_P(n)\in\{0,1\}$，为 $0$ 时输出与原始网络逐元素相同；`side=False` 完全跳过 Polygon 分支。
- `GaugeSampler.sample(...)` 必须传入 `start`、`goal`（单位框物理坐标）：最终轨迹与引导轨迹的端点被精确固定，约束阶段的潜变量端点是 $F^{-1}_{P,1}(x_e)$（首/末区域），不写入物理坐标。
- `mode="gauge"`（默认）必须提供 `region_provider(guide_unit, device)`，返回 `(A,bias,centre,mask)`，在 $t=80$ 调用一次，区域此后不再改变；`mode="baseline"` 是纯 DiPPeR 环路，不接受 `region_provider`，也不启用 Gauge 映射与 Polygon-FiLM。
- 约束阶段每一步只做 $x_t=F_{P,1}(z_t)$ 作为网络输入，潜变量本身用标准 DDPM 后验更新；循环内不做逆映射、不重新加噪；$100$ 步结束后只做一次最终解码 $X=F_{P,1}(z)$。
- 循环内唯一的逆映射是端点：`stats.valid` 为假时 `on_inverse_failure="raise"`（默认）抛 `InverseMapFailure`（含 $t$、$\lambda$、无效点索引），`"mark"` 只标记失败样本并把其轨迹置为 NaN。
- `regions_from_guide(..., on_invalid="copy_previous")` 的返回值必须检查 `seq.valid`；覆盖性或地图安全性无法验证的复制区域会使其为 `False`。
- 训练步 `build_gauge_step(gt, A, bias, centre, mask, timestep, alphas_cumprod, rng)` 返回 `GaugeStep`，含网络输入、监督噪声与诊断；只接受 $100$ 步的 `alphas_cumprod`，且只接受约束阶段的时间步 $t\in\{0,\dots,79\}$（引导阶段由冻结主干单独完成，不产生分支梯度）。干净潜变量标签固定为 $z_0=F^{-1}_{P,1}(X_{GT})$，与时间步无关。
- `collate_samples` 把半空间轴补齐到 Batch 最大值（`A=0`、`bias=0`、`mask=False`），`train()` 按 `batch_size` 取小批量。
- 分支权重用 `policy.save_side_branch(path)` 保存、`policy.load_side_branch(path)` 加载（校验缺失/多余参数、拒绝 `base.*`、验证原始权重未变）；文件里不再带 `lambda_max`，加载返回 `None`。
- 配对状态为 `unresolved` 或 `map_used` 仍有撞墙点的样本会被 `InvalidMapPairError` 拒绝。
