# 交接说明（2026-12-09，Chebyshev 两阶段中心）

> 注（2026-12-12）：两阶段 Chebyshev 中心规则已从实现中移除，现仅保留面积质心。以下为当时的记录。

> 历史记录。2026-12-10 整理主方案时删除了 `outputs/` 下被取代的中间产物（`sample_cache`、`sample_cache_160`、旧训练目录与旧可视化目录，共 1.80 GB），本文件里指向这些路径的描述已不再对应磁盘内容。当前主方案见 `docs/主方案_安全引导Gauge扩散规划.md`。

本文件记录本轮改动、实测结论、待办与已知坑，供后续会话直接接手。
环境：`E:\CondaEnvData\envs\GGMPC\python.exe`（Python 3.10.19、torch 2.9.1+cu126、numpy 2.2.6、scipy 1.15.3、shapely、cv2 4.13.0、diffusers 0.40.0、cvxpy 1.7.5），CUDA RTX 4070 可用。

## 1. 本轮做了什么

方向：Gauge 参考中心改回 V1 设计——**两阶段 Chebyshev 中心**，原始区域与交集区域统一适用：
第一阶段 $\max_{c_i,r_i} r_i$ s.t. $a_{ij}^{\top}c_i+r_i\le b_{ij}$（法向量归一化）得 $r_i^*$；
第二阶段在 $C_i^*=\{c:a_{ij}^{\top}c+r_i^*\le b_{ij}\}$ 中取 $c_i=\arg\min_{c\in C_i^*}\|c-q_i\|_2^2$。
$q_i$：原始区域用自身站点，交集用相邻两站点中点（用户确认）。面积质心、椭圆中心都不再作 Gauge 中心。

代码改动（全部**未提交**）：

| 文件 | 改动 |
|---|---|
| `src/safety_diffusion/geometry/chebyshev.py` | **新增**。`max_inscribed_circle`、`project_onto`、`chebyshev_centre`，两阶段都用枚举精确求解（不依赖迭代求解器），约 110 µs/区域 |
| `src/safety_diffusion/geometry/regions.py` | 中心规则整体换成两阶段 Chebyshev；方案 B 的 `_with_centre` / `stations` 规则 / `midpoint_fallbacks` **已全部移除**；`Region` 增 `radius`，`RegionSequence` 增 `radius` 数组；诊断增 `chebyshev_radius_min/median`、`stage2_moved`、`guide_distance_median/max`，`centre_rule` 取 `"chebyshev_guide"` 或 `"adapter"` |
| `src/safety_diffusion/geometry/__init__.py` | 导出三个求解器 |
| `src/safety_diffusion/data/gauge_dataset.py` | 仅补文档说明（引导点只作第二阶段参考） |
| `tests/test_chebyshev.py` | **新增**。与 `scipy.linprog` 独立解对照、稠密扫描验证最大半径、矩形平局、唯一圆心不变、投影性质精确证书、越界引导点、负半径/空多边形/半空间不足等拒绝 |
| `tests/test_trajectory_window.py` | 方案 B 的中心断言整体替换为两阶段规则断言（窗口测试未动） |
| `tests/test_data_and_map.py`、`tests/smoke_geometry_gauge.py` | 中心断言改为两阶段规则 |
| `README.md`、`docs/IMPLEMENTATION_NOTES.md` | 同步新规则与实测数字（IMPLEMENTATION_NOTES 新增「4. 中心规则」一节，原「复现命令」顺延为 5） |

测试：**137 passed**（`& $py -m pytest tests -q`）。

写测试时发现并修掉的真实缺口：空多边形在 $(c,r)$ 空间仍可行（$r$ 为负），原 `max_inscribed_circle` 会返回负半径而不拒绝；现在半径 $\le 0$ 显式抛 `GeometryError`。

## 2. 实测结论（务必先看）

在现有 3252 条缓存样本上**只替换中心点**（多边形、标签、训练配置都不变）：

| 指标 | 旧规则（椭圆中心 / 交集质心） | 两阶段 Chebyshev |
|---|---|---|
| 中心序列抖动均值 | 0.081 m | **0.232 m**（3252/3252 条全部变大，GT 自身 0.004 m） |
| 第二阶段生效区域 | — | **6 / 517,068**（3247 条样本圆心处处唯一） |
| 单点放大上限 均值 / 中位 | 5.85 / 2.09 | 5.59 / 2.15 |
| GT 的 $g$ 最大值均值 | 0.557 | 0.578 |
| $\lambda=1$ 下逆映射失效样本 | 1 | 3 |

含义：这套数据上多边形的最大内接圆圆心几乎总是唯一，**引导点 $q_i$ 实际不起作用**，中心完全由多边形几何决定，中心序列比旧规则抖约 2.9 倍——也就是之前诊断的「锯齿」很可能**变差而不是变好**。
用户看到这些数字后仍明确选择「按 V1 原样跑完整链路」，所以链路继续，但结论要如实记录。

## 3. 数据与训练状态

- 新缓存 `outputs/sample_cache_160c`：5000 对中保留 **3252**、拒绝 1748（`trajectory_too_short` 1626、`map_pairing` 71、`neural_iris` 50、`gt_outside_regions` 1），与旧口径逐项一致（新规则没有改变任何样本取舍，`region_geometry` 拒绝为 0），耗时 1910 s，保留数组 553.6 MB。
- 训练 **正在后台跑**：`outputs/gauge_train_160c`，100 epoch × 813 步 = 81,300 步，CUDA，约 61 分钟（上一轮同配置）。交接时进度 step 5350/81300、loss≈0.20。任务 ID `bg_f95a9d23-3088-4e8f-b0a5-af80babb08fa`（会话结束不会杀它）。
- 旧对照（椭圆中心/质心规则，有锯齿）：`outputs/sample_cache_160` + `outputs/gauge_train_160` + `outputs/visualise_sampling_160`。旧口径上一轮：Gauge ADE 0.194/0.222/0.193/0.193 m vs 基线 0.024/0.024/0.019/0.008 m；切换瞬间 t=79 ADE 从 0.08 跳到 0.63 m，t=60/40/20 预测明显锯齿。

### 3.1 中途快照的可视化（step 37,650 的权重，已完成）

权重只有滚动覆盖的 `gauge_side_branch.pt`（无 best 跟踪、无分步快照），所以把当时那份复制成 `outputs/gauge_train_160c/gauge_side_branch_step37650.pt` 后跑可视化，结果在 `outputs/visualise_sampling_160c_mid`（4 张 PNG + `metrics.json`）：

| 样本 | 旧规则最终 ADE | 两阶段 Chebyshev 最终 ADE | 基线 ADE |
|---|---|---|---|
| maze_150 traj_3 | 0.194 m | **0.237 m** | 0.024 m |
| maze_320 traj_3 | 0.222 m | **0.265 m** | 0.024 m |
| maze_33 traj_3 | 0.193 m | **0.231 m** | 0.019 m |
| maze_60 traj_3 | 0.193 m | **0.230 m** | 0.008 m |

四条全部 valid、逆映射失败 0、区域内 100%、最终撞墙 0。但**锯齿没有解决**：切换瞬间 t=79 的 ADE 仍从 t=80 的 0.08 m 跳到 0.64–0.69 m（旧规则 0.63–0.65 m），t=60/40/20 的预测在图上仍是明显锯齿，t=0 才平滑。最终 ADE 在四条样本上全部比旧规则高 0.037–0.043 m，与第 2 节的中心抖动实测一致。

## 4. 待办

1. 训练结束后检查 `outputs/gauge_train_160c/train_summary.json`：loss 曲线、`base_unchanged`（应为 true）、`optimizer` 块（`"ema": false`）。读 `timestep` 不能直接 `np.array`（尾批长度不同）。
2. 重新可视化并与旧结果对比 Gauge ADE、t=60/40/20 的锯齿：
   ```powershell
   & $py scripts\visualise_sampling.py --side-checkpoint outputs\gauge_train_160c\gauge_side_branch.pt --maps 150,320,33,60 --traj 3 --device cuda --out outputs\visualise_sampling_160c
   ```
3. 提交/推送需要用户明确同意（当前工作区全部未提交）。
4. 文档冲突未处理：`docs/DiPPeR_Gauge_完整算法设计方案_V7_...`.md 仍写着「不通过 Chebyshev Center 重新计算中心、交集用面积质心」，与当前实现相反；`docs/DiPPeR_Gauge_PolygonFiLM_网络设计方案_V1.md` 在 README 目录里被列出但**仓库中不存在**，无法核对原文。
   > 注（2026-12-12）：这条冲突已消失——两阶段 Chebyshev 中心规则已从实现中移除，现仅保留面积质心，与 V7 文档一致。
5. 工作区还带着更早的未提交改动（160 点窗口、AdamW/cosine+500 warmup、官方对齐等）以及 `third_party/dipper` 下大量 `D`（删除）条目——都不是本轮产生的，回滚前先确认。

## 5. 已知坑（踩过的，别重试）

- 官方 `model.py` 默认 `diffusion_iter=1000`，在 diffusers 0.40.0 上直接抛 `ValueError`（`train_timesteps=100`）；无该检查时 `step_ratio=0`、后验系数退化成状态不动。**固定 100 步**。
- 官方模型输出点数 = 调用方传入的 `path_steps`，我们固定 **160**（36 点会拉大间距穿墙）。
- 样本构造是 160 点**连续窗口**，不重采样；短轨迹显式拒绝（`TrajectoryTooShortError`）。
- PowerShell `& $py -c "..."` 内联多行 Python 含 `{...}` 会报 `ScriptBlock 只能指定为 Command 参数的值` → 写临时 `.py` 再跑。
- `git commit -F -` 在非交互 shell 报空提交信息 → 用 `-m` 加单引号 here-string。
- `Remove-Item` 与裸 `mavis-trash` 被安全策略拦截 → 一次顶层 `rm "<path>"`（走 mavis-trash）。
- `GaugeSampler.sample` 会把 `start`/`goal` 转 numpy，传 CUDA 张量报错 → 留 CPU；`load_side_branch` 后旁路仍在 CPU，GPU 推理要再 `policy.to(device)`。
- 缓存重建/训练不要覆盖旧目录，用新目录名保留对照。
- 诊断脚本是临时产物，跑完即删。
- `run_code` 单程序最多 100 次子调用；等长任务用单次 bash 阻塞（盯 `cache_meta.json` 的 `complete`）或依赖后台完成通知，不要密集轮询。

## 6. 独立既有问题（未解决）

- 样本自带区域与障碍栅格有面积重叠（最大约 0.03 m²）。
- `scripts/probe_region_unitbox.py` 有既存 TypeError。
- 四个 `scripts/probe_*.py` 仍硬编码 180/90 口径。

## 7. 常用命令

```powershell
$py = "E:\CondaEnvData\envs\GGMPC\python.exe"
$root = "D:\ProjectDirectory\Gauge_Diffusion_Convex_Polygon\Safety-Constrained Diffusion Planning"
& $py -m pytest "$root\tests" -q
& $py scripts\build_training_set.py --cache-dir outputs\sample_cache_160c --progress-every 200
& $py scripts\train_gauge.py --cache-dir outputs\sample_cache_160c --device cuda --epochs 100 --out outputs\gauge_train_160c
& $py scripts\visualise_sampling.py --side-checkpoint outputs\gauge_train_160c\gauge_side_branch.pt --maps 150,320,33,60 --traj 3 --device cuda --out outputs\visualise_sampling_160c
```
