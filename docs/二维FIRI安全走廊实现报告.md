# 二维 FIRI 安全走廊实现报告

对应计划：`FIRI_2D_Convex_Safe_Corridor_Implementation_Plan.md`。实现全部位于 `src/safety_diffusion/corridor/`，未修改 Gauge 映射、扩散模型与 `src/safety_diffusion/geometry/` 的任何既有代码。

## 1. 结论

二维 FIRI、走廊装配与几何校验已实现并通过测试。仓库 50 张配对地图中，48 张在 80 个局部区域输入下输出 160 个有序凸区域，每个区域有界、凸、非退化，每对相邻区域有已验证的公共凸支撑区域，起终点分别落在首尾区域。另外 2 张在进入走廊之前就失败：一张由 `NeuralIRISAdapter` 拓扑校验判为重叠区域退化，一张的站点落在局部区域边界外。这两类失败都早于本模块，属于上游信号，本模块按设计抛错而不修补。

桥接分支由 FIRI 生成的桥接区域单独承担，单次桥接耗时 0.03 到 1.20 秒，走廊整体中位耗时 0.70 秒。

## 2. 交付物

| 路径 | 职责 |
|---|---|
| `src/safety_diffusion/corridor/config.py` | `CorridorConfig` 参数、`FailureCode` 14 个失败码、`CorridorError` |
| `src/safety_diffusion/corridor/geometry2d.py` | 半空间归一化、顶点求解、Chebyshev 中心、障碍矩形相交、投影与分离平面、线段碰撞 |
| `src/safety_diffusion/corridor/lbfgs.py` | 有限内存 BFGS，two-loop 递归与 Armijo 回溯 |
| `src/safety_diffusion/corridor/mvie2d.py` | 最大体积内接椭圆，解析梯度与精确内接修正 |
| `src/safety_diffusion/corridor/firi2d.py` | 二维 FIRI：分离平面迭代、障碍点排除、矩形精化、种子包含检查 |
| `src/safety_diffusion/corridor/anchors.py` | 两侧凸锚定区域与种子凸包 |
| `src/safety_diffusion/corridor/corridor.py` | 交集判断、两分支装配、160 输出、支撑区域与碰撞校验 |
| `tests/test_corridor_geometry.py`、`tests/test_corridor_firi.py`、`tests/test_corridor_assembly.py` | 39 个单元测试 |
| `scripts/corridor_regression.py` | 真实地图回归与报告生成 |
| `scripts/corridor_visualise.py` | 走廊、桥接、失败案例三张图 |
| `out/corridor/regression.md`、`out/corridor/sweep.md` | 回归表 |
| `out/corridor/figures/corridor.png`、`bridge.png`、`failure.png` | 可视化 |
| `third_party/gcopter/include/gcopter/firi.hpp`、`lbfgs.hpp`、`sdlp.hpp`、`third_party/gcopter/LICENSE` | 官方基准源码与许可证，未修改 |

官方基准固定为 ZJU-FAST-Lab/GCOPTER 提交 `e0444f6d47b84f972ced91746b05feb36ce1fd4f`（2023-06-06），MIT 许可证随源码保存在 `third_party/gcopter/LICENSE`。
## 3. 算法对应关系

### 3.1 二维 FIRI

| 官方 `firi.hpp`（三维） | 本实现（二维） |
|---|---|
| 半空间矩阵 `bd`，行 `[h0,h1,h2,h3]` | `A`、`bias`，行满足 $a \cdot x \le b$ |
| 障碍点云 `pc`、两端点种子 | 障碍矩形角点集、多点凸种子 $Q$ |
| 初始猜测 $R=I$、$p=(a+b)/2$、$r=\mathbf{1}$ | 种子凸包质心与最大顶点跨度为初值 |
| `forward = diag(1/r) R^T` 距离度量 | `forward = inv(L)`，`L` 为当前内接椭圆的形状矩阵 |
| 距离最小优先的贪心加点，标记已排除点 | 同结构，按 $\lVert \mathrm{forward}(c-p) \rVert$ 排序 |
| 端点修补两支（平面过 $(a,c)$、平面张成 $(a,p,c)$） | 不需要，见 3.2 |
| 每轮调用 `maxVolInsEllipsoid` 更新椭圆 | `max_volume_inscribed_ellipse` |
| 返回椭球 | 返回多面体，椭圆保留为诊断量 |

返回多面体而不是椭圆是必要选择：多面体按构造包含整个种子凸包，而这正是两侧走廊片非空的前提。

### 3.2 多点种子的分离平面

设 $Q$ 为种子凸包，$c$ 为障碍点，$q^*=\mathrm{proj}_Q(c)$，$n=(c-q^*)/\lVert c-q^*\rVert$。投影不等式对任意 $q\in Q$ 给出 $(q-q^*)\cdot(c-q^*)\le 0$，于是

$$
n \cdot q \le n \cdot q^* = n \cdot c - \lVert c-q^* \rVert < n \cdot c .
$$

平面 $n\cdot x=n\cdot c$ 穿过障碍点，严格包含整个 $Q$ 并把 $c$ 排除在外。官方对两个端点的两支修补因此在多点情形下都是特例，本实现只保留这一支。

### 3.3 MVIE

内接椭圆记为 $\{p+Lu: \lVert u \rVert \le 1\}$，$L$ 下三角。问题为

$$
\max_{p,L} \log \det L \quad \text{s.t.} \quad a_i \cdot p + \lVert L^\top a_i \rVert \le b_i .
$$

违反量用计划同款的平滑铰链罚函数，目标再减去 $\sum_i \log L_{ii}$。梯度解析给出，与中心差分的相对误差为 $6.9\times 10^{-11}$。求解后用二分缩放把椭圆压到严格内接，实测最大约束违反 $10^{-12}$。

官方 `sdlp.hpp` 提供的 Seidel 随机固定维线性规划并未移植。本实现用 SciPy 的 HiGHS 求解两处三变量线性规划：Chebyshev 中心，以及 MVIE 的内点初始化。这是对计划 §11「复用可直接适配的官方 L-BFGS、SDLP」的一处偏离，理由是仓库已经依赖 SciPy，而 HiGHS 在三维以下问题上的结果确定且可验证（单元测试直接断言 Chebyshev 中心的解析值）。L-BFGS 按官方 `lbfgs.hpp` 的两循环递归与内存 18 重写为 NumPy 版本，线搜索改为 Armijo 回溯，不再使用官方 bracketing 搜索。

## 4. 走廊装配

设 80 个有序局部凸区域为 $P_1,\dots,P_{80}$，逐对判断内部交集是否非空。

- 重叠分支（$r^*_{P_i \cap P_{i+1}} > \varepsilon_{\text{overlap}}$）：$C_{2i}=P_i \cap P_{i+1}$，$C_{2i+1}=P_{i+1}$。
- 桥接分支：构造两侧锚定区域，取种子凸包调用二维 FIRI 得 $B_i$，$C_{2i}=P_i \cap B_i$，$C_{2i+1}=B_i \cap P_{i+1}$。
- 收尾：$C_{160}=P_{80}$，共有 $2 \times 80 = 160$ 片。

每对相邻片都用二者交集本身作为公共凸支撑区域，并逐顶点校验两侧半空间（容差 $10^{-9}$），校验失败抛 `CORRIDOR_ADJACENCY_INVALID`。构建末尾按 §11 校验起点位于 $C_1$、终点位于 $C_{160}$，越界抛 `CORRIDOR_ADJACENCY_INVALID`。片数不等于 160 抛 `CORRIDOR_COUNT_MISMATCH`。任何分支失败直接抛错，不复制前一区域、不取并集、不写未验证的走廊。

障碍物按占据栅格转成轴对齐矩形，膨胀 `collision_clearance` 后参与校验。由输入区域原样继承的片（`original`、`overlap`、`terminal_copy`）改用未膨胀矩形，并允许 `inherited_obstacle_tolerance` 的侵入量；由 FIRI 产生的片严格校验。这一区分的实测依据是：适配器在 1.5625 cm 的 patch 网格上做拓扑判定，区域边界因此可以越过栅格边界。在 8 张地图、640 个区域上二分实测，所需侵入量中位 0.015 m、90 分位 0.02 m、最大 0.025 m，配置默认取 0.03 m。
## 5. 测试

单元测试 39 个，全部通过。

- 几何（13）：半空间归一化、重复约束、空交集与零面积交集、退化输入、Chebyshev 中心解析值、半空间与顶点往返、障碍矩形相交、线段碰撞、投影与严格分离。
- FIRI（11）：无障碍物、障碍远离种子、障碍贴近种子、障碍落在初始椭圆内、非轴对齐种子、全部种子顶点包含、种子凸包与障碍相交时失败、狭窄自由空间、近共线种子、MVIE 不可行、矩形精化。
- 装配（15）：全部重叠、全部桥接、重叠与桥接混合、边界接触、桥接被阻断、障碍重叠片被拒、最小内径阈值、末端索引、区域序列适配、80 输入 160 输出、继承片栅格容差（0.02 m 通过、0.18 m 拒绝）、负容差被拒、起终点站点位于首尾片内、站点越界被拒。

全仓测试结果为 173 passed、7 skipped、18 errors。18 个 error 全部是 pytest 的 `tmp_path` 在沙箱内触发 `PermissionError`，出现在 `tests/test_sample_cache.py` 与 `tests/test_training_entry.py`，与本模块无关，且在加入本模块之前即为同样的 18 个。

## 6. 真实地图回归

### 6.1 定向案例

见 `out/corridor/regression.md`，8 个案例全部符合预期。

| case | map | stride | pieces | 重叠/桥接 | 内径 min/med | 走廊耗时 s | 结果 |
|---|---|---|---|---|---|---|---|
| open | 201 | 1 | 160 | 79/0 | 0.493/0.505 | 0.358 | ok |
| dense | 200 | 1 | 160 | 79/0 | 0.489/0.504 | 0.363 | ok |
| narrow | 235 | 1 | 160 | 79/0 | 0.488/0.501 | 0.356 | ok |
| detour | 212 | 1 | 160 | 79/0 | 0.487/0.511 | 0.356 | ok |
| bridge | 235 | 17 | 10 | 1/3 | 0.016/0.293 | 1.889 | ok |
| bridge-fail | 235 | 18 | - | - | - | - | `BRIDGE_INTERSECTION_INVALID` |
| anchor-fail | 212 | 17 | - | - | - | - | `ANCHOR_CONSTRUCTION_FAILED` |
| upstream-fail | 205 | 1 | - | - | - | - | `RegionValidityError` |

相邻站点上的 IRIS 区域总是重叠约 0.49 的内径，因此桥接分支在真实数据上只有抽稀站点才会触发。表中 bridge 案例按每 17 个站点取 1 个，得到 1 个重叠对与 3 个桥接对；三片桥接的 FIRI 迭代次数均为 2。

### 6.2 全量扫描

50 张配对地图逐张运行（`out/corridor/sweep.md`）：48 张输出 160 片，序列校验通过，起终点均在首尾片内；走廊耗时中位 0.700 s、P95 0.713 s、最大 0.721 s；局部区域耗时中位 1.047 s、P95 1.067 s；片内径中位 0.491 m。桥接次数全为 0，与 6.1 的观察一致。2 张失败，`RegionValidityError` 与 `INVALID_SEED_POINT` 各 1 张，均来自上游。

### 6.3 可视化

- `out/corridor/figures/corridor.png`：160 片按类型着色叠加占据栅格，站点与导引连线可见。
- `out/corridor/figures/bridge.png`：单个桥接对，橙色虚点为两侧锚定区域与种子凸包，红色为 FIRI 多面体与内接椭圆（33 个平面、2 次迭代）。
- `out/corridor/figures/failure.png`：被拒的桥接对，橙色种子凸包直接跨过 x 约 3.4 的竖墙，注解给出失败码、消息与两锚点连线跨过的墙格数。

## 7. 性能

| 阶段 | 中位 | P95 | 最大 |
|---|---|---|---|
| 局部区域（适配器与序列校验） | 1.047 s | 1.067 s | 1.073 s |
| 走廊装配（80 对，0 次桥接） | 0.700 s | 0.713 s | 0.721 s |
| 单次桥接（FIRI 2 次迭代） | 0.028 s | 1.203 s | 1.203 s |

重叠分支不调用 FIRI，耗时全部落在交集与校验上，80 对约 0.70 s（48 张地图中位 0.700 s、均值 0.664 s）。桥接分支的第一次调用含首次 SciPy 线性规划开销 0.565 s，之后同尺寸问题降到 0.028 s；第三个桥接对因种子凸包更狭长、障碍点更多升到 1.203 s。障碍物只取种子凸包包围盒加 `local_roi_margin` 的窗口，因此 FIRI 的计算量与地图尺寸无关。
## 8. 失败与限制

- `BRIDGE_INTERSECTION_INVALID`：站点间距增大后，直线锚点凸包把两站之间的墙包进来，FIRI 在种子包含检查处拒绝，锚点逐级收缩也无法消除。这是计划 §449 描述的情形，即直线锚点约束下不存在可行凸桥接。扩展方向是沿导引折线加中间锚点或做测地锚点选择，本次未实现。
- `ANCHOR_CONSTRUCTION_FAILED`：站点间距过大时锚定区域半径随间隙收缩，多边形面积低于 `minimum_anchor_area`。这是有意的保守失败，避免用极薄锚点换取勉强的桥接。
- `INVALID_SEED_POINT`：站点到局部区域边界的最小间隙不足 `geometry_eps`，来自上游拓扑与站点吸附，不是本模块缺陷。
- 桥接片内径可以低到 0.016 m。需要更宽通行走廊时可提高 `minimum_corridor_inradius`，把这类片升级为硬失败。
- 继承片的 0.03 m 容差是实测经验值。换适配器或改 `crop_m` 需要重测。
- 只支持二维平面走廊。三维 FIRI 仍是官方 C++ 源码，未移植。

## 9. 验收清单对照

| 计划条目 | 证据 |
|---|---|
| 固定官方 commit 并保留许可证 | `third_party/gcopter/`，提交号见第 2 节 |
| 独立二维 FIRI | `firi2d.py` 与 11 个 FIRI 单元测试 |
| 支持多点凸种子 | `anchors.py` 与 3.2 的分离平面，测试覆盖非轴对齐种子与全部种子顶点包含 |
| 复用官方 L-BFGS、SDLP | L-BFGS 已按官方实现重写；SDLP 以 HiGHS 替代，偏离见 3.3 |
| 不引入不必要的第三方 FIRI 或几何库 | 只用仓库已有的 SciPy |
| 80 输入、79 对交集、两分支、160 输出 | 装配测试与 6.1、6.2 的回归 |
| 每片有界凸非退化、含种子点、碰撞检查通过 | `_validate_piece` 与 `firi2d` 的终检，失败码覆盖 |
| 相邻片有已验证公共凸支撑区域 | `_adjacency` 的逐顶点半空间校验 |
| 起终点位于首尾片 | 构建期 `_check_terminal` 检查与回归记录中的起终点包含标志 |
| 失败不输出未验证走廊 | 全部失败路径抛 `CorridorError`，无补数逻辑 |
| FIRI 仅在无交集时调用 | 6.1 中重叠分支桥接次数为 0 |
| 记录 FIRI 次数与分阶段耗时 | 第 7 节与 `out/corridor/regression.md`、`sweep.md` |
| 新测试通过、旧测试不回退 | 173 passed，18 个环境错误与基线相同 |
| 不修改 Gauge 映射与扩散代码 | 改动只在 `src/safety_diffusion/corridor/`、`tests/test_corridor_*.py`、`scripts/corridor_*.py` |

## 10. 复现

    python scripts/corridor_regression.py --json out/corridor/regression.json --report out/corridor/regression.md
    python scripts/corridor_regression.py --all --limit 50 --json out/corridor/sweep.json --report out/corridor/sweep.md
    python scripts/corridor_visualise.py
    python -m pytest tests/test_corridor_geometry.py tests/test_corridor_firi.py tests/test_corridor_assembly.py -q

全量扫描命令（第二条）在任一地图失败时退出码为 1，这是刻意行为：本次 50 张地图中 2 张在上游失败，扫描据此标记，报告表末行给出 48/50 的计数与中位耗时。可视化需要 matplotlib，输出到 `out/corridor/figures/`。
