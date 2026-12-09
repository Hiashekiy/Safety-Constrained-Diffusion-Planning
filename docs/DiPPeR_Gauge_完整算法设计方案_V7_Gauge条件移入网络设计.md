# DiPPeR-Gauge：时变 Gauge 坐标扩散与局部凸安全区域完整设计方案

**版本：V7（Gauge 条件输入移入 Polygon 网络设计章节，面向代码实现）**  
**基础模型：DiPPeR / Conditional U-Net 1D**  
**核心组成：引导轨迹生成 + 项目适配的 Neural-IRIS 接口调用 + 180 个逐点凸区域条件 + Time-Varying Gauge + Polygon Encoder + Polygon-FiLM**

> 本文是当前代码实施方案。原始 DiPPeR 网络结构保持不变；Gauge 缩放信息和凸区域信息只通过新增 Polygon 条件旁路注入。今晚以完成代码为目标，不启动训练，不扩展测试或实验设计。

> **实现已变更（两阶段固定约束）**：本文描述的时变 Gauge 坐标扩散（$\lambda_{\max}$、Smoothstep 连续收缩、每步逆映射与重新加噪、Gauge Scale Encoder、时变尺度融合）已从代码中删除。当前实现是「前 $20$ 个反向步无约束引导 + 后 $80$ 步固定 $\lambda=1$ 的标准潜空间扩散」：约束阶段每步只做 $x_t=F_{P,1}(z_t)$ 构造网络输入，潜变量按标准 DDPM 后验更新，循环内不做逆映射、不重新加噪，$100$ 步结束后只解码一次；训练标签固定为 $z_0=F^{-1}_{P,1}(X_{GT})$，只采样 $t\in\{0,\dots,79\}$。以 `src/safety_diffusion/` 与 `docs/INTERFACES.md` 为准，本文其余章节仅作历史设计记录。

---

# 1. 总体目标与算法框架

## 1.1 设计目标

在原有 DiPPeR 轨迹扩散模型上引入局部凸安全区域约束。模型仍以噪声预测为核心任务，但在去噪过程中逐步启用凸区域条件，并通过时变 Gauge 映射逐渐收紧轨迹状态的可行空间。

本方案希望实现：

1. 保留原始 DiPPeR 的地图条件轨迹生成能力。
2. 利用前期去噪结果生成引导轨迹。
3. 调用本项目适配的 Neural-IRIS 接口，获取按轨迹顺序排列的局部凸安全区域；椭圆预测和凸区域生成由接口内部完成，本方案不重新设计或实现。
4. 将 90 个原始凸区域与 89 个相邻交集区域组成有序区域序列，并补齐为 180 个逐点区域条件。
5. 使用每个凸区域对应的参考中心构造逐点 Gauge 映射。
6. 训练时使用与当前 Gauge 系数一致的阶段相关干净潜空间标签。
7. 推理时执行“噪声预测—干净潜变量恢复—物理空间映射—Gauge 坐标切换—重新加噪”。
8. 通过 Polygon Encoder 和 Polygon-FiLM，将局部凸区域几何信息注入 Conditional U-Net 1D。

## 1.2 完整流程

```text
Occupancy Map + Start + Goal
             │
             ▼
       预训练 DiPPeR
             │
             ▼
       前 10% 去噪
       生成引导轨迹
             │
             ▼
       调用项目适配的
       Neural-IRIS 接口
             │
             ▼
       获取 90 个有序凸区域
       A1, A2, ..., A90
             │
             ▼
       计算相邻区域交集
       Oi = Ai ∩ A(i+1)
             │
             ▼
       90 个原始区域 + 89 个交集区域
             │
             ▼
       按顺序组成 179 个区域
       末端复制最后一个区域
             │
             ▼
       得到 180 个逐点凸区域
             │
       ┌─────┴────────────────┐
       ▼                      ▼
  Gauge 几何参数          Polygon Encoder
  半空间 + 中心           区域边特征编码
       │                      │
       ▼                      ▼
  时变 Gauge 映射         Polygon-FiLM
       │                      │
       └──────────┬───────────┘
                  ▼
          Conditional U-Net 1D
                  │
                  ▼
             预测潜空间噪声
                  │
                  ▼
       干净潜变量恢复与坐标切换
                  │
                  ▼
              重新加噪
                  │
                  ▼
              下一阶段
```

## 1.3 三个主要阶段

扩散反向去噪总步数设为 100 步：

| 反向去噪阶段 | 步数占比 | 主要作用 |
|---|---:|---|
| 前期引导 | 10% | 不启用凸区域约束，生成初步引导轨迹 |
| 中期约束收缩 | 80% | 逐渐减小 Gauge 系数，逐渐增强 Polygon-FiLM |
| 后期微调 | 10% | 固定最终 Gauge 系数为 1，保持完整几何条件进行去噪 |

---

# 2. 基础 DiPPeR 网络与数据接口

## 2.1 原始网络保留部分

以现有 DiPPeR 为基础，不重新设计原有地图编码器和轨迹噪声预测主干。

保留且不改动：

- ResNet18 地图视觉编码器；
- 原有地图条件编码与全局条件融合；
- 原有起点和终点条件；
- 原有扩散时间步编码；
- Conditional U-Net 1D 的原始层、通道配置、残差块及连接关系；
- 原始 Conditional Residual Block 内部的 FiLM 及其条件投影层；
- 原始噪声预测输出头。

**本方案不得修改原有全局条件向量的组成，不得扩展原有 `cond_encoder` 或原始 FiLM 条件投影层的输入维度，不得替换或重排原有网络层。新增信息只能由独立的 Polygon 条件旁路处理，再通过新增 Polygon-FiLM 在既有特征接口处施加调制。**

原始 U-Net 的通道配置：

| 位置 | 特征通道 |
|---|---:|
| Encoder 1 | 256 |
| Encoder 2 | 512 |
| Bottleneck | 1024 |
| Decoder 1 | 512 |
| Decoder 2 | 256 |

轨迹状态长度固定为 180：

\[
X\in\mathbb R^{B\times180\times2}
\]

网络输出：

\[
\hat\epsilon_\theta\in\mathbb R^{B\times180\times2}
\]

每个轨迹点为二维坐标，因此噪声预测的最后一维为 2。

## 2.2 地图输入

地图输入尺寸：

\[
100\times100\times3
\]

这里的 3 个通道是网络输入接口的通道数，不应直接理解为 RGB 三种颜色语义。

如果当前地图是灰度占据栅格，可以将同一张灰度占据/代价图复制到三个通道，以适配 ResNet18 的输入层。若现有工程已经使用其他三通道定义，则保持现有数据约定，不在本方案中擅自改变。

## 2.3 轨迹和几何数据的对应关系

每个训练样本至少包含：

- 地图 \(O\)；
- 起点 \(s\)；
- 终点 \(g\)；
- 物理空间 GT 轨迹 \(X_{\mathrm{GT}}\in\mathbb R^{180\times2}\)；
- 180 个按时间索引排列的凸区域 \(P_1,\ldots,P_{180}\)；
- 180 个 Gauge 参考中心 \(c_1,\ldots,c_{180}\)；
- 每个凸区域的半空间参数和有效边掩码。

**区域索引与轨迹时间索引一一对应。**

第 \(i\) 个轨迹点使用第 \(i\) 个凸区域和中心：

\[
X_{\mathrm{GT},i}\longleftrightarrow(P_i,c_i)
\]

必须区分：

- \(X_{\mathrm{GT},i}\)：扩散模型学习生成的物理空间轨迹点；
- \(c_i\)：第 \(i\) 个凸区域的 Gauge 参考中心。

二者不是同一个概念。原始区域中心沿用 Neural-IRIS 接口提供的对应中心，不能直接用 GT 轨迹点替代。

---

# 3. 数据采集：引导轨迹与 Neural-IRIS 接口区域生成

## 3.1 引导轨迹生成

采用预训练 DiPPeR 生成前期引导轨迹。

反向去噪总步数为 100 步。前 10 步不启用 Gauge 和 Polygon-FiLM，保持原始 DiPPeR 的行为。

定义反向去噪迭代索引：

\[
n=0,1,\ldots,99
\]

与 DDPM 时间步的对应关系：

\[
t=99-n
\]

因此前 10 步对应：

\[
t=99,98,\ldots,90
\]

在完成前 10% 去噪后，使用当前模型的干净轨迹估计构造引导轨迹：

\[
X_{\mathrm{guide}}=\hat X_0^{(t=90)}
\]

训练数据预处理阶段生成并缓存引导轨迹与区域序列；当前阶段默认以 GT 轨迹作为引导轨迹（见 §6.6）。推理阶段则由当前 DiPPeR-Gauge 模型完成前 10% 去噪后生成引导轨迹。

引导轨迹用于确定 Neural-IRIS 接口所需的局部几何条件及区域顺序，不替代扩散模型最终需要学习的 GT 轨迹。

## 3.2 调用项目适配的 Neural-IRIS 接口

本方案不负责椭圆预测，也不负责 Neural-IRIS 内部的凸区域生成算法。数据采集阶段只调用**本项目已经适配好的 Neural-IRIS 接口**，不在当前方案中重新实现椭圆预测、障碍物处理、分离超平面构造或凸区域求解。

具体调用遵循项目中现有适配接口的输入输出约定。将当前样本对应的局部占据图及接口要求的上下文数据交给该接口，由接口内部完成其既有处理，并取得按引导轨迹顺序排列的 90 个原始凸区域：

\[
A_1,A_2,\ldots,A_{90}
\]

本设计文件不虚构接口函数名、参数列表或返回对象字段；实现时直接使用仓库中已经适配好的接口及其真实数据结构。

下游只依赖接口提供的凸区域结果及其对应中心信息。区域的具体生成过程属于 Neural-IRIS 接口内部职责，不属于 DiPPeR-Gauge 本方案的设计范围。

## 3.3 原始凸区域及其参考中心

对接口返回的 90 个原始凸区域，按引导轨迹的顺序记为：

\[
A_1,A_2,\ldots,A_{90}
\]

每个原始区域的 Gauge 参考中心直接沿用 Neural-IRIS 接口结果中与该区域对应的预测椭圆中心：

\[
\boxed{c(A_i)=c_i^e}
\]

本方案不重新预测椭圆、不重新拟合椭圆，也不通过 Chebyshev Center、最大面积内接椭圆或其他优化方法重新计算原始区域中心。只使用项目适配接口提供的对应中心信息。

后续相邻区域交集的中心则按第 3.4 节的约定，使用交集多边形的面积质心。

## 3.4 构建相邻凸区域的交集

对 90 个原始凸区域，只计算相邻区域的交集：

\[
\boxed{O_i=A_i\cap A_{i+1}},
\qquad i=1,\ldots,89
\]

若原始区域采用半空间表示：

\[
A_i=\{x:H_ix\leq h_i\}
\]

则交集可以直接表示为：

\[
\boxed{
O_i=
\left\{
x:
\begin{bmatrix}
H_i\\H_{i+1}
\end{bmatrix}x
\leq
\begin{bmatrix}
h_i\\h_{i+1}
\end{bmatrix}
\right\}
}
\]

交集仍然是凸集。

交集中心使用交集多边形的面积质心：

\[
\boxed{c(O_i)=\operatorname{Centroid}(O_i)}
\]

对于按顺序排列的交集多边形顶点 \(v_j=(x_j,y_j)\)，定义：

\[
\Delta_j=x_jy_{j+1}-x_{j+1}y_j
\]

有向面积：

\[
A=\frac12\sum_j\Delta_j
\]

面积质心：

\[
\boxed{
c_x=
\frac{1}{6A}
\sum_j(x_j+x_{j+1})\Delta_j
}
\]

\[
\boxed{
c_y=
\frac{1}{6A}
\sum_j(y_j+y_{j+1})\Delta_j
}
\]

对非退化凸多边形，面积质心位于其内部。

必须检查交集非空、具有正面积、不是退化线段或单点，并且面积质心严格位于交集内部。如果交集为空或退化，当前样本不满足本方案的连续区域构建要求，应当记录并处理该样本，不能伪造交集区域或用任意点代替。


## 3.5 组成 179 个区域并补齐到 180 个

90 个原始凸区域和 89 个相邻交集区域组成：

\[
90+89=179
\]

按照空间顺序交替排列：

\[
\boxed{
A_1,O_1,A_2,O_2,\ldots,O_{89},A_{90}
}
\]

为了与固定的 180 个轨迹点严格对齐，在序列末端复制最后一个原始凸区域：

\[
P_{180}=A_{90}
\]

最终得到：

\[
\boxed{P_1,P_2,\ldots,P_{180}}
\]

完整索引关系：

| 轨迹索引 | 区域类型 | 对应区域 | Gauge 中心 |
|---:|---|---|---|
| 1 | 原始区域 | \(A_1\) | 第 1 个椭圆中心 |
| 2 | 交集区域 | \(O_1\) | \(O_1\) 面积质心 |
| 3 | 原始区域 | \(A_2\) | 第 2 个椭圆中心 |
| 4 | 交集区域 | \(O_2\) | \(O_2\) 面积质心 |
| \(\cdots\) | \(\cdots\) | \(\cdots\) | \(\cdots\) |
| 177 | 原始区域 | \(A_{89}\) | 第 89 个椭圆中心 |
| 178 | 交集区域 | \(O_{89}\) | \(O_{89}\) 面积质心 |
| 179 | 原始区域 | \(A_{90}\) | 第 90 个椭圆中心 |
| 180 | 末端复制 | \(A_{90}\) 的副本 | 第 90 个椭圆中心 |

因此：

\[
\boxed{\#P=180}
\]

不再进行 Chebyshev Center 求解、不再执行最大内接椭圆优化，也不再按区域长度进行点数分配。

## 3.6 最终中心序列

定义 180 个区域对应的 Gauge 中心：

\[
C=\{c_1,c_2,\ldots,c_{180}\}
\]

其中：

- 原始凸区域：使用对应预测椭圆中心；
- 相邻交集区域：使用交集多边形面积质心；
- 末端复制区域：沿用最后一个原始凸区域的椭圆中心。

即：

\[
\boxed{
c_{2i-1}=c_i^e,\quad i=1,\ldots,90
}
\]

\[
\boxed{
c_{2i}=\operatorname{Centroid}(O_i),
\quad i=1,\ldots,89
}
\]

\[
\boxed{
c_{180}=c_{179}=c_{90}^e
}
\]

## 3.7 GT 轨迹与区域的有效性检查

Neural-IRIS 接口返回的原始凸区域并不自动保证数据集中的 GT 轨迹点一定落在与之对应的区域内部。

对于每个时间索引 \(i\)，必须检查：

\[
X_{\mathrm{GT},i}\in\operatorname{int}(P_i)
\]

采用半空间形式时：

\[
P_i=\{x:a_{ij}^{T}x\leq b_{ij}\}
\]

要求：

\[
\boxed{
b_{ij}-a_{ij}^{T}X_{\mathrm{GT},i}>0,
\quad\forall j
}
\]

如果 GT 点不在对应区域内部，则最终 \(\lambda=1\) 时无法得到有效的有限 Gauge 逆映射标签。

因此：

- 不允许直接截断逆映射结果；
- 不允许静默忽略不在区域内的 GT 点；
- 不允许将 GT 点强行投影到多边形后仍把它当作原始 GT；
- 必须记录失败点、失败区域及对应样本。

如果当前引导轨迹和 GT 之间存在偏差，必须通过数据统计确认区域覆盖率，而不能假设覆盖率为 100%。

## 3.8 数据采集输出

每个样本至少保存：

```python
@dataclass
class GaugePolygonSample:
    occupancy_map: np.ndarray       # (100, 100, 3)
    start: np.ndarray               # (2,)
    goal: np.ndarray                # (2,)

    gt_trajectory: np.ndarray       # (180, 2)
    guide_trajectory: np.ndarray    # 引导轨迹

    neural_iris_results: object     # 项目适配 Neural-IRIS 接口返回的 90 个有序区域及对应中心

    polygons: list                  # 180 个凸区域
    polygon_centers: np.ndarray     # (180, 2)
    polygon_types: list             # original / overlap / terminal_copy

    halfspaces: list                # 每个区域的 H_i, h_i
    edge_masks: list                # 边 Padding 有效掩码

    valid_mask: np.ndarray          # (180,)
    gt_inside_margin: np.ndarray    # (180,)

    sample_valid: bool
```

建议额外缓存：

- 90 个原始多边形；
- 89 个交集多边形；
- Neural-IRIS 接口返回的 90 个原始区域及其对应中心信息；
- 89 个交集面积质心；
- 引导轨迹；
- 生成时使用的地图和障碍物版本；
- 失败区域及失败原因。

---

# 4. Gauge 映射：逐点局部凸区域约束

## 4.1 局部凸区域的半空间表示

第 \(i\) 个区域表示为：

\[
P_i=
\left\{
x\in\mathbb R^2:
a_{ij}^{T}x\leq b_{ij},
\quad j=1,\ldots,M_i
\right\}
\]

其中：

- \(a_{ij}\in\mathbb R^2\)：第 \(j\) 条边的外法向量；
- \(b_{ij}\)：边界参数；
- \(M_i\)：当前多边形的边数；
- \(c_i\)：当前区域的 Gauge 参考中心。

建议将所有法向量归一化：

\[
\|a_{ij}\|_2=1
\]

中心化边界距离：

\[
\boxed{
d_{ij}=b_{ij}-a_{ij}^{T}c_i
}
\]

要求：

\[
\boxed{
d_{ij}>0,\quad\forall j
}
\]

中心定义严格采用第 3.6 节的混合中心策略，不再重新求解几何中心。

## 4.2 Gauge 函数

对第 \(i\) 个局部凸区域定义：

\[
\boxed{
g_i(v)=
\max_{j=1,\ldots,M_i}
\frac{a_{ij}^{T}v}{d_{ij}}
}
\]

其中 \(v=x-c_i\)。

其几何含义：

\[
g_i(x-c_i)\leq1
\]

表示 \(x\) 位于凸区域内部或边界上。严格内部对应：

\[
\boxed{g_i(x-c_i)<1}
\]

## 4.3 正向 Gauge 映射

定义时变 Gauge 系数 \(\lambda\geq1\)。

第 \(i\) 个轨迹点的映射为：

\[
\boxed{
F_{P_i,\lambda}(z_i)
=
c_i+
\frac{z_i-c_i}
{1+\frac{g_i(z_i-c_i)}{\lambda}}
}
\]

其中：

- \(z_i\)：Gauge 映射前的潜空间坐标；
- \(F_{P_i,\lambda}(z_i)\)：映射后的物理空间坐标；
- \(c_i\)：该点对应凸区域的参考中心；
- \(\lambda\)：约束缩放系数。

当：

\[
\lambda\rightarrow+\infty
\]

有：

\[
F_{P_i,\lambda}(z_i)\rightarrow z_i
\]

映射近似恒等映射。

当：

\[
\lambda=1
\]

对于任意有限潜空间点，映射结果严格位于对应凸区域内部。

## 4.4 逆 Gauge 映射

对于物理空间点 \(x_i\)，若：

\[
g_i(x_i-c_i)<\lambda
\]

则逆映射为：

\[
\boxed{
F^{-1}_{P_i,\lambda}(x_i)
=
c_i+
\frac{\lambda}
{\lambda-g_i(x_i-c_i)}
(x_i-c_i)
}
\]

特别地，最终阶段：

\[
\lambda_{\mathrm{end}}=1
\]

要求：

\[
\boxed{
g_i(X_{\mathrm{GT},i}-c_i)<1
}
\]

即每个 GT 点必须严格位于其对应凸区域内部。

若 GT 点位于边界上，逆映射通常不存在有限解；若 GT 点超出区域，则不能直接构造对应的潜空间训练标签。

## 4.5 逐点 Gauge 映射

对于长度为 180 的轨迹，不使用一个全局多边形，而是逐点使用对应区域：

\[
Z=[z_1,\ldots,z_{180}]
\]

\[
\boxed{
X_i=F_{P_i,\lambda}(z_i),
\quad i=1,\ldots,180
}
\]

因此：

\[
X=F_{P,\lambda}(Z)
\]

表示 180 个局部 Gauge 映射组成的逐点映射。

所有轨迹点共享当前阶段的 Gauge 系数 \(\lambda\)，但每个点使用自己的多边形 \(P_i\) 和中心 \(c_i\)。

---

# 5. 时变 Gauge 系数调度

## 5.1 反向去噪索引

总扩散步数：

\[
K=100
\]

反向去噪迭代索引：

\[
n=0,\ldots,99
\]

DDPM 时间步：

\[
\boxed{t=99-n}
\]

| 反向迭代索引 \(n\) | DDPM 时间步 \(t\) | 阶段 |
|---|---|---|
| 0–9 | 99–90 | 前期引导 |
| 10–89 | 89–10 | 中期约束收缩 |
| 90–99 | 9–0 | 后期微调 |

在第 9 次反向迭代结束后，得到 \(t=90\) 对应的引导轨迹，并构建 180 个凸区域。从下一次迭代开始启用 Gauge 和 Polygon-FiLM。

## 5.2 五次 Smoothstep

中间 80% 阶段使用五次 Smoothstep。

定义：

\[
u=
\operatorname{clip}
\left(
\frac{n-10}{79},0,1
\right)
\]

平滑函数：

\[
\boxed{
S(u)=6u^5-15u^4+10u^3
}
\]

满足：

\[
S(0)=0,\quad S(1)=1
\]

\[
S'(0)=S'(1)=0
\]

\[
S''(0)=S''(1)=0
\]

## 5.3 Gauge 缩放系数

设有限初始缩放系数为 \(\lambda_{\max}\)，定义：

\[
\boxed{
\lambda(n)=
\begin{cases}
+\infty,&0\leq n<10\\
\lambda_{\max}^{1-S(u)},&10\leq n<90\\
1,&90\leq n<100
\end{cases}
}
\]

其中：

\[
u=\frac{n-10}{79}
\]

关键阶段：

\[
\lambda(10)=\lambda_{\max},\quad
\lambda(89)=1
\]

\[
\lambda(n)=1,\quad n\geq90
\]

代码中不需要真正计算无穷大：前 10 步直接跳过 Gauge 映射，从第 10 步开始使用有限 \(\lambda_{\max}\)。

## 5.4 \(\lambda_{\max}\) 的标定

不能任意指定一个非常大的数。

定义：

\[
G_{0.99}
=
Q_{0.99}\left(g_i(z_i-c_i)\right)
\]

统计样本应来自实际引导区域和阶段切换附近的相关轨迹状态。

映射的相对径向收缩比例为：

\[
\rho=
\frac{g_i(z_i-c_i)}
{\lambda+g_i(z_i-c_i)}
\]

如果希望 99% 分位处的相对径向收缩不超过约 1%，可采用：

\[
\boxed{\lambda_{\max}\geq99G_{0.99}}
\]

这只是初始标定规则，仍需要通过真实数据检查从恒等映射切换到有限 \(\lambda_{\max}\) 时的轨迹变化。


---

# 6. Time-Varying Gauge Coordinate Diffusion

## 6.1 核心思想

本方案不是在标准 DDPM/DDIM 每一步更新后直接投影轨迹，而是让每个去噪阶段拥有自己的 Gauge 坐标系。

物理空间 GT 轨迹保持不变：

\[
X_{\mathrm{GT}}
\]

但不同 Gauge 系数对应不同的干净潜空间标签：

\[
\boxed{
Z_0^{(t)}
=
F^{-1}_{P,\lambda_t}(X_{\mathrm{GT}})
}
\]

因此：

\[
Z_0^{(t)}\neq Z_0^{(t-1)}
\]

但：

\[
\boxed{
F_{P,\lambda_t}(Z_0^{(t)})
=
X_{\mathrm{GT}}
}
\]

这里的 \(F\) 和 \(F^{-1}\) 均为逐点局部 Gauge 映射。

## 6.2 训练：阶段相关的干净潜空间标签

训练时随机选择扩散时间步：

\[
t\sim\mathcal U(\{0,\ldots,99\})
\]

根据对应的反向迭代索引：

\[
n=99-t
\]

取得当前阶段的 \(\lambda_t\)。

当前阶段干净潜空间标签：

\[
\boxed{
Z_0^{(t)}
=
F^{-1}_{P,\lambda_t}(X_{\mathrm{GT}})
}
\]

当处于前期引导阶段时，Gauge 映射视为恒等映射：

\[
Z_0^{(t)}=X_{\mathrm{GT}}
\]

## 6.3 标准高斯加噪

采样：

\[
\boxed{
\epsilon_t\sim\mathcal N(0,I)
}
\]

噪声维度与轨迹潜变量一致：

\[
\epsilon_t\in\mathbb R^{180\times2}
\]

使用 DDPM 累积噪声系数：

\[
\boxed{
Z_t=
\sqrt{\bar\alpha_t}Z_0^{(t)}
+
\sqrt{1-\bar\alpha_t}\epsilon_t
}
\]

这里的 \(\epsilon_t\) 就是当前训练样本真实加入的噪声，也是网络监督标签。

## 6.4 Gauge 映射后的网络输入

将带噪潜空间状态映射到当前物理空间：

\[
\boxed{
X_t=F_{P,\lambda_t}(Z_t)
}
\]

网络接收：

- 当前 Gauge 映射后的带噪轨迹 \(X_t\)；
- 扩散时间步 \(t\)；
- 地图条件；
- 起点和终点条件；
- 当前 180 个局部凸区域的几何条件；
- 当前 Gauge 缩放编码与启用标志。后两者只进入新增 Polygon 条件分支，不进入原有 DiPPeR 条件路径。

网络预测：

\[
\boxed{
\hat\epsilon_t=
\epsilon_\theta\left(
X_t,t,O,s,g;\ E_P,r_{\lambda_t},m_P
\right)
}
\]

噪声预测损失：

\[
\boxed{
L_\epsilon=
\mathbb E
\left[
\|\epsilon_t-\hat\epsilon_t\|_2^2
\right]
}
\]

**噪声标签不进行 Gauge 映射。** 网络预测的是在构造 \(Z_t\) 时直接加入的潜空间高斯噪声。

## 6.5 为什么不同阶段的 \(Z_0\) 不会导致噪声标签错误？

每个训练样本都使用同一个阶段的 \(\lambda_t\) 构造：

\[
Z_0^{(t)}
\]

\[
Z_t=
\sqrt{\bar\alpha_t}Z_0^{(t)}
+
\sqrt{1-\bar\alpha_t}\epsilon_t
\]

因此：

\[
\boxed{
\epsilon_t=
\frac{
Z_t-\sqrt{\bar\alpha_t}Z_0^{(t)}
}{
\sqrt{1-\bar\alpha_t}
}
}
\]

网络输入和监督标签来自同一次样本构造，严格对应。

本方案不是使用一个固定 \(Z_0\) 定义单一标准 DDPM 前向链，而是学习一组由扩散阶段索引的条件加噪分布。

## 6.6 训练时的几何条件来源

训练数据中的凸区域与推理使用同一套几何条件生成流程：引导轨迹 → Neural-IRIS 接口 → 90 个有序原始凸区域 → 89 个相邻交集 → 补齐为 180 个区域；区域几何表示、中心、有效性信息及交集结果离线生成并缓存，训练时按样本读取。

**当前阶段的引导轨迹策略（有意保留）：** 训练数据构建未显式传入引导轨迹时，默认使用 GT 轨迹作为引导轨迹构造区域，同时 GT 轨迹仍是扩散模型唯一的监督目标。该策略是现阶段有意采用的实现，不判定为 GT 信息泄漏；`diagnostics["guide_is_gt"]` 记录实际使用的引导来源。推理阶段仍由当前模型完成前 10% 去噪后生成引导轨迹。

构造阶段遇到无效区域（Neural-IRIS 输出无效、区域不覆盖种子站点、复制区域无法验证覆盖性与地图安全性）时拒绝该样本，不生成伪造的安全条件。

---

# 7. 推理：去噪、Gauge 坐标切换与重新加噪

## 7.1 初始化

从最高噪声阶段开始：

\[
Z_{99}\sim\mathcal N(0,I)
\]

最高噪声阶段需要满足：

\[
\bar\alpha_{99}\approx0
\]

使初始化高斯噪声与训练最高噪声阶段的边缘分布近似匹配。

## 7.2 前 10%：无约束引导

前 10 步：

\[
\lambda=+\infty,\qquad m_P=0
\]

不启用凸区域映射和 Polygon-FiLM，执行原始 DiPPeR 的噪声预测过程。

在 \(t=90\) 阶段恢复干净轨迹估计：

\[
\hat Z_0^{(90)}
=
\frac{
Z_{90}-\sqrt{1-\bar\alpha_{90}}\hat\epsilon_{90}
}{
\sqrt{\bar\alpha_{90}}
}
\]

由于此阶段 Gauge 为恒等映射：

\[
X_{\mathrm{guide}}=\hat Z_0^{(90)}
\]

使用该引导轨迹调用项目适配的 Neural-IRIS 接口，取得 90 个原始凸区域及其对应中心；再按第 3.4–3.5 节构造 89 个相邻交集并补齐为 180 个区域。

## 7.3 当前阶段噪声预测

对于已经启用区域约束的阶段 \(t\)，先执行：

\[
X_t=F_{P,\lambda_t}(Z_t)
\]

再预测：

\[
\hat\epsilon_t=
\epsilon_\theta(X_t,t,O,s,g,P)
\]

## 7.4 恢复当前阶段干净潜变量

记：

\[
a_t=\sqrt{\bar\alpha_t},
\qquad
\sigma_t=\sqrt{1-\bar\alpha_t}
\]

则：

\[
\boxed{
\hat Z_0^{(t)}
=
\frac{Z_t-\sigma_t\hat\epsilon_t}{a_t}
}
\]

## 7.5 映射到物理空间

\[
\boxed{
\hat X_0=
F_{P,\lambda_t}(\hat Z_0^{(t)})
}
\]

此时得到当前阶段的物理空间干净轨迹估计。

## 7.6 转换到下一阶段 Gauge 坐标系

下一阶段使用 \(\lambda_{t-1}\)。

先执行逆映射：

\[
\boxed{
\hat Z_0^{(t-1)}
=
F^{-1}_{P,\lambda_{t-1}}(\hat X_0)
}
\]

理想情况下：

\[
F_{P,\lambda_{t-1}}
\left(
\hat Z_0^{(t-1)}
\right)
=
\hat X_0
\]

坐标系发生变化，但当前估计对应的物理空间轨迹保持不变。

## 7.7 在下一阶段重新加噪

采样新的独立标准高斯噪声：

\[
\boxed{
\xi_{t-1}\sim\mathcal N(0,I)
}
\]

构造下一阶段带噪状态：

\[
\boxed{
Z_{t-1}
=
\sqrt{\bar\alpha_{t-1}}
\hat Z_0^{(t-1)}
+
\sqrt{1-\bar\alpha_{t-1}}\xi_{t-1}
}
\]

这里使用新的独立噪声，不直接复用上一阶段预测的 \(\hat\epsilon_t\)。

## 7.8 最终输出

最终阶段：

\[
\bar\alpha_0=1,\qquad\lambda_0=1
\]

不再重新加噪。

输出：

\[
\boxed{
X_{\mathrm{final}}=F_{P,1}(Z_0)
}
\]

## 7.9 该采样策略的性质

本方案的阶段转移是：

\[
\boxed{
\text{噪声预测}
\rightarrow
\text{恢复干净潜变量}
\rightarrow
\text{Gauge 正向映射}
\rightarrow
\text{下一阶段 Gauge 逆映射}
\rightarrow
\text{重新加噪}
}
\]

它不是标准 DDPM 后验采样，也不是标准 DDIM 确定性更新。

每次重新加噪都会引入新的随机扰动。必须验证这种重采样是否会造成轨迹抖动、模式跳变和阶段误差累积。

---

# 8. Polygon Encoder：凸多边形几何编码

## 8.1 编码目标

将每个局部凸区域的几何结构编码为固定维度特征，并与 180 个轨迹时间位置一一对应。

不将所有多边形简单池化成一个全局向量，否则会丢失轨迹各位置对应的局部几何差异。

## 8.2 多边形边特征

第 \(i\) 个多边形：

\[
P_i=\{x:a_{ij}^{T}x\leq b_{ij}\}
\]

中心化距离：

\[
d_{ij}=b_{ij}-a_{ij}^{T}c_i
\]

每条边的输入特征：

\[
\boxed{
v_{ij}=[a_{ij,x},a_{ij,y},d_{ij}]
}
\]

中心单独输入：

\[
c_i=[c_{i,x},c_{i,y}]
\]

中心坐标应按照地图坐标范围进行归一化。距离特征也应采用统一地图尺度归一化。

## 8.3 Shared Edge MLP

所有边共享同一个 MLP：

\[
e_{ij}=\phi(v_{ij})
\]

推荐初始结构：

\[
\boxed{3\rightarrow64\rightarrow128}
\]

不同多边形的边数不同，因此采用 Padding，并通过有效边掩码排除填充位置。

## 8.4 Masked Pooling

分别计算：

\[
e_i^{\mathrm{mean}}
=
\operatorname{MaskedMean}(\{e_{ij}\})
\]

\[
e_i^{\mathrm{max}}
=
\operatorname{MaskedMax}(\{e_{ij}\})
\]

拼接中心坐标：

\[
[e_i^{\mathrm{mean}},
e_i^{\mathrm{max}},
c_i]
\]

经过最终投影 MLP：

\[
\boxed{
e_i=
\operatorname{MLP}
\left(
[e_i^{\mathrm{mean}},
e_i^{\mathrm{max}},
c_i]
\right)
}
\]

输出维度：

\[
\boxed{e_i\in\mathbb R^{128}}
\]

整个多边形序列编码为：

\[
\boxed{
E_P\in\mathbb R^{B\times180\times128}
}
\]

## 8.5 时间维度对齐

因为每个轨迹点已经有一个对应的凸区域，所以不需要再通过弧长插值将多边形序列重采样到轨迹长度。

直接使用：

\[
P_i\longleftrightarrow X_i
\]

得到长度为 180 的几何特征。

U-Net 的下采样与上采样阶段必须使用相同的索引关系：

| 网络位置 | 时间长度 | 几何特征长度 |
|---|---:|---:|
| Input | 180 | 180 |
| Encoder 1 | 180 | 180 |
| Encoder 2 | 90 | 90 |
| Bottleneck | 45 | 45 |
| Decoder 1 | 90 | 90 |
| Decoder 2 | 180 | 180 |

轨迹长度 180 能被 4 整除，适配两级时间维度下采样。

几何特征的下采样/上采样方式必须与 U-Net 的时间位置对应，不能仅仅因为张量形状相同就认为位置已经正确对齐。


---

# 9. Polygon-FiLM：将凸区域注入 Conditional U-Net 1D

## 9.1 新增旁路的职责

Polygon Encoder、Gauge Scale Encoder、Polygon Condition Fusion 和 Polygon-FiLM 组成一条独立的新增条件旁路。它们不替换、不扩展原有 DiPPeR 条件编码器，也不改变原始 U-Net 的层定义、通道数、残差连接或原始 FiLM。

新增旁路只做两件事：

1. 根据逐点凸区域特征和当前 Gauge 缩放编码，生成各个 U-Net 尺度所需的局部调制参数；
2. 在原始 U-Net 已有的多尺度特征接口处，将这些调制参数施加到对应特征上。

因此，主干仍按原有方式计算；新增旁路只提供额外的特征调制信号。

## 9.2 显式 Gauge 缩放系数条件输入：仅进入新增 Polygon 分支

**Gauge 缩放系数 \(\lambda_t\) 必须显式传递给模型，但只能进入本方案新增的 Polygon 条件分支。严禁将其拼接到原有 DiPPeR 的全局条件向量，也不得修改原有 `cond_encoder`、原始 FiLM 条件投影层或其输入维度。**

所有 180 个轨迹点在同一反向去噪阶段共享一个全局 \(\lambda_t\)。因此只需编码一次，再在新增 Polygon 分支中沿 180 个轨迹位置广播。每个位置的局部差异由对应的凸区域特征 \(e_i\) 表示。

### 缩放系数编码

不能直接把 \(+\infty\) 输入 MLP。采用归一化对数编码，并增加 Gauge 启用标志：

\[
\ell_\lambda(n)=
\begin{cases}
0,&0\leq n<10\\
\dfrac{\log\lambda(n)}{\log\lambda_{\max}},&10\leq n<100
\end{cases}
\]

\[
a_\lambda(n)=
\begin{cases}
0,&0\leq n<10\\
1,&10\leq n<100
\end{cases}
\]

其中 \(\ell_\lambda\in[0,1]\)。前 10 步的 \(\lambda=+\infty\) 不进行数值计算，以 \((\ell_\lambda,a_\lambda)=(0,0)\) 表示 Gauge 尚未启用。最终阶段虽然同样有 \(\ell_\lambda=0\)，但 \(a_\lambda=1\)，因此不会与无约束阶段混淆。

训练时若采样 DDPM 时间步 \(t\in\{0,\ldots,99\}\)，先转换为反向进度索引 \(n=99-t\)，再由调度函数计算 \(\lambda_t=\lambda(n)\)。推理时直接使用当前反向索引 \(n\)。训练和推理采用同一条缩放系数调度。

### Gauge Scale Encoder（新增分支内部）

将两个标量组成输入：

\[
r_\lambda=[\ell_\lambda,a_\lambda]\in\mathbb R^2
\]

通过独立 MLP 编码：

\[
\boxed{e_\lambda=\operatorname{MLP}_\lambda(r_\lambda)\in\mathbb R^{128}}
\]

初始结构采用：

\[
2\rightarrow64\rightarrow128
\]

使用 Mish 或 SiLU 激活。该编码器属于新增 Polygon 条件分支，不属于原始 DiPPeR 主干。

### 与 Polygon Encoder 融合

Polygon Encoder 输出：

\[
E_P\in\mathbb R^{B\times180\times128}
\]

Gauge Scale Encoder 输出：

\[
e_\lambda\in\mathbb R^{B\times128}
\]

仅在新增分支内部，将 \(e_\lambda\) 沿 180 个轨迹位置广播，并与局部几何特征融合：

\[
\widetilde E_\lambda=
\operatorname{Broadcast}_{180}(e_\lambda)
\in\mathbb R^{B\times180\times128}
\]

\[
\boxed{
E_{\mathrm{side}}=
\operatorname{PolygonConditionFusion}
\left(
\operatorname{Concat}[E_P,\widetilde E_\lambda]
\right)
\in\mathbb R^{B\times180\times128}
}
\]

融合结果只供新增的多尺度 Polygon-FiLM 调制头使用，不传入原有全局条件向量，不改变原有主干条件编码路径。

### 网络前向接口

模型前向接口显式接收 Gauge 条件，但由新增分支独立消费：

```python
noise_pred = policy(
    sample=x_t,
    timestep=t,
    obs_cond=obs_cond,             # 原始 DiPPeR 条件，保持原样
    polygon_features=E_P,          # 新增 Polygon 分支
    gauge_scale_code=ell_lambda,   # 新增 Polygon 分支
    gauge_active=a_lambda,         # 新增 Polygon 分支
    polygon_gate=m_P,              # 只控制新增 Polygon-FiLM
)
```

必须遵守以下数据流边界：

- 原始 DiPPeR 主干仍只接收仓库当前已有的 `sample`、`timestep` 和 `obs_cond` 等原始条件；其全局条件拼接方式保持原样。
- `gauge_scale_code` 和 `gauge_active` 只输入新增 Gauge Scale Encoder。
- `polygon_features` 只输入新增 Polygon Encoder。
- 两个编码结果只在新增 Polygon Condition Fusion 中融合，再由新增 Polygon-FiLM 生成多尺度调制参数。
- 不得把 \(e_\lambda\) 拼接到原有 `g_global`，不得扩展原有 `cond_encoder` 或原始 FiLM 投影层的输入维度。

这里的“全局 Gauge 条件”仅表示同一扩散阶段的 \(\lambda_t\) 对所有轨迹位置共享，不表示它要进入原有 U-Net 全局条件融合模块。

## 9.3 原始残差块保持不变

原始 Conditional Residual Block 的计算、原有条件 FiLM、第二个卷积块以及残差连接全部保持仓库现有实现，不在原始模块内部加入 Gauge 输入，也不改变其条件投影层。

原始网络产生的中间特征记为：

\[
h^{(s)}\in\mathbb R^{B\times C_s\times L_s}
\]

其中 \(s\) 表示已有 U-Net 特征尺度。新增旁路读取这些既有特征接口，并提供与其通道数和时间长度匹配的 Polygon-FiLM 参数。

## 9.4 新增 Polygon-FiLM 特征调制

新增分支根据融合后的局部条件特征 \(E_{\mathrm{side}}\)，为尺度 \(s\) 生成：

\[
(\gamma_P^{(s)},\beta_P^{(s)})=
H_P^{(s)}(E_{\mathrm{side}}^{(s)})
\]

在对应的既有特征接口处执行：

\[
\boxed{
h'^{(s)}=
(1+m_P\gamma_P^{(s)})\odot h^{(s)}
+m_P\beta_P^{(s)}
}
\]

其中：

- \(h^{(s)}\)：原始 DiPPeR 主干在该尺度产生的特征；
- \(\gamma_P^{(s)}\)、\(\beta_P^{(s)}\)：新增 Polygon 分支产生的调制参数；
- \(m_P\)：新增 Polygon-FiLM 的阶段门控。

调制后的 \(h'^{(s)}\) 继续送入原始网络后续计算。代码层面只允许在 U-Net 顶层 forward 中连接新增旁路，并在既有多尺度特征边界调用适配器（或使用等效的外部特征钩子）；不得进入原始 Residual Block 类内部改写其计算。该操作是新增旁路在既有特征接口处的附加调制，不是修改原始 Residual Block 的内部结构。

**禁止采用以下实现：**
- 将 Gauge 编码拼接进原始 `g_global`；
- 修改原始 `cond_encoder` 或原始 FiLM 条件投影层的输入维度；
- 将 Gauge 编码作为原始 Residual Block 的新增全局条件；
- 重写原始 Residual Block 来容纳 Gauge 输入；
- 改动原始 U-Net 的通道配置、层次结构或残差连接。

## 9.5 多尺度调制头

不同 U-Net 层的通道数不同，因此新增旁路使用与现有特征尺度对应的调制头。

| U-Net 位置 | 通道数 \(C\) | 调制头输出维度 |
|---|---:|---:|
| Encoder 1 | 256 | 512 |
| Encoder 2 | 512 | 1024 |
| Bottleneck | 1024 | 2048 |
| Decoder 1 | 512 | 1024 |
| Decoder 2 | 256 | 512 |

每个调制头输出 \(2C\) 个值，拆分为：

\[
\gamma_P^{(s)},\beta_P^{(s)}\in\mathbb R^{B\times C_s\times L_s}
\]

新增分支负责将 \(E_{\mathrm{side}}\) 对齐到对应尺度的时间长度。该对齐只作用于旁路特征，不改变主干的下采样和上采样操作。

## 9.6 零初始化

Polygon-FiLM 最终输出层采用零初始化：

\[
W_\gamma=W_\beta=0
\]

初始时：

\[
\gamma_P^{(s)}=0,\qquad\beta_P^{(s)}=0
\]

因此：

\[
\boxed{h'^{(s)}=h^{(s)}}
\]

新增旁路在初始化时不改变原始 DiPPeR 的特征值和输出。当前 \(m_P=0\) 时同样严格满足：

\[
\boxed{h'^{(s)}=h^{(s)}}
\]

原始主干参数和原有条件路径保持不变。

# 10. Gauge 系数与 Polygon-FiLM 门控联合调度

## 10.1 唯一的阶段门控定义

定义反向去噪进度索引为 \(n\in\{0,1,\ldots,99\}\)。其中 \(n=0\) 表示反向去噪开始，\(n=99\) 表示反向去噪结束。

Polygon-FiLM 的全局门控强度只定义一次：

\[
\boxed{
m_P(n)=
\begin{cases}
0,&0\leq n<10\\
S(u),&10\leq n<90\\
1,&90\leq n<100
\end{cases}
}
\]

其中：

\[
S(u)=6u^5-15u^4+10u^3
\]

\[
u=\frac{n-10}{79}
\]

因此：

- 前 10 步：\(m_P=0\)，关闭 Polygon-FiLM 几何调制；
- 中间 80 步：\(m_P\) 从 0 平滑增加到 1；
- 后 10 步：\(m_P=1\)，完整启用 Polygon-FiLM 几何调制。

## 10.2 由门控强度确定 Gauge 系数

\(m_P(n)\) 是唯一的阶段调度变量，Gauge 缩放系数 \(\lambda(n)\) 由它确定，不再单独定义第二个门控函数：

\[
\boxed{
\lambda(n)=
\begin{cases}
+\infty,&0\leq n<10\\
\lambda_{\max}^{\,1-m_P(n)},&10\leq n<100
\end{cases}
}
\]

其中 \(\lambda_{\max}>1\) 是进入约束阶段时的初始 Gauge 缩放系数。由此可知：

- 前 10 步：\(\lambda=+\infty\)，Gauge 映射退化为恒等映射；
- 进入中间阶段：\(m_P=0\)，\(\lambda=\lambda_{\max}\)；
- 中间阶段：随着 \(m_P\) 增大，\(\lambda\) 从 \(\lambda_{\max}\) 平滑减小到 1；
- 后 10 步：\(m_P=1\)，\(\lambda=1\)，保持最终约束强度。

代码中只实现上述 \(m_P(n)\) 分段函数，并由它计算 \(\lambda(n)\)；不要再实现反向计算的第二套调度函数。

每一步计算出 \(\lambda(n)\) 后，必须进一步计算 \(\ell_\lambda\) 和 \(a_\lambda\)，经新增分支内部的 Gauge Scale Encoder 得到 \(e_\lambda\)，再与 Polygon Encoder 的输出在 Polygon Condition Fusion 中融合。该信息只用于新增 Polygon-FiLM，严禁输入原有 U-Net 全局条件分支。

## 10.3 Polygon-FiLM 调制

最终调制公式保持为：

\[
\boxed{
h'=(1+m_P\gamma_P)\odot h+m_P\beta_P
}
\]

其中 \(m_P\) 是全局阶段门控，不等同于某个轨迹点的实际 Gauge 畸变程度。局部畸变还取决于该点相对于对应多边形中心的位置。

注意：\(m_P\) 只控制新增 Polygon-FiLM 的调制幅度；当前 Gauge 缩放系数通过第 9.2 节的 Gauge Scale Encoder 显式送入新增 Polygon 条件旁路，并与局部几何特征融合。不能省略该输入，也不能将其改接到原有 U-Net 全局条件分支。

---

# 11. 损失函数设计

**训练过程中只使用一个损失函数：潜空间噪声预测均方误差。** 不增加物理空间 GT 拟合损失、地图碰撞损失、轨迹平滑损失或其他辅助损失。

对于当前训练阶段 \(t\)，先根据该阶段对应的 Gauge 系数构造干净潜变量标签：

\[
Z_0^{(t)}=F^{-1}_{P,\lambda_t}(X_{\mathrm{GT}})
\]

再采样标准高斯噪声：

\[
\epsilon\sim\mathcal N(0,I)
\]

按照标准前向扩散公式构造带噪潜变量：

\[
Z_t=\sqrt{\bar\alpha_t}Z_0^{(t)}
+\sqrt{1-\bar\alpha_t}\,\epsilon
\]

将当前阶段的 Gauge 映射结果、扩散时间步和原始地图/起终点条件送入原有 DiPPeR 主干；同时将 Gauge 缩放编码与局部凸区域特征送入新增 Polygon 条件旁路。两条路径在既有 U-Net 多尺度特征接口处通过 Polygon-FiLM 汇合，得到：

\[
\hat\epsilon_t=
\epsilon_\theta\left(
F_{P,\lambda_t}(Z_t),t,\text{condition};
E_P,r_{\lambda_t},m_P
\right)
\]

唯一训练损失为：

\[
\boxed{
L=L_\epsilon=
\mathbb E_{X_{\mathrm{GT}},t,\epsilon}
\left[
\left\|\epsilon-\hat\epsilon_t\right\|_2^2
\right]
}
\]

其中监督标签就是构造当前带噪样本时使用的同一个 \(\epsilon\)，不对噪声标签进行 Gauge 映射。

**碰撞率、轨迹误差、平滑性和凸区域覆盖情况只作为验证与评估指标，不加入训练损失，也不参与反向传播。**

---

# 12. 关键数值与有效性约束

## 12.1 多边形有效性

每个区域必须满足：

- 半空间法向量有限；
- 法向量归一化；
- Gauge 中心严格位于区域内部；
- 所有中心化边界距离 \(d_{ij}>0\)；
- 区域有界且具有正面积；
- 多边形顶点顺序正确。

## 12.2 交集有效性

每个交集必须满足：

- 非空；
- 正面积；
- 非退化；
- 面积质心严格位于交集内部。

不允许将线段交集或点交集当作正常二维凸区域使用。

## 12.3 GT 逆映射有效性

对每个点检查：

\[
g_i(X_{\mathrm{GT},i}-c_i)<1
\]

并记录：

\[
\delta_i=
1-g_i(X_{\mathrm{GT},i}-c_i)
\]

当 \(\delta_i\) 接近零时，逆映射可能产生很大的潜空间坐标，应当统计最小 \(\delta_i\) 和逆映射放大系数。

## 12.4 推理阶段逆映射有效性

每次阶段切换都要检查：

\[
g_i(\hat X_{0,i}-c_i)<\lambda_{t-1}
\]

并记录：

- 最小逆映射分母；
- 最大逆映射放大系数；
- 潜空间坐标最大绝对值；
- 逆映射失败比例；
- 阶段切换前后的物理空间误差。

若预测轨迹超出下一阶段 Gauge 逆映射的有效域，不允许通过静默截断掩盖问题。

---

# 13. 今晚代码实施范围

本轮目标是按本文确定的结构完成代码，不扩展算法设计，不安排新的实验矩阵，也不要求额外设计一套测试体系。

## 13.1 必须完成的代码

1. 按项目现有适配方式调用 Neural-IRIS 接口；不修改接口内部实现。
2. 完成 90 个原始凸区域、89 个相邻交集、末端复制补齐为 180 个逐点区域的数据组织。
3. 完成逐点 Gauge 函数、正向映射、逆映射和批量映射。
4. 完成 Polygon Encoder。
5. 完成 Gauge Scale Encoder。
6. 完成 Polygon Condition Fusion：只在新增旁路内融合 Gauge 编码和逐点凸区域特征。
7. 完成多尺度 Polygon-FiLM，并连接到原有 U-Net 已有的特征接口。
8. 完成时变 \(\lambda(n)\)、\(m_P(n)\) 调度及训练时阶段相关潜变量构造。
9. 完成推理阶段的 Gauge 坐标切换与重新加噪流程。
10. 保持训练目标只有潜空间噪声预测 MSE。

## 13.2 原始网络保护要求

实现时以当前仓库中的原始 DiPPeR 网络为基准：

- 不改原有网络层定义、层次顺序、通道数和残差连接；
- 不改原有地图、起点、终点和时间步条件编码；
- 不改原有全局条件融合；
- 不改原有 `cond_encoder` 和原始 FiLM 条件投影层的输入维度；
- 不把 Gauge 编码或 Polygon 特征拼接进原始全局条件；
- 不重写原始 Conditional Residual Block；
- 只新增独立 Polygon 条件旁路，并在原有多尺度特征接口处施加 Polygon-FiLM 调制；
- 新增调制头零初始化，确保旁路初始时不改变原始网络输出。

## 13.3 本轮不做的工作

- 不启动训练；
- 不开展对比实验或参数搜索；
- 不新增复杂测试套件或大批测试用例；
- 不重构原始 DiPPeR；
- 不修改 Neural-IRIS 接口内部的椭圆预测和凸区域生成；
- 不增加任何辅助损失函数。

完成代码后，提供修改文件清单、关键实现位置和运行所需命令即可。若发现现有仓库接口与本文描述不一致，应以仓库真实接口为准，只做适配，不得臆造函数名或改写上游模块。

# 14. 实施顺序与代码修改范围

建议按照以下顺序实施，避免同时修改几何、扩散和网络主干导致问题难以定位。

## 阶段 A：数据与凸区域组织

1. 固定预训练 DiPPeR 前 10% 引导轨迹生成流程。
2. 按照项目现有适配方式调用 Neural-IRIS 接口，取得 90 个有序原始凸区域及对应中心信息；不修改接口内部椭圆预测和凸区域生成实现。
3. 计算 89 个相邻区域交集。
4. 按照 `A1, O1, A2, ..., O89, A90` 排列。
5. 末端复制 `A90`，补齐到 180 个区域。
6. 原始区域使用接口对应中心，交集区域使用面积质心。
7. 检查 180 个 GT 点与对应区域的覆盖关系。
8. 缓存接口结果、区域几何数据并生成可视化。

**阶段 A 不修改扩散网络，也不启动训练。**

## 阶段 B：Gauge 数学模块

实现独立的：

- Gauge 函数；
- 正向映射；
- 逆映射；
- 逐点批量映射；
- 有效域检查；
- 数值稳定性统计。

完成模块实现并直接接入现有训练数据流；本轮不扩展测试体系。

## 阶段 C：Polygon Encoder

实现：

- 半空间边特征提取；
- Shared Edge MLP；
- Masked Mean/Max Pooling；
- 中心特征拼接；
- 128 维区域特征；
- 180 个区域特征序列输出。

按现有数据结构完成特征编码与 Mask 处理，直接供新增 Polygon-FiLM 分支使用。

## 阶段 D：Polygon-FiLM

1. 原始 Conditional Residual Block 内部保持不变；
2. 新增独立 Polygon-FiLM 调制模块；
3. 从原有 U-Net 多尺度特征接口读取特征，并在接口处施加旁路调制；
4. 按多尺度通道数建立新增调制头；
5. 新增调制层零初始化；
6. 不修改原始 FiLM、原始条件投影层或主干层结构。

## 阶段 E：时变 Gauge 训练

实现：

- 100 步扩散时间调度；
- 10% / 80% / 10% 三阶段划分；
- 五次 Smoothstep；
- \(\lambda(n)\)；
- \(m_P(n)\)；
- Gauge Scale Encoder：将归一化 \(\log\lambda_t\) 与 Gauge 启用标志编码为新增 Polygon 旁路特征；
- 在新增 Polygon Condition Fusion 中融合 Gauge 编码与逐点 Polygon 特征；
- 阶段相关 \(Z_0^{(t)}\)；
- 标准高斯前向加噪；
- 潜空间噪声预测；
- 唯一训练目标为潜空间噪声预测 MSE，不添加辅助损失。

## 阶段 F：推理采样器

实现完整流程：

```text
初始化高斯噪声
      │
      ▼
前 10%：原始 DiPPeR 去噪
      │
      ▼
恢复引导轨迹
      │
      ▼
调用项目适配的 Neural-IRIS 接口
获取 90 个原始凸区域
      │
      ▼
构建 180 个逐点凸区域
      │
      ▼
中间 80%：
噪声预测
→ 恢复干净潜变量
→ 当前 Gauge 正向映射
→ 下一阶段 Gauge 逆映射
→ 独立高斯重新加噪
      │
      ▼
后 10%：λ=1，完整约束微调
      │
      ▼
最终物理空间轨迹
```

---

# 15. 当前方案的明确约定与非目标

## 15.1 已确定的设计

| 项目 | 当前方案 |
|---|---|
| 基础网络 | DiPPeR / Conditional U-Net 1D |
| 地图输入 | \(100\times100\times3\) |
| 轨迹点数 | 180 |
| Neural-IRIS 接口返回的原始凸区域数量 | 90 |
| 相邻交集数量 | 89 |
| 末端补齐 | 复制最后一个原始区域 |
| 最终凸区域数量 | 180 |
| 原始区域中心 | 接口返回的对应预测椭圆中心 |
| 交集区域中心 | 交集多边形面积质心 |
| Gauge 形式 | 基于凸多边形 Gauge 函数的径向映射 |
| 最终 Gauge 系数 | \(\lambda=1\) |
| 扩散步数 | 100 |
| 阶段划分 | 10% / 80% / 10% |
| Gauge 调度 | 五次 Smoothstep 对数调度 |
| 几何编码 | Shared Edge MLP + Masked Mean/Max |
| 几何特征维度 | 128 |
| 几何注入 | Polygon-FiLM |
| Gauge 系数网络条件 | Gauge Scale Encoder：归一化 \(\log\lambda\) + Gauge 启用标志，输出 128 维嵌入 |
| Gauge 系数注入位置 | 只进入新增 Polygon Condition Fusion，与逐点 Polygon 特征融合；不进入原有 U-Net 全局条件 |
| FiLM 形式 | \((1+m_P\gamma_P)\odot h+m_P\beta_P\) |
| 新增调制初始化 | 零初始化 |
| 噪声目标 | 潜空间高斯噪声 |
| 推理阶段切换 | Gauge 坐标切换后独立高斯重新加噪 |

## 15.2 本方案的职责边界与不采用的做法

1. 不在本方案中重新实现或修改 Neural-IRIS 内部的椭圆预测与凸区域生成逻辑，只调用项目已经适配的接口。
2. 不通过 Chebyshev Center 或最大面积内接椭圆优化重新计算原始区域中心，原始区域直接沿用接口对应中心。
3. 不对交集区域执行最大内接椭圆优化，交集中心使用多边形面积质心。
4. 不使用原始多边形顶点算术平均值作为交集中心。
5. 不再按区域长度分配 180 个轨迹点。
6. 不再进行额外的桥接区域生成。
7. 不将噪声标签进行 Gauge 映射。
8. 不把本方案的推理过程描述为标准 DDIM。
9. 不通过截断逆映射结果掩盖 GT 或预测轨迹超出有效域的问题。

## 15.3 本轮不安排的后续工作

训练效果、区域覆盖率、阶段重加噪稳定性和最终轨迹质量，留待代码完成并启动训练后再评估。本轮只完成代码实现，不要求今晚开展这些实验或补充测试方案。

# 16. 最终算法总结

## 16.1 几何数据构建

\[
\boxed{
\begin{aligned}
&\text{预训练 DiPPeR 生成引导轨迹}\\
\rightarrow\;&\text{调用项目适配的 Neural-IRIS 接口}\\
\rightarrow\;&90\text{ 个有序原始凸区域}\\
\rightarrow\;&89\text{ 个相邻交集}\\
\rightarrow\;&179\text{ 个有序区域}\\
\rightarrow\;&\text{末端复制}\\
\rightarrow\;&180\text{ 个逐点凸区域}
\end{aligned}
}
\]

## 16.2 中心定义

\[
\boxed{
c_i=
\begin{cases}
\text{对应预测椭圆的中心},&P_i\text{ 为原始区域}\\
\text{交集多边形面积质心},&P_i\text{ 为交集区域}\\
\text{最后一个椭圆中心},&P_i\text{ 为末端复制区域}
\end{cases}
}
\]

## 16.3 时变 Gauge 扩散

\[
\boxed{
Z_0^{(t)}
=
F^{-1}_{P,\lambda_t}(X_{\mathrm{GT}})
}
\]

\[
\boxed{
Z_t=
\sqrt{\bar\alpha_t}Z_0^{(t)}
+
\sqrt{1-\bar\alpha_t}\epsilon_t
}
\]

\[
\boxed{
X_t=F_{P,\lambda_t}(Z_t)
}
\]

## 16.4 网络结构

\[
\boxed{
\text{原始 DiPPeR（完全保留）}
+
\text{新增 Polygon 条件旁路：Gauge Scale Encoder}
+
\text{Polygon Encoder}
+
\text{Polygon Condition Fusion}
+
\text{Polygon-FiLM}
}
\]

\[
\boxed{
h'=(1+m_P\gamma_P)\odot h+m_P\beta_P
}
\]

## 16.5 推理阶段

\[
\boxed{
\begin{aligned}
Z_t
&\rightarrow\hat\epsilon_t\\
&\rightarrow\hat Z_0^{(t)}\\
&\rightarrow F_{P,\lambda_t}(\hat Z_0^{(t)})\\
&\rightarrow F^{-1}_{P,\lambda_{t-1}}(\hat X_0)\\
&\rightarrow Z_{t-1}\text{（独立高斯重新加噪）}
\end{aligned}
}
\]

最终在：

\[
\boxed{\lambda_{\mathrm{end}}=1}
\]

下输出物理空间轨迹。

**整个方法的核心分工是：项目适配的 Neural-IRIS 接口负责提供局部凸安全区域，当前方案负责区域交集与 180 点序列组织；Gauge 负责逐点约束映射；Gauge Scale Encoder 与 Polygon Encoder 只在新增 Polygon 条件旁路内融合，再由 Polygon-FiLM 在原有 U-Net 多尺度特征接口处施加调制。原始 DiPPeR 的全局条件融合、`cond_encoder`、原始 FiLM 和主干层结构全部保持不变。时变坐标切换负责在去噪过程中逐步收紧约束。**
