# iris_region 库说明

## 1 定位

`iris_region` 把 Neural-IRIS 里的两套凸安全区域算法整理成一个库：给一张占据栅格和一个
station，返回一个椭圆加一组半空间，也就是规划器能直接吃的凸多边形。库对外只暴露一个几何
输出类型 `Region`，两套算法共用几何、栅格、射线、半空间与度量四个公共模块，各自保留自己
的模型、特征、损失、配置与训练入口。

版本号写在 `iris_region.__version__`（当前 1.1.0）。除了主项目
（`src/safety_diffusion/sampling/ray_iris_adapter.py` 默认后端）之外，任何需要世界坐标
凸约束的下游都可以直接用它，不必再碰旧的 `src/neural_iris`。

## 2 目录

```text
iris_region/                    项目目录
├── iris_region/                包本体
│   ├── __init__.py             load_predictor / Region / RegionError / ALGORITHMS
│   ├── common/                 ellipse raster rays halfspaces metrics（两套算法共用）
│   ├── free_center/            model.py config.json train.py
│   ├── ray_center/             features.py model.py loss.py config.json train.py
│   ├── region.py               唯一几何输出类型
│   ├── predictor.py            Predictor 与 load_predictor
│   ├── accelerate.py           分块、射线线程池、轨迹切 patch、half precision 开关
│   └── cli.py                  四个子命令
├── models/                     free_center.pth  ray_center.pth（冻结权重）
├── tools/                      build_dataset / build_ray_features / visualize_dataset
│                               build_vendored_snapshot（生成第三方快照）
├── docs/                       library.md  ray_experiment_report.md  ray_contract.md
├── data/                       iris-dataset（数据集与 splits）与 ray-cache（sdf/rays 侧车）
└── tests/                      test_common / test_free_center / test_ray_center / test_predictor
```

`third_party/iris_region` 是工作区实际运行的部署副本：从 `dist/` 里的 wheel 解出的完整
`iris_region` 包，由主项目的 `ray_iris_adapter.py` 导入。与它并列的 `third_party/ray_iris`
是冻结的 ray 单算法参照快照，由 `tools/build_vendored_snapshot.py` 从本项目生成，只带
`common/*`、`ray_center/model.py`、`ray_center/features.py` 与 `region.py`，权重文件名保持
`ray_ellipse_net_safe.pth`；`--check` 只报告漂移不写盘。

## 3 两套算法怎么选

两套算法的输入、输出和配置结构一样，区别只在椭圆中心怎么来：

- `free_center` 从占据 patch 直接回归中心偏移 $(\Delta x, \Delta y)$，输出
  $[dx, dy, a, b, \sin\theta, \cos\theta]$。
- `ray_center` 过 patch 中心打 32 条射线，每条射线上按可用长度放一个候选中心
  $q_j = O + \alpha\, d_{\mathrm{eff},j}\, u_j$，网络给每个候选一个分数 $\pi_j$，最终中心取
  $q_{\arg\max \pi}$。中心因此永远落在射线上，而且射线长度已经扣掉 1 cell 余量。

同一套测试集（11,986 个样本，$\arg\max$ 解码，精确椭圆-障碍判据）上的实测：

| 算法 | 权重 | 中心安全率 | IoU | 中心误差 | 轴误差 | 角误差 | 碰撞率 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `free_center` | `models/free_center.pth` | 99.98% | 83.34% | 2.53 px | 1.61 px | 8.48° | 16.84% |
| `ray_center` | `models/ray_center.pth` | 100.00% | 79.00% | 3.84 px | 1.70 px | 9.33° | 20.57% |

选择建议：

- 中心绝不能落在障碍里就用 `ray_center`。这是构造保证，不依赖训练，也不需要事后过滤。
- 更看重与标签椭圆的贴合度就用 `free_center`：IoU 高 4.34 个百分点，中心误差低 1.31 px。
  代价是有 0.02% 的中心落在障碍上，且没有任何机制拦住它。
- `ray_center` 还能再开安全过滤（`decode = "safety_filter"`）：32 个候选逐个做精确相交
  判据，挑无碰撞候选里 $\pi$ 最大的那个。碰撞率从 20.57% 降到 6.23%，IoU 反而升到 79.60%，
  代价是每样本 3.04 ms（约等于 20 次前向）。默认关闭。

## 4 配置

每个算法一个配置文件，键不共享：

`free_center/config.json`

| 键 | 含义 |
| --- | --- |
| `patch_size` | 输入 patch 边长，默认 128 |
| `checkpoint` | 冻结权重，相对项目目录 `iris_region/` 或绝对路径 |
| `accelerate.batch_size` / `ray_workers` / `half_precision` | 见第 5 节 |
| `train.*` | 训练超参（100 轮、批 512、学习率 $3\times10^{-4}$、AMP、loss 权重） |

`ray_center/config.json`

| 键 | 含义 |
| --- | --- |
| `patch_size` / `num_rays` / `origin` | 128 / 32 条射线 / 射线原点 (64, 64) |
| `ray_margin_cells` | 射线可用长度扣掉的余量，默认 1.0 cell，必须与训练特征一致 |
| `decode` | `argmax`（默认）或 `safety_filter` |
| `checkpoint` | 冻结权重 `models/ray_center.pth` |
| `accelerate.*` | 同上 |
| `train.*` | 200 轮、批 128、学习率 $3\times10^{-4}$、翻转增强、loss 权重与采样尺度 |

也可以不走文件，直接在 `load_predictor` 里覆盖：
`load_predictor(algorithm="ray_center", device="cuda", batch_size=80, half_precision=True)`。

## 5 加速模式

三个开关都在 `accelerate` 段，口径是 80 个 station 一次调用（320×320 测试地图、
0.25 m/cell、crop 2.0 m、CPU）：

| 开关 | 作用 | 实测 |
| --- | --- | --- |
| `batch_size` | 网络一次前向的样本数，默认 256 | 有效。批 80 对逐条 CPU 1.63 倍（全流程 101.6 → 165.6 station/s），只算网络 1.67 倍（104.4 → 174.2），那是引入批处理时的口径；256 个随机 patch 上默认 256 比批 64 快 1.10 倍（1.20 s 对 1.32 s）。GPU 上阶段一测得 2.2 到 2.9 倍 |
| `ray_workers` | 射线投射的多线程数，默认 1 | 实测无效。单开 8 线程只有 0.97 倍（98.4 station/s），与批处理叠加是 1.56 倍，比只开批处理还低。`cast_rays` 是 NumPy 标量计算，线程切换与结果拷贝的开销把并行收益吃掉了，所以默认串行 |
| `half_precision` | CUDA 上启用 `torch.autocast(float16)` | 收益有限。阶段一在 GPU 上量到的差别在噪声量级，只有算子被显存带宽卡住时才划算。CPU 上它无论如何都不生效，因为 `autocast_context` 只对 cuda 设备打开，默认值也是 `false` |

射线投射在这条路径里占比很小：逐条与批量的全流程差距几乎全部来自网络前向，所以想提速先调
`batch_size`，其次换 GPU。

`predict_trajectory` 自己会切 patch（双线性重采样、地图外按障碍处理），一次调用返回
$N$ 个 `Region`，主项目 `gauge_dataset.py` 的 80 station 用法就是这一条。

## 6 命令行

四个子命令，都在项目目录 `iris_region/` 下执行。要从别处导入这个包，把项目目录
`iris_region/` 加进 `PYTHONPATH`（不是它的父目录，否则 `import iris_region` 只命中项目目录这个
没有 `__init__.py` 的命名空间包）：

```bash
# 1 预测：给数据集里的前 4 个 patch 各出一个 Region
python -m iris_region predict --algorithm ray_center \
    --dataset data/iris-dataset/splits/test_iris.npz --limit 4

# 2 训练：转调该算法自己的 train.py，超参与权重路径全在 --config 里
python -m iris_region train --algorithm ray_center \
    --config iris_region/ray_center/config.json

# 3 评估：用共享度量算中心/轴/角误差、IoU、碰撞率、中心安全率
python -m iris_region evaluate --algorithm free_center --split test --limit 200

# 4 基准：逐条 vs 批量 vs 射线线程的 station/s
python -m iris_region benchmark --algorithm ray_center --stations 80 --repeat 1
```

`predict` 与 `evaluate` 还会打印 `predictor.describe()`（算法、权重、设备、批大小、
线程数、half precision、解码方式）。`train` 是薄封装：epoch 数、checkpoint 与 log 目录都从
配置的 `train` 段读，想跑 1 轮就把 `train.epochs` 改成 1，并把
`train.checkpoint` / `train.log_root` 指到临时目录，别覆盖冻结权重。

## 7 Region 字段

| 字段 | 类型 | 含义 |
| --- | --- | --- |
| `algorithm` | str | `free_center` 或 `ray_center` |
| `center_metres` | (2,) | 椭圆中心，世界坐标米 |
| `semi_axis_major_metres` / `semi_axis_minor_metres` | float | 半长轴与半短轴，已按长度排序，调用方不必知道标签里谁大谁小 |
| `angle_rad` | float | 半长轴方向角 |
| `halfspaces` | (`A` (m,2), `bias` (m,)) | 权威边界，$A x \le bias$，两侧都是米，可直接进 QP |
| `vertices_metres` | (k,2) 或 None | 多边形顶点，退化时为 None |
| `station_inside` | bool | station 是否满足全部半空间 |
| `area_square_metres` | float | 多边形面积，顶点退化时为 0.0 |
| `center_cells` / `semi_axis_*_cells` | (2,) / float | 同一套量的 patch 栅格版本，省掉手工换算 |

`region.contains(points_metres)` 返回逐点半空间判定；`region.as_dict()` 给 JSON 用的
标量摘要。

## 8 单位约定

- `crop_metres` 是**半宽**：crop 2.0 m 表示取 $4\times4$ m 的窗口再重采样到
  `patch_size`。per-cell 尺度因此是 $2 \times \text{crop\_metres} / \text{patch\_size}$，
  station 正好落在 patch 坐标 `patch_size / 2` 上。
- `predict_regions` 的输入是已经切好的 patch，没有米制信息，所以它按 1 cell = 1 m 输出：
  `center_metres` 就是 patch 格坐标，`halfspaces` 的单位也是格。要米制就用
  `predict_trajectory`，或者自己按 `make_region(..., metres_per_cell=...)` 换算。
- 名字后缀即单位：`_cells` 是格，`_metres` 是米，`_rad` 是弧度，`_square_metres` 是平方米，
  没有后缀的就是无量纲比值。
- 半空间行向量是单位长度，所以 $bias$ 直接就是该方向上的米制距离，缩放不影响法向。

## 9 已知限制

1. `ray_center` 的中心只能落在 32 条射线上。标签中心偏离射线的分量永远不可达，测试集上的
   可达下界均值是 0.83 px，这解释了它比 `free_center` 高出的中心误差，靠训练消不掉。
2. `free_center` 的中心安全率是 99.98% 而不是 100%，剩下的 0.02% 需要在规划侧兜住。
3. 半空间由贪心剥离构造：先放四条 patch 边界，再按二次型距离从近到远逐个障碍边界点加一个
   分离面，仍然可达的面被裁掉。面数随障碍像素增长，128×128 patch 上从 4 个到几十个不等，
   QP 规模要按面数预留。
4. 顶点有两条路：`make_region` 走 `scipy.spatial.HalfspaceIntersection` 加凸包，批量路径
   （`build_regions`、`predict_regions`、`predict_trajectory`）走 `vertices_from_halfspaces_batch`，
   对半空间两两求交、筛可行点、按质心角排序成环。两者顶点集合与面积差在 $10^{-12}$ 量级，
   但在 CPU 上 256 个区域是 0.005 s 对 0.28 s。退化时 `vertices_metres` 为 None、
   `area_square_metres` 为 0，调用方必须处理这种情况；`halfspaces` 仍然是可用的。
5. crop 的边界一律按障碍处理，所以 Region 不会越出 crop。station 必须落在 crop 内部，
   贴着地图边界的 station 会得到一个由边界墙围住的区域。
6. 两套网络都只在 128×128、二值障碍、1 cell 粒度的数据上训练过。换分辨率、换 patch 尺寸或
   喂浮点占据概率都会偏离训练分布，正确做法是改 crop 重采样，而不是改输入尺度。
7. 训练依赖 `data/iris-dataset/splits`；`ray_center` 还依赖 `data/ray-cache` 里的
   sdf 与 rays 侧车特征，缺了它 `tools/build_ray_features.py` 要重跑一次。
8. 依赖是 numpy、torch、torchvision（主干是 `resnet18`）加 scipy（单区域顶点与重采样时用到）。
   批量路径不需要 scipy，删除依赖只影响 `make_region` 与 `predict_trajectory` 的重采样。
9. 训练脚本与库都不再保存逐轮权重，只保留 best 与（微调时的）last：`free_center/train.py`
   只在验证损失刷新时写 `models/free_center.pth`；`ray_center/train.py` 同样只写 best，
   另按 `train.save_every` 每若干轮覆盖一份 `models/ray_center_last.pth`，中间 epoch 的
   权重不再落盘。
10. `ray_workers` 实测无收益，瓶颈在 NumPy 的半空间构造与射线计算这条串行标量路径：多加线程
    只增加线程切换与结果拷贝的开销。提速要调 `batch_size`。

## 10 相关文档

- `docs/ray_experiment_report.md`：射线中心改造的实验报告，含训练曲线、诊断实验与全套数字。
- `docs/iris_region_contract.md`：冻结的目录、命名与接口约定。
