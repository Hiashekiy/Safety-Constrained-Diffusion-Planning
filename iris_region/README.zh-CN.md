# iris_region（安全区域生成库）

[English](README.md) | **中文**

面向局部轨迹规划的快速无障碍凸区域生成。

`iris_region` 源自 Neural-IRIS 的椭圆安全区域工作，把原先散在这个项目里的两套区域算法整理成
一个库。给一张 128×128 的局部占据 patch 和一个 station，它返回内接椭圆与一组分离半空间，也
就是可以直接当线性安全约束用的凸区域

$$\mathcal{P}=\{x\in\mathbb{R}^2 \mid Ax\le b\}$$

全部是世界坐标米制。经典 IRIS 式的在线迭代被一次网络前向加一次解析半空间构造替代，所以一个
区域的开销是毫秒而不是一轮优化。

完整说明见 [`docs/library.md`](docs/library.md)，实验报告见
[`docs/ray_experiment_report.md`](docs/ray_experiment_report.md)。

## 输出什么

| | |
| --- | --- |
| 输入 | 一张 128×128 占据 patch（1 = 障碍），或一整张占据地图加 $N$ 个 station 位置 |
| 输出 | 每个 station 一个 `Region`：中心、两个半轴、朝向、半空间 $(A, b)$（$Ax\le b$）、多边形顶点、面积、`station_inside` |
| 算法 | `free_center`（直接回归中心）与 `ray_center`（中心约束在 32 条射线之一上） |
| 单位 | 一律米制，同时给出 patch 栅格版本，调用方不必自己换算 |
| 运行 | CPU 或 CUDA，批大小、线程数与半精度三个开关写在同一段配置里 |

## 目录

```text
iris_region/                    项目目录
├── iris_region/                包本体：common/ free_center/ ray_center/ region.py
│                               predictor.py accelerate.py cli.py
├── models/                     free_center.pth  ray_center.pth
├── tools/                      build_dataset.py  build_ray_features.py  visualize_dataset.py
│                               build_vendored_snapshot.py
├── docs/                       library.md  ray_experiment_report.md  ray_contract.md
├── data/                       iris-dataset（patch、标签、splits）与 ray-cache（sdf、rays 侧车）
└── tests/                      test_common  test_free_center  test_ray_center  test_predictor
```

## 环境安装

`third_party/iris_region/` 不在这个树里：它是工作区实际运行的部署副本，内容是从打包好的
wheel（`dist/iris_region-1.1.0-py3-none-any.whl`）解出的 `iris_region` 包，由
`src/safety_diffusion/sampling/ray_iris_adapter.py` 导入。与它并列的 `third_party/ray_iris/`
是冻结的单算法参照快照，由 `tools/build_vendored_snapshot.py` 生成，`--check` 只报告漂移不写盘。

本文所有测量都在 Python 3.10 下完成。命令都在项目目录 `iris_region/` 下执行。要从别处导入
这个包，请把项目目录 `iris_region/` 加进 `PYTHONPATH`，而不是它的父目录：里层同名的
`iris_region/` 子目录才是包本体，加父目录只会让 `import iris_region` 命中项目目录这个没有
`__init__.py` 的命名空间包，拿不到 `load_predictor`。

```bash
pip install -r requirements.txt
```

`requirements.txt` 里列了 numpy、scipy、matplotlib、tqdm、opencv-python、torch、torchvision、
cvxpy 与 osqp。库本身只需要四项：**numpy、torch、torchvision**（主干是 `resnet18`）与
**scipy**。批量路径用自带的成对求交求多边形顶点，scipy 只在单区域构造函数 `make_region` 里用。matplotlib、tqdm、cvxpy、osqp 属于数据工具。CUDA 版本从官方 index
安装：

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
```

## 安装与使用

`pyproject.toml` 里的分发名是 `iris-region`，导入名仍是 `iris_region`。把 `dist/` 下的 wheel 装进
任意环境即可，装好之后从任何目录都能导入：

```bash
pip install dist/iris_region-1.1.0-py3-none-any.whl
iris-region --help
```

wheel 里带了 `iris_region/assets/models/free_center.pth` 与 `iris_region/assets/models/ray_center.pth`，
两份共 86 MB，所以装好的副本不依赖仓库目录。数据集不进包：`data/` 不会出现在产物里，`tests/` 也不进。
声明的依赖是 numpy、torch、torchvision 与 scipy。

```python
import iris_region

predictor = iris_region.load_predictor("ray_center")
regions = predictor.predict_trajectory(occupancy, stations, resolution_metres_per_cell=0.25)
print(predictor.describe()["checkpoint_source"])  # 用包内权重时为 "package"
```

装好之后命令行同样可用，走 `iris-region` 脚本或 `python -m iris_region`：

```bash
python -m iris_region predict --algorithm free_center --dataset patches.npz --limit 4
```

### 权重解析顺序

`iris_region.assets.resolve_weights` 按顺序试四个来源，命中的那个写进 `describe()` 的
`checkpoint_source`：

1. `load_predictor` 或 `Predictor` 的 `checkpoint=` 参数，
2. 环境变量 `IRIS_REGION_FREE_CENTER_CHECKPOINT` 或 `IRIS_REGION_RAY_CENTER_CHECKPOINT`，按算法取一个，
3. 包内资产 `iris_region/assets/models/*.pth`，
4. 源码检出里的 `models/*.pth`，安装后的 wheel 里没有这一层。

四处都找不到时抛 `RegionError`，消息里写清该传哪个参数、该设哪个变量。要把装好的副本指向别处训练的权重：

```bash
export IRIS_REGION_RAY_CENTER_CHECKPOINT=/data/runs/ray_center.pth   # bash
$env:IRIS_REGION_RAY_CENTER_CHECKPOINT = "D:\runs\ray_center.pth"   # PowerShell
```

## 快速开始

四个子命令都是库的薄封装：

```bash
# 预测：测试集前 4 个 patch，每个出一个 Region
python -m iris_region predict --algorithm ray_center \
    --dataset data/iris-dataset/splits/test_iris.npz --limit 4

# 训练：转调该算法自己的 train.py，超参全在 --config 里
python -m iris_region train --algorithm ray_center \
    --config iris_region/ray_center/config.json

# 评估：用共享度量在一个 split 上打分
python -m iris_region evaluate --algorithm free_center --split test --limit 200

# 基准：逐条与批量的 station/s
python -m iris_region benchmark --algorithm ray_center --stations 80 --repeat 1
```

在自己的代码里调用：

```python
from iris_region import load_predictor

predictor = load_predictor(algorithm="ray_center", device="cpu")

# patches: (N, 128, 128) uint8，1 表示障碍。每个 patch 一个 Region，单位是 patch 栅格。
regions = predictor.predict_regions(patches)   # 默认一次前向 256 个

# 也可以直接给整张地图与 N 个米制 station：内部切 patch、批量推理、换算回米制
regions = predictor.predict_trajectory(occupancy, positions_metres,
                                       resolution_metres_per_cell=0.25,
                                       crop_metres=2.0, batch_size=80)

for region in regions:
    A, b = region.halfspaces        # 米制，A @ x <= b，每行一个不等式
    print(region.center_metres, region.semi_axis_major_metres, region.area_square_metres)
```

`crop_metres` 是**半宽**：2.0 表示取 $4\times4$ m 窗口重采样到 128 格，所以一格是
$2 \times 2.0 / 128$ m。`predict_regions` 收到的是已经切好的 patch，没有米制信息，因此按
1 格 = 1 m 输出；要米制就用 `predict_trajectory`。

## 两套算法怎么选

两套算法共用输入、输出类型、几何代码与配置结构，区别只在椭圆中心怎么来。

- `free_center` 直接回归中心偏移 $(\Delta x, \Delta y)$，输出
  $[dx, dy, a, b, \sin\theta, \cos\theta]$。
- `ray_center` 过 patch 中心打 32 条等角射线，每条按可用长度放一个候选中心
  $q_j = O + \alpha\, d_j\, u_j$，其中 $d_j = \mathrm{clamp}(r_j - 1, 0)$；网络给候选打分
  $\pi_j$，最终取 $q_{\arg\max\pi}$。中心因此永远落在自由格上，这是构造保证，与训练无关。

同一套 11,986 样本测试集、$\arg\max$ 解码、同一套精确椭圆-障碍判据下的实测：

| 算法 | 权重 | 中心安全率 | IoU | 中心误差 | 轴误差 | 角误差 | 碰撞率 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `free_center` | `models/free_center.pth` | 99.98% | 83.34% | 2.53 px | 1.61 px | 8.48° | 16.84% |
| `ray_center` | `models/ray_center.pth` | 100.00% | 79.00% | 3.84 px | 1.70 px | 9.33° | 20.57% |

- 中心绝不能落在障碍里就用 `ray_center`。这是结构性保证，不依赖训练，也不需要事后过滤。
- 更看重与标签椭圆的贴合度就用 `free_center`：IoU 高 4.34 个百分点，中心误差低 1.31 px；
  代价是有 0.02% 的中心不安全，且没有机制拦住它。
- `ray_center` 还能再开精确安全过滤（配置里 `decode = "safety_filter"`）：32 个候选逐个
  与障碍做精确判据，挑无碰撞候选里 $\pi$ 最大的。碰撞率从 20.57% 降到 6.23%，IoU 升到
  79.60%，代价是 CPU 上每样本 3.04 ms。默认关闭。

## 加速模式

三个开关都在各算法配置的 `accelerate` 段：

| 开关 | 作用 | 实测 |
| --- | --- | --- |
| `batch_size` | 一次前向的样本数，默认 256 | 有效：80 station、CPU 上全流程从 101.6 升到 165.6 station/s（1.63 倍），那是引入批处理时的口径。256 个随机 patch、CPU、两次取快：默认 1.20 s，批 64 是 1.32 s（1.10 倍）。阶段一在 GPU 上测得 2.2 到 2.9 倍 |
| `ray_workers` | 射线投射线程数，默认 1 | 无效：单开 8 线程是 0.97 倍，与批处理叠加是 1.56 倍，低于只开批处理。`cast_rays` 是 NumPy 标量计算，线程开销把收益吃掉了，所以默认串行，开关只留给实验 |
| `half_precision` | CUDA 上开 `torch.autocast(float16)` | 收益有限：阶段一量到的差别在噪声量级。CPU 上永远不生效，`autocast_context` 只对 cuda 打开，默认值也是 `false` |

先调 `batch_size`。射线投射在 80 station 的调用里占比很小，批量的收益来自网络。

## Region 与单位约定

`Region` 把同一套几何存两遍：给规划器用的 `center_metres`、`semi_axis_major_metres`、
`semi_axis_minor_metres`、`angle_rad`、`halfspaces`、`vertices_metres`、
`area_square_metres`，以及给 patch 坐标系用的 `center_cells`、`semi_axis_major_cells`、
`semi_axis_minor_cells`。半轴按长度排好序，所以不管训练标签用哪种约定，
`semi_axis_major_metres` 一定是较长的那条。`halfspaces` 是权威边界，行向量是单位长度，
因此 `bias` 直接就是米制距离。逐字段说明与单位规则见
[`docs/library.md`](docs/library.md)。

## 数据、权重与部署快照

- `data/iris-dataset/` 里有 `full_iris_dataset.npz`、`filtered_iris_dataset.npz` 与三份
  splits；`data/ray-cache/` 里是 `ray_center` 训练要读的 sdf 与 rays 侧车特征。这两份是
  固定资产，所以过滤与划分脚本已经删除。
- `models/free_center.pth` 与 `models/ray_center.pth` 是两个冻结权重。四个中间训练快照在
  确认内容已被这两份承载（md5 一致）之后删除。
- 训练脚本与库都不再保存逐轮权重：只写 best，另外 `ray_center/train.py` 每
  `train.save_every` 轮覆盖一份 `last` 快照，微调留下的就是这一份。
- `third_party/iris_region/` 是主项目通过
  `src/safety_diffusion/sampling/ray_iris_adapter.py` 导入的部署副本，内容就是 wheel 里的包；
  换版本要重新解包，不要就地改文件。
- `third_party/ray_iris/` 是冻结的 ray 单算法参照快照，几何测试仍然导入它的 `rays` 模块，
  因此保留。它是生成的，不要手改：

```bash
python tools/build_vendored_snapshot.py           # 重新生成
python tools/build_vendored_snapshot.py --check   # 只报告漂移
```

  适配层默认后端是 `ray_iris`；`GAUGE_IRIS_BACKEND=neural_iris` 仍然选旧后端，它会解析到
  `third_party/Neural-IRIS`。生成后的快照在 20 个 station 上的输出与生成前逐位一致，半空间
  面数也一致。

## 射线初始化中心：结论与限制

完整推导、公式与归因见 [`docs/ray_experiment_report.md`](docs/ray_experiment_report.md)。
上面的表是汇总，下面这些是随之而来的结论。

- 两行射线算法的中心安全是结构性的：射线长度已截到自由空间并扣掉 1 cell 余量，所以与训练
  无关。基线是 99.98%，不是 100%。
- 安全微调从 200 轮权重出发再训 40 轮，学习率 $5\times10^{-5}$，`lambda_coll` 从 2 提到 5、
  `w_area` 从 0.05 降到 0.02。它换来 10.09 个百分点的碰撞率下降（30.66% 到 20.57%），
  代价是 IoU 低 1.68 个百分点（80.68% 到 79.00%）与中心误差高 0.31 px（3.53 px 到 3.84 px）。
- 可选过滤把报告口径的碰撞率从 20.57% 降到 6.23%，IoU 从 79.00% 升到 79.60%，
  `feasible=True` 占 93.77%。它下不去候选集的地板：747 个测试样本的 32 个候选全部相交，
  这正好就是它仍然报出的碰撞率。
- 过滤是逐样本 Python 循环：全测试集 36.49 s，折合 3.04 ms/sample，而前向是
  0.1493 ms/sample。放进闭环之前先向量化。
- 中心误差 3.84 px，而可达下界是 0.83 px，即标签中心到最近射线的垂直距离均值。射线初始化
  用一个可证明的中心安全保证换来了中心精度损失，这部分差距靠训练消不掉。
- `ray_workers` 实测无收益：单开 8 线程是 0.97 倍，与批处理叠加 1.56 倍，低于只开批处理。
  瓶颈在 NumPy 的半空间构造与射线计算这条串行标量路径，不在并行度上，要提速请调
  `batch_size`。

本仓库不附带图：实验期出过的图已按要求删除，它们说明的数字都在本 README 与 `docs/ray_experiment_report.md` 的表格里。

## 测试

```bash
python -m pytest tests -q
```

53 个测试通过，没有跳过。一致性门不再依赖已删除的 `src/neural_iris`：区域一致性对比的是
`tests/data/parity_baseline.npz`（2026-12-12 冻结，来源是当时已逐位验证过的输出），
`free_center` 另外还与 `third_party/Neural-IRIS` 里的原版实现对比。

## 文档索引

| 文档 | 内容 |
| --- | --- |
| [`docs/library.md`](docs/library.md) | 结构、算法选择、每个配置键、加速实测数字、CLI、`Region` 字段、单位约定、已知限制 |
| [`docs/ray_experiment_report.md`](docs/ray_experiment_report.md) | 射线中心实验：训练曲线、测试结果、诊断实验 |
| [`docs/iris_region_contract.md`](docs/iris_region_contract.md) | 冻结的目录、命名与接口约定 |
| [`docs/ray_contract.md`](docs/ray_contract.md) | 实验期冻结的射线算法接口 |

## 引用

如果这个工作对你的研究有帮助，请引用：

```bibtex
@misc{neural_iris,
  title  = {Neural-IRIS: Fast Obstacle-Free Convex Region Generation for Local Trajectory Planning},
  author = {to be added},
  year   = {2026},
  note   = {Replace with the official citation once the paper is published}
}
```

## License

本项目以 [MIT License](LICENSE) 发布。
