# 第三方代码

两棵树：`iris_region` 是本仓库维护的凸安全区域库（源码在 `iris_region/iris_region`，这里是它安装后的副本，含两份权重），`dipper` 是本项目对上游 DiPPeR 的纯 Python 推理复现（不是上游源码副本）。两者都只保留推理与训练需要的部分。

## iris_region（90.5 MB）

| 保留 | 内容 |
|---|---|
| `iris_region/` | 安装后的包：`predictor.py`（`load_predictor`、`predict_regions`）、`region.py`（半空间→顶点与面积）、`common/`（椭圆、半空间批量几何、射线投射、栅格）、`free_center/`、`ray_center/` 两套算法各自的网络与配置 |
| `iris_region/assets/models/free_center.pth` | 42.7 MB，原 `neural_iris_net_best.pth`，中心直接回归的算法 |
| `iris_region/assets/models/ray_center.pth` | 43.4 MB，原 `ray_ellipse_net_safe.pth`，中心约束在射线上的算法 |
| `iris_region-1.1.0.dist-info/` | wheel 安装记录与 `RECORD` |

权重按 MD5 与原两棵树逐字节相同，改名只为与算法名对齐。

## dipper（320.7 MB）

| 保留 | 内容 |
|---|---|
| `src/dipper/` | 网络与策略：`nets.py`（OBS_DIM=516、ACTION_DIM=2、down_dims=(256,512,1024)） |
| `models/model_logg_epoch_5_batch_71999.pth` | 319.7 MB，基础模型权重 |
| `scripts/` | 仍可运行的配对/诊断脚本；依赖 `planner` / `metrics` / `viz` / `ellipsenet` / `maze_pilot` 的脚本已删除 |
| `tests/` | 网络、权重加载、预处理、调度测试 |
| `docs/NOTES.md`、`README.md`、`pyproject.toml`、`assets/` | 文档与配置 |

删除的部分（原仓库仍有）：`demo/` 19.8 MB（历史评测图与结果 JSON）、`bench/` 1.3 MB（benchmark 输出）、`diagnostics_out/`、`.scratch/`（空目录）、`data/traj_map_pairing.csv`（与本工程 `data/traj_map_pairing.csv` 重复，只留一份）。

## gcopter（参考实现，104 KB）

ZJU-FAST-Lab/GCOPTER 的官方 FIRI 实现，仅作移植依据保留，**不被任何 Python 代码导入**。提交 `e0444f6d47b84f972ced91746b05feb36ce1fd4f`（2023-06-06），MIT 许可，副本见 `third_party/gcopter/LICENSE`。

| 保留 | 内容 |
|---|---|
| `include/gcopter/firi.hpp` | 三维快速迭代区域膨胀：分离平面贪心加点、端点修补两支、每轮调用 MVIE |
| `include/gcopter/lbfgs.hpp` | L-BFGS 两循环递归与 bracketing 线搜索 |
| `include/gcopter/sdlp.hpp` | Seidel 随机固定维线性规划（未被移植，本工程改用 SciPy HiGHS） |

`src/safety_diffusion/corridor/` 是该算法的二维重写。与官方的差异（多点种子的分离平面、返回多面体、Armijo 线搜索、HiGHS 代替 SDLP）记录在 `docs/二维FIRI安全走廊实现报告.md` 第 3 节。

## 使用方式

```python
import sys
sys.path.insert(0, "third_party/dipper/src")        # from dipper.checkpoint import load_policy
sys.path.insert(0, "third_party/iris_region")       # import iris_region
```

本工程的 `src/safety_diffusion/sampling/neural_iris_adapter.py` 会自己向上搜索 `third_party/iris_region`，不需要手工加路径；`ray_iris_adapter.py` 只是把算法换成 `ray_center`。

## 历史

2026-12 删除了 `third_party/Neural-IRIS/`（43.3 MB）与 `third_party/ray_iris/`（43.6 MB）两棵树，能力与权重全部并入 `iris_region`。旧文档里提到的 `D:\ProjectDirectory\Gauge_Diffusion_Convex_Polygon\Neural-IRIS` 目录已不存在，需要上游原始工程时从 Neural-IRIS 的公开仓库取。
