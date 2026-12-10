# 第三方代码

Neural-IRIS 是上游仓库的副本；dipper 是本项目对上游 DiPPeR 的纯 Python 推理复现（不是上游源码副本）。两者都只保留推理与训练需要的部分。原始仓库仍在 `D:\ProjectDirectory\Gauge_Diffusion_Convex_Polygon\` 下同名目录，删除的东西那里都还在。

## Neural-IRIS（43.3 MB）

| 保留 | 内容 |
|---|---|
| `src/neural_iris/` | 推理主体：`runtime.py`（`infer_safe_region_batch_halfspaces`）、`safe_region.py`（`generate_safe_region`） |
| `src/dataset/`、`src/planner/` | 数据集构造与 MPC 规划示例 |
| `models/neural_iris_net_best.pth` | 42.7 MB，唯一权重 |
| `config/config.json` | 训练超参：`map_size=512`、`resolution_m_per_cell=0.25` |
| `scripts/train/`、`scripts/demo/` | 复现训练与演示 |
| `logs/` | 自带评测指标（iou 0.8334、center_error_px 2.53、collision_rate 9.84%） |
| `README.md`、`README.zh-CN.md`、`LICENSE`、`requirements.txt` | 文档与许可 |

删除的部分（原仓库仍有）：`data/` 267.4 MB（iris-dataset、street-map、_readme_verify 验证集）、`cpp/` 42.7 MB（C++ 向量化实现与 ONNX 导出）、`assets/` 7.6 MB（演示 gif/mp4）。另外删掉了复制过来的 `.git`（54 MB）。

需要训练数据或 C++ 版本时，从原仓库 `D:\ProjectDirectory\Gauge_Diffusion_Convex_Polygon\Neural-IRIS` 取。

## dipper（320.7 MB）

| 保留 | 内容 |
|---|---|
| `src/dipper/` | 网络与策略：`nets.py`（OBS_DIM=516、ACTION_DIM=2、down_dims=(256,512,1024)） |
| `models/model_logg_epoch_5_batch_71999.pth` | 319.7 MB，基础模型权重 |
| `scripts/` | 仍可运行的配对/诊断脚本；依赖 `planner` / `metrics` / `viz` / `ellipsenet` / `maze_pilot` 的脚本已删除 |
| `tests/` | 网络、权重加载、预处理、调度测试 |
| `docs/NOTES.md`、`README.md`、`pyproject.toml`、`assets/` | 文档与配置 |

删除的部分（原仓库仍有）：`demo/` 19.8 MB（历史评测图与结果 JSON）、`bench/` 1.3 MB（benchmark 输出）、`diagnostics_out/`、`.scratch/`（空目录）、`data/traj_map_pairing.csv`（与本工程 `data/traj_map_pairing.csv` 重复，只留一份）。

## 使用方式

```python
import sys
sys.path.insert(0, "third_party/dipper/src")     # from dipper.checkpoint import load_policy
sys.path.insert(0, "third_party/Neural-IRIS")     # from src.neural_iris import ...
```

本工程的 `sampling/neural_iris_adapter.py` 会自己向上搜索 `third_party/Neural-IRIS`（找不到再找仓库根的 `Neural-IRIS`），不需要手工加路径。
