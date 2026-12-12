# 基础模型：DiPPeR

模型代码在本工程 `third_party/dipper/`（本项目对上游 DiPPeR 的纯 Python 推理复现，不是上游源码副本）：

- 网络定义 `third_party/dipper/src/dipper/nets.py`：`OBS_DIM=516`（512 维视觉特征 + 起点 2 + 终点 2）、`ACTION_DIM=2`、`OBS_HORIZON=1`、`down_dims=(256,512,1024)`。
- 加载 `checkpoint.py:load_policy(path, device='cpu', obs_horizon=1, strict=True)`，会校验 state_dict 键名。
- 预处理 `preprocess.py`：`load_map`、`world_to_normalized`。
- 权重 `third_party/dipper/models/model_logg_epoch_5_batch_71999.pth`，319.7 MB，被 `.gitignore` 的 `*.pth` 排除。

调用形状：

```python
import sys
sys.path.insert(0, "third_party/dipper/src")
from dipper.checkpoint import load_policy
policy = load_policy(ckpt_path, device="cpu")
obs = policy.encode_obs(image, start, goal)   # image (B,3,100,100), start/goal (B,2) in [-1,1]
eps = policy.predict_noise(noisy, t, obs)     # noisy (B,T,2) -> eps (B,T,2)
```

设计文档里新增的 Polygon Encoder 与 Polygon-FiLM 调制不在已发布权重中，需要改 `ConditionalUnet1D` 的 `global_cond_dim`、在 `ConditionalResidualBlock1D` 里加一层门控，并对新增参数零初始化后 `strict=False` 载入。这部分尚未实现。
