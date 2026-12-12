# iris_region（部署副本）

从 `iris_region/dist/iris_region-1.1.0-py3-none-any.whl` 解出的 `iris_region` 包。主项目通过
`src/safety_diffusion/sampling/ray_iris_adapter.py` 导入它，运行时不依赖 `iris_region/` 源码树。

- 版本 1.1.0，wheel 自带的 `dist-info`（含 RECORD）一并保留，用于核对包内容。
- 权重 `iris_region/assets/models/free_center.pth` 与 `ray_center.pth` 被根 `.gitignore` 的
  `*.pth` 排除，clone 之后需要从 wheel 重新解出，或用
  `python zipfile -e dist/iris_region-1.1.0-py3-none-any.whl third_party/iris_region` 重新展开。
- 换版本时重新解包，不要就地改文件。

主项目两个后端（`neural_iris` → `free_center`、`ray_iris` → `ray_center`）都通过这个部署副本运行；
原先与它并列的 `third_party/ray_iris` 与 `third_party/Neural-IRIS` 两棵快照树已删除。
