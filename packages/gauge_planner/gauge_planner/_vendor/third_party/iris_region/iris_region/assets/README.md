# 包内权重资产

这个目录里的两份权重是可分发安装包自带的资产，供 `iris_region.assets` 在没有显式路径、
也没有环境变量时使用。它们与仓库 `iris_region/models/` 下的两份文件是同一份拷贝，
逐字节相同（md5 一致）：

| 文件 | 字节数 | md5 |
| --- | --- | --- |
| `models/free_center.pth` | 44,774,155 | `28b6027a14d2bfc2916532b1bb625909` |
| `models/ray_center.pth` | 45,511,673 | `9db6ddd7e425900682633da80aec9a0f` |

只放权重，不放别的东西：数据集 `data/`（约 372 MB）不进安装包，训练脚本也不读这里。

## 权重解析顺序

`iris_region.assets.resolve_weights` 按下面的顺序取第一个存在的文件：

1. `load_predictor(checkpoint=...)` 显式给的路径；
2. 环境变量 `IRIS_REGION_FREE_CENTER_CHECKPOINT` / `IRIS_REGION_RAY_CENTER_CHECKPOINT`；
3. 包内资产，也就是本目录的 `models/<algorithm>.pth`（用 `importlib.resources` 定位）；
4. 仓库副本 `models/<algorithm>.pth`，或算法自己 `config.json` 里 `checkpoint` 声明的路径（相对项目目录）；
5. 都找不到就抛 `RegionError`，消息里写清上面三种指定方式。

更新权重的做法：先在仓库 `models/` 下训练出新文件，再把它复制到本目录，用
`Get-FileHash -Algorithm MD5`（Windows）或 `md5sum` 复核两边一致，然后重新打 wheel。
两份文件必须同时更新，否则一个是旧权重、另一个是新权重。
