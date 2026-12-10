# 复现笔记：保真度验证与上游差异

> **2026-12-09 清理**：`src/dipper/planner.py`、`metrics.py`、`viz.py`、`cli.py` 以及依赖它们的 `scripts/` 与 `tests/` 已删除。
> 它们都是本复现版自己新增的东西（`estimate_path_steps`、`plan_global`、多候选择优、指标与绘图），上游 `RPL-CS-UCL/DiPPER_code_public` 里没有，本工程也不导入它们。
> 下文凡是提到 `plan` / `plan_global` / `evaluate_path` / `dipper.cli` 的段落都是历史记录，对应代码已不存在。

本文件记录 `dipper/` 与上游 `RPL-CS-UCL/DiPPER_code_public` 的对应关系、可复现的证据，以及上游 ROS 节点里三处会破坏结果的写法。
所有数字都由本目录代码实测得到，测量脚本在 `dipper/scripts/diagnostics/`，在仓库根目录运行即可（脚本内部把 `dipper/src` 放进 `sys.path`）。

## 1. 网络与权重

- 权重 `model_logg_epoch_5_batch_71999.pth`：208 个张量，float32，参数量 83,783,746，与 `REFERENCE_PARAM_COUNT` 一致。
- 张量名直接以 `vision_encoder.` / `noise_pred_net.` 开头，没有上游训练时的 `nets.` 前缀；`load_state_dict` 会剥掉常见前缀再返回。
- `load_policy` 用 `policy.nets.state_dict()` 做严格对齐，缺键、形状不符都会抛 `CheckpointMismatch` 并打印前后缀差异。CPU 上加载约 0.5 s。
- 结构对照上游 `model.py`：ResNet-18 截断到 `fc=Identity`、BatchNorm 全换 GroupNorm，输出 512 维；`ConditionalUnet1D(input_dim=2, global_cond_dim=516)`，条件向量 = 图像特征 512 + 起点 2 + 终点 2。

## 2. 扩散调度与 diffusers 一致

自研 `DDPMSchedule` 对齐 `diffusers.DDPMScheduler(num_train_timesteps=100, beta_schedule="squaredcos_cap_v2", clip_sample=True, prediction_type="epsilon")`：

- `betas`、`alphas_cumprod` 与 diffusers 的最大绝对差小于 $10^{-7}$；`betas[0] \approx 0.0006`、`betas[-1] = 0.9990000128746033`。
- `timesteps(100)` 为 $99, 98, \ldots, 0$，与 diffusers 完全相同；`timesteps(10)` 为 $[99, 88, 77, 66, 55, 44, 33, 22, 11, 0]$。
- 单步更新在 `t = 99, 42, 0` 与 diffusers 逐元素一致（给定同一份噪声）。

这里踩过一次坑值得记下。第一版按 DDPM 论文写成

$$
\mu_t = \sqrt{\bar\alpha_{t-1}}\,\hat x_0 + \sqrt{1-\bar\alpha_{t-1}-\sigma_t^2}\,\epsilon
$$

在 `t = 99` 与 diffusers 差约 0.04，导致整条采样链偏移。diffusers 的实现把系数作用在**当前样本** $x_t$ 上，且用 $eta_t' = 1-\bar\alpha_t/\bar\alpha_{t-1}$ 而不是 $eta_t$：

$$
\mu_t = \frac{\sqrt{\bar\alpha_{t-1}}\,\beta_t'}{1-\bar\alpha_t}\,\hat x_0 + \frac{\sqrt{\bar\alpha_t/\bar\alpha_{t-1}}\,(1-\bar\alpha_{t-1})}{1-\bar\alpha_t}\,x_t
$$

修正后逐步持平。修正前后在本仓库样例地图上的采样结果逐位相同（seed 0 仍是碰撞率 0.3115、长度 9.0832 m），但一致性本身是复现正确性的必要条件，因此保留 diffusers 形式。

## 3. 与上游同一输入的对比

上游 `ROS/diffusion_2d_planner/src/diffusion/model.py` 用 diffusers 原版 `DDPMScheduler`，本实现自带调度。同一权重、同一地图、同一起终点、同一随机种子，两条路径应当重合。

输入 `assets/maze_0.png`，`diffusion_iter=100`、`path_steps=160`：

| seed | 上游 碰撞率 / 长度 (m) | 本实现 碰撞率 / 长度 (m) | $\max\lvert\Delta p\rvert$ (m) |
| --- | --- | --- | --- |
| 0 | 0.0380 / 7.826 | 0.0380 / 7.826 | 0.0000 |
| 1 | 0.0823 / 7.823 | 0.0823 / 7.823 | 0.0000 |
| 2 | 0.0380 / 7.809 | 0.0380 / 7.809 | 0.0000 |

三条路径逐点相同，差异小于打印精度 $10^{-4}$，移植没有引入数值偏差。上游自身打印的 `number of parameters: 7.260723e+07` 只统计 `noise_pred_net`，加上 `vision_encoder` 的 11,176,516 才是 83,783,746。

早期在退化图 `maze_occu_0.png` 上做过一次对比：本实现 0.3115 / 9.0832 m（`path_steps=160`），上游 0.4049 / 8.0781 m（`path_steps=200`）。两次的采样点数不同，路径自然不同，因此那组数字不能当作等价性证据；上面的三行才是同参数对比。

## 4. 图像幅度不影响结果

编码器第一层是 GroupNorm，对输入整体缩放严格不变。把同一张图按 `raw`（0..100）、`unit`（0..1）、`byte`（除以 255）三种口径喂入，路径与指标完全相同（在 `maze_occu_0.png` 上测得碰撞率 0.3115、长度 9.0832 m，换图结论不变，因为不变性只取决于第一层归一化）。
所以上游 notebook 里的 `/255` 预处理不会改变网络行为，真正的问题在第 9 节的阈值写法。

## 5. 坐标与图像约定

- 地图 100 × 100，分辨率 0.1 m/px，覆盖 `[-5, 5] × [-5, 5]`，原点在左下角，与 `maze_0.yaml` 一致。
- 行索引对应世界 $y$ 增加方向，不垂直翻转。用仓库自带两条参考轨迹验证：直接按行取值碰撞率 0.000；`flipud` 后变成 0.216 / 0.220。
- `maze_occu_0.png` 有 16 个灰度值（0,1,2,3,6,7,8,9,14,21,25,30,54,69,99,100），墙外围有 1..49 的柔和过渡带；`cost < 50` 的像素占 54.35%。参考轨迹的起点代价 25、终点代价 9，255 个采样点里 251 个落在过渡带内。可见这张 PNG 是渲染图，与训练用的硬 0/100 数组分布不同。
- 网络内部把世界坐标除以 5 归一化，采样后乘回 5，每一步都把首尾夹回真值，所以起终点误差恒为 0。

## 6. 合成地图上的行为

用硬 0/100 的合成地图检查网络本身（宽 10 m × 10 m）：

| 场景 | seed 0 碰撞率 / 长度 | seed 1 碰撞率 / 长度 |
| --- | --- | --- |
| 空地图（起点左下、终点右上） | 0.000 / 11.76 m | 0.000 / 11.58 m |
| 中间一堵墙、只在底部留口 | 0.012 / 8.02 m | 0.012 / 8.02 m |
| 上下两条隧道 | 0.000 / 9.61 m | 0.000 / 9.16 m |

空地图上的长度 11.76 m 接近对角线 11.31 m 的合理绕行，说明网络在其训练分布内工作正常。

## 7. 输入地图、资产配对与轨迹步长（核心根因）

1. **真实训练集图像分布**：直接检查 Hugging Face 训练集 `data_20230908-113959_10k_maps_100_traj.zip` 中的 `maze_occu_*.png`（如 `1831/2086/2540/3603/6763`）可见，它们均为**严格二值的 `{0, 100}` 图像**（1 像素细墙，墙体占比 11.0%），不含膨胀渐变过渡带。
2. **遗留演示文件误用**：`ROS/2D_Trajectory_data_generator/.../plot_results/maze_occu_0.png` 是带 2.0 m 膨胀层的旧版 ROS costmap 可视化图（16 灰度级，代价 $\ge 50$ 占比 45.7%，仅 `== 100` 致命障碍占比 10.9%）；且 `ROS/diffusion_2d_planner/maps/maze_0.png` 与 `maze_0_traj_*.npy` 属于**两个不同的随机迷宫**（`== 100` 致命墙体与 `maze_0.png` 墙体 IoU 仅 0.514，`maze_0_traj_0..5` 在 `maze_0.png` 上本身有 4.4%–9.6% 穿墙）。把膨胀图直接送入网络或把轨迹配到另一张迷宫上评测，会导致碰撞率虚高至 10%–42%。使用 `encoding="costmap_lethal"`（提取 $\ge 99.5$ 致命障碍）可在膨胀代价图上恢复 10.9% 细墙分布。
3. **固定 `path_steps=160` 违背训练步长尺度**：训练集 `Planning2DDataset` 从步长固定约 0.05 m/step 的轨迹中切片 `action_horizon=160`（弧长约 7.95 m）。对 1.2–5 m 短路径强制 `path_steps=160` 会迫使轨迹绕圈穿墙以消耗 8 m 弧长；对 12–33 m 长路径单次 160 步只能直穿墙体。
4. **修复方案与实测结果**：
   - 新增 `assets/samples/` 存放来自官方训练集的 5 组严格成对地图与轨迹；
   - `estimate_path_steps`（`path_steps=None` / `auto`）按迷宫最短自由路径长度 $\times 1.15$ 除以 0.05 m/step 估算（取 4 的倍数并限制在 `[16, 160]`），并校验 `path_steps >= 8` 且为 4 的倍数；
   - `plan(..., num_samples=K)` 支持单次批量采样 K 条候选轨迹并按碰撞率/长度择优；`plan_global(...)` 支持将 > 8 m 长路径拆分为 $\le 7$ m 子段并逐段用扩散模型生成；
   - 在 `assets/samples/` 22 个任务 × 8 种子（`num_samples=8`）上，局部任务（n=120）平均碰撞率 **0.0015**（111/120 完全无碰撞），长路径任务（n=56）平均碰撞率 **0.0036**（36/56 完全无碰撞），总体平均碰撞率 **0.0022**（83.5% 完全无碰撞）。

## 8. 条件图变体与预测类型消融

条件图变体（seed 0 / seed 1 碰撞率）：

| 变体 | seed 0 | seed 1 | 说明 |
| --- | --- | --- | --- |
| 原样 | 0.311 | 0.533 | 最优，与参考轨迹距离 0.352 / 0.818 |
| 极性反转（100 代价变 0） | 0.414 | 0.388 | |
| 上下翻转 | 0.516 | 0.416 | |
| 左右翻转 | 0.432 | 0.403 | |
| 转置 | 0.320 | 0.503 | |
| 二值化（`ceil`） | 0.301 | 0.541 | 略好于原样，不显著 |
| 阈值 0.5 / 5 / 25 / 50 | | | 0.286 至 0.541 之间，无稳定改善 |

预测类型消融（seed 0 / seed 1）：

| prediction_type | 碰撞率 | 路径长度 (m) |
| --- | --- | --- |
| `epsilon` | 0.311 / 0.533 | 9.08 / 8.37 |
| `v_prediction` | 0.359 / 0.410 | 7.74 / 7.99 |
| `sample` | 0.709 / 0.739 | 1410.6 / 1363.8（退化） |

上传权重按 `epsilon` 训练，上游 `model.py` 也构造 `prediction_type='epsilon'`，所以本实现固定默认 `epsilon`。`v_prediction` 在这张图上数值接近，但它不是训练配置，不能当作可选项；`sample` 直接发散。

## 9. 上游 ROS 节点的三处问题

1. `ROS/diffusion_2d_planner/src/diffusion_2d_planner_server.py:88-91`

   ```python
   if np.max(map_array) > 1:
       map_array = map_array/255
   thres = 0.99
   map_array[map_array<thres] = 0
   ```

   OccupancyGrid 的 `data` 最大值为 100，除以 255 后是 0.392，全部小于 0.99，条件图被清成全零。按第 4 节的缩放不变性，正确做法是直接传 0..100 的代价图。

2. `ROS/diffusion_2d_planner/src/converter.py:41-54` 的 `index_to_position`

   ```python
   pos.pose.position.x = index_pair[0]
   pos.pose.position.y = index_pair[1]
   ```

   既没乘 `self.resolution`，也没加 `origin`，输出的"世界坐标"实际是像素索引。本实现的 `MapSpec.pixel_to_world(row, col)` 与之对称：`x = origin_x + col * resolution`、`y = origin_y + row * resolution`，行索引随 $y$ 增大。

3. `ROS/diffusion_2d_planner/src/diffusion/model.py:74`

   ```python
   def plan(self, map_img, start, goal, diffusion_iter= 1000, path_steps=200, batch = 1):
   ```

   训练步数是 100（同文件第 43 行 `num_diffusion_iters = 100`），默认却用 1000 步去 `set_timesteps`，远超训练范围。本实现默认 100 步，超过 100 且没有自定义 schedule 时直接报错。

## 10. 复现全部证据

在仓库根目录：

```powershell
# 单元测试（39 个用例，不需要网络）
cd dipper
python -m pytest -q

# 权重自检
python scripts/verify_checkpoint.py

# 8 个种子的样例规划，输出 demo/ 下的图与指标
python scripts/demo.py --seeds 0 1 2 3 4 5 6 7

# 消融与诊断（从仓库根目录运行）
python dipper/scripts/diagnostics/syn.py
python dipper/scripts/diagnostics/ablation.py
python dipper/scripts/diagnostics/variants.py
python dipper/scripts/diagnostics/thr.py
python dipper/scripts/diagnostics/sep.py
```

诊断脚本会把图写到 `dipper/diagnostics_out/`。

## 11. 环境记录

实测环境：Python 3.10.19、torch 2.9.1+cu126、numpy 2.2.6、opencv-python 4.13.0.90、scipy 1.15.3、matplotlib 3.10.7、pytest 9.0.2。
对比用的 `diffusers` 为 0.40.0，只用于交叉验证，运行时不依赖它。
CPU 上单次 100 步采样（160 个路径点）约 3 至 6 s。
