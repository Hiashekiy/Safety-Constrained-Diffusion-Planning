# 轨迹切换兜底：实现与验收报告

本文件对应 MPCC_Trajectory_Switching_Redesign.md 第 12 节的交付要求。控制器在切换失败时不再原地悬停：先沿旧轨迹受约束减速，实测速度确认停稳后按停稳位置重试一次；重试仍被拒则发一次性重规划请求，由上层重新规划。

## 1. 结论

- `tests/mpcc` 全量 38 项通过，其中新增切换专项 13 项，面板 4 项。
- 离线闭环：标称 25 个场景全部通过，切换专项 11 个场景全部通过，模型失配 3 个场景中 2 个通过。
- 三类失败场景走完制动、停稳确认、重试、重规划四条路径，每个候选只重试一次，请求只发一次。
- 未放宽任何走廊硬约束，未删除任何测试，未引入走廊扩张或凸包近似。

## 2. 修改文件及关键函数

|文件|改动|
|---|---|
|`src/mpcc/types.py`|新增 `Mode`（TRACKING / BRAKING / HOVERING / REPLANNING）、`HoldReason`、`Reason.BRAKING` / `WAITING_REPLAN` / `BRAKE_INFEASIBLE`、`ReplanRequest`；`StepDebug` 增加 mode、hold_reason、stopped_cycles、retried_from_stop、update_attempt_stage、direct_reject_reason、stopped_retry_reason、stop_confirm_count、replan_request_id、corridor_path_id 等字段；`ControlResult` 增加 mode 与 replan_request；`ControllerConfig` 增加 `brake_reserve_ms`、`brake_decel`、`brake_margin_m`、`stop_speed_threshold`、`stop_confirm_cycles`。|
|`src/mpcc/controller.py`|`step()` 集中维护停车计数器；新增 `_braking_step`（制动主循环）、`_brake_along`（旧路径减速参考）、`_hold`（走廊内保持与已验证备用）、`_stop_hover`、`_enter_braking`、`_enter_replanning`、`_build_replan`、`_stopped_retry`、`_dispatch_candidate`（候选分发）、`_resume`（HOVER 后恢复跟踪）。|
|`src/mpcc/solver.py`|删除 `JoinTarget`、`_transition_cost` 和 `solve_hold` 中的 join 分支，`solve_hold` 签名收回到 `verify_geometry` 与 `cache` 两个可选参数。|
|`src/mpcc/transition.py`、`tests/mpcc/test_transition.py`|删除。|
|`scripts/panel_server.py`|`switch_overlay(debug)` 取代过渡叠加层，只读 mode / direct_reject_reason / remaining_old_path_length / estimated_stopping_distance；离线回放与实时循环改为按 mode 驱动，接收 `replan_request` 并转成规划队列；状态文案区分制动、停稳重试、等待重规划。|
|`scripts/panel/panel.js`|标记改为 `switch.stop`，标注“停稳点”。|
|`scripts/validate_mpcc_offline.py`|统计 brake_steps / stop_retries / replan_requests；判据增加“制动、停稳重试、重规划请求、终态 REPLANNING”链路检查。|
|`tests/mpcc/test_switching.py`|新增 13 项。|
|`tests/mpcc/test_panel.py`|按新 snapshot 契约重写 4 项。|

## 3. 状态转换

|当前模式|事件|结果|
|---|---|---|
|TRACKING|UPDATE 直接接入成功|提交候选，保持 TRACKING|
|TRACKING|UPDATE 因可恢复原因被拒（走廊外、无走廊链、投影歧义、QP 失败、硬约束残差、超时）|候选进入 pending，转入 BRAKING，旧轨迹、旧走廊、旧 ID 全部不变|
|TRACKING|UPDATE 因输入或协议原因被拒（INVALID_PLAN、STALE_UPDATE、ID_CONFLICT、GOAL_OUTSIDE_CORRIDOR）|丢弃候选，不改变当前轨迹，继续跟踪|
|BRAKING|新的合法 UPDATE|只替换 pending，不重启制动、不切换走廊|
|BRAKING|实测速度连续 5 拍低于阈值|进入 HOVERING（SWITCH_STOPPED），锚定停稳位置；若有 pending 则同拍执行唯一一次重试|
|BRAKING（停稳）|重试成功|提交候选，转 TRACKING|
|BRAKING（停稳）|重试仍被拒且原因可恢复|转 REPLANNING（WAIT_REPLAN），发出一次性重规划请求|
|BRAKING（停稳）|重试因输入原因被拒|丢弃候选，保持 HOVERING（SWITCH_STOPPED）|
|HOVERING / REPLANNING|UPDATE|视为停稳后的接入尝试，成功即 TRACKING|
|HOVERING|CONTINUE 且旧轨迹未完成|恢复跟踪（`_resume`）|
|任意|HOVER|清空 pending 与重规划请求，转 HOVERING（USER_HOVER），优先级最高|

每个候选的停车重试由 `_retry_used` 限制为一次，`_retry_due()` 同时要求停车计数已达 `stop_confirm_cycles`。重规划请求按“被拒轨迹 ID + 原因”去重，同一对只发一次。

## 4. BRAKING 的 QP

制动复用 `solve_tracking`，不新增求解器。差别只在参考轨迹：沿旧路径按弧长站点给出速度斜坡

$$
v_{\mathrm{ref}}(k)=\max\left(0,\; v_{\mathrm{meas}}-a\,\Delta t\,k\right),\qquad k=0,\dots,N
$$

站点由 $v_{\mathrm{ref}}$ 逐拍累加得到并截断在旧路径长度内，参考线、切线、法线和期望速度都取该站点，因此走廊、动力学和约束仍是标准跟踪问题。减速度取

$$
a=\min\left(a_{\mathrm{brake}},\;\min\left(r_{\max},\,\frac{a_{\max}d}{\Delta t}\right)\cos\frac{\pi}{n_{\mathrm{f}}}\right),
$$

默认 $a_{\mathrm{brake}}=2.0$，$r_{\max}=4.0$，$a_{\max}=4.0$，$d=0.15$，$\Delta t=0.1$，$n_{\mathrm{f}}=16$，故限制项为 2.0，每拍参考速度下降 0.2 m/s。

目标函数沿用跟踪代价：轮廓项 $q_c=10$，纵向项 $q_l=4$，速度项 $q_nu=2$，切向项 $q_t=3$，加速度变化 $q_a=0.08$，指令变化 $q_u=0.04$，$\eta$ 项 $q_s=0.1$，终端权重乘 $q_f=3$；当距终点小于 `terminal_window_m`=0.5 m 时追加终点项 $q_g=20$、$q_{gv}=8$、$q_{gc}=3$、$q_{gs}=4$、$q_{g\nu}=4$。制动时速度项把速度拉向斜坡，因此不需要单独的减速代价。

约束全部保持原样：阶段位置必须在所属凸区域内，整拍的连续区间也要满足，走廊面从不放宽；速度多边形与 $|v|\le v_{\max}=3$；$\eta\in[-a_s,a_s]$，$a_s=3$；$\nu\in[0,3]$；进度 $s$ 被限制在参考站点 $\pm$ `progress_trust_region`=0.8 m 内。每拍解出后都按 1e-5 容差做区间与区域复核，未通过的解不发布。

制动解失败时退回 `solve_hold`：在旧走廊内保持，代价 $w_v=8$（速度归零）、$w_c=2$（指令归零）、$w_d=0.04$（指令变化）、终端乘 5，锚点项 $w_{hold,p}=w_{hold,c}=4$。若保持解也失败，则用名义制动的预测轨迹做一次独立复核，通过就作为备用指令发布（`fallback=rollout`）；复核仍不通过则不发布指令，`command_valid` 为假。这样任何一拍都不会用零指令伪装停车。

## 5. 停车判定

- 只认实测速度：$\lVert v_{\mathrm{meas}}\rVert\le$ `stop_speed_threshold`=0.10 m/s 记为一拍停稳，否则计数清零。
- 连续 `stop_confirm_cycles`=5 拍（0.5 s）才确认停稳，下一拍才允许重试。
- 指令不下发为零，停车由动力学与斜坡自然完成。2.0 m/s 起步的离线记录里，制动共用 22 拍（2.2 s）走完 1.3 m，与 $a=2.0$ 的斜坡量级一致。
- 制动所需距离估计为 $\lVert v\rVert^2/(2a)+$`brake_margin_m`=0.5 m；若旧路径剩余长度不足，直接报 `BRAKE_INFEASIBLE`，不缩小裕度、不放宽走廊。

## 6. 重规划请求接口

`ReplanRequest` 字段：`required`（恒为真）、`request_id`（形如 `replan-3-7`，序号加轨迹 ID）、`rejected_trajectory_id`、`reason`（可恢复原因码之一）、`current_position`、`current_velocity`、`current_yaw`、`goal_position`，另有 `as_dict()` 供面板与 ROS 桥接序列化。请求只在停稳并完成唯一一次重试之后产生，运动中的失败不会触发。`ControlResult.replan_request` 只在产生请求的那一拍非空，之后为 None，因此上层不会重复规划。

## 7. 新增测试及逐项结果

全部 13 项通过，运行环境为本机 GGMPC 解释器加 hpipm_python。

|测试|覆盖点|结果|
|---|---|---|
|`test_a_direct_attach_from_rest`|静止状态直接接入，不进入制动|通过|
|`test_a_direct_handover_while_moving`|运动中同向换路直接接入|通过|
|`test_b_brakes_along_the_old_path`|拒绝后沿旧轨迹制动：旧 ID、旧走廊、旧路径不变，速度逐拍下降且没有单拍归零，每拍硬约束成立，停稳阈值前不提交|通过|
|`test_c_attach_from_rest_after_the_stop`|停稳后接入成功：pending 清空，进入 TRACKING，初始速度为零，停稳点位于 1.4 至 2.6 m|通过|
|`test_d_stopped_outside_requests_one_replan`|停稳后仍在走廊外：只发一次 `OUTSIDE_NEW_CORRIDOR` 请求，起点等于停稳位置，之后在 REPLANNING 中连续悬停|通过|
|`test_e_stopped_without_a_corridor_chain`|同上但原因为 `NO_CORRIDOR_CHAIN`|通过|
|`test_f_waiting_for_replan_then_attach`|REPLANNING 多拍：锚点固定、请求不重复、CONTINUE 不恢复旧轨迹、新 UPDATE 立即接入并恢复跟踪|通过|
|`test_g_new_update_replaces_the_pending_plan`|制动中换候选：只替换 pending，不重启制动、不切换走廊，停稳后只试最新候选|通过|
|`test_h_invalid_updates_never_brake`|INVALID_PLAN、STALE_UPDATE、ID_CONFLICT 不触发制动|通过|
|`test_h_failed_brake_solve_never_fakes_a_stop`|制动 QP 失败时用已验证备用指令，不发布零指令|通过|
|`test_h_failed_brake_and_rollout_issue_no_command`|备用复核也失败时 `command_valid` 为假|通过|
|`test_h_brake_infeasible_keeps_the_old_corridor`|旧路径剩余不足时报 `BRAKE_INFEASIBLE`，走廊不变，不发放宽|通过|
|`test_h_explicit_hover_wins_over_braking`|显式 HOVER 优先于制动|通过|

面板部分重写为 4 项：`test_panel_speed_limit`、`test_live_adopts_each_candidate`（逐个候选接入）、`test_replay`、`test_live_braking_overlay_and_stop_adoption`（制动叠加层、停稳标注与停稳后接入）。

## 8. 完整测试结果

```
$env:PYTHONPATH="$PWD\src"; & $py -m pytest tests/mpcc -q --no-header -p no:cacheprovider
38 passed in 3.49s
```

离线闭环逐场景结果见 docs/mpcc_offline_validation.md，原始记录在 results/mpcc_offline_nominal.json、results/mpcc_offline_handover.json、results/mpcc_offline_mismatch.json。切换相关的 6 个场景：

|场景|制动拍数|停车重试|重规划请求|终点距离|结果|
|---|---:|---:|---:|---:|---|
|handover_180deg_narrow|22|1|1|15.612|停在重规划|
|new_region_rejected|22|1|1|15.612|停在重规划|
|no_intersection|21|1|1|17.663|停在重规划|
|handover_transition_forward|22|1|0|0.003|完成|
|handover_transition_90|22|1|0|0.003|完成|
|handover_transition_180|22|1|0|0.003|完成|

`handover_180deg_narrow` 在 3.07 m 处以 2.02 m/s 被拒，制动 22 拍后停在 4.39 m；停稳位置仍在新走廊之外，重试被判 `OUTSIDE_NEW_CORRIDOR`，于是转为等待重规划。这是物理结果，不是实现缺陷：窄走廊里 180° 掉头在 2 m/s 下无法完成，必须先减速到停车。

## 9. 尚未解决的问题与已知限制

1. 模型失配 `mismatch_tau_1.0_delay_1` 仍然失败。额外一拍延迟时当前模型每拍都被拒，控制器退回保持，336 次 `QP_FAILED`，全程未完成。该限制在本次改造前就存在，需要引入延迟状态才能解决。
2. 数值边界上的瞬时拒绝。区间复核在 1e-5 容差外偶尔出现 1e-6 量级的残差，该拍的制动解被丢弃，控制器改用已验证的保持或名义轨迹备份，并把该拍报为 `BRAKING`。被丢弃的原因保留在 `debug.detail` 与 `debug.fallback`，不会伪装成正常跟踪。
3. 停车判定只看实测速度。仿真里速度环跟随良好，实测与指令一致；实机上若速度反馈有偏置，5 拍确认可能失效，需要现场标定 `stop_speed_threshold`。
4. 制动裕度偏保守。2.0 m/s² 加 0.5 m 裕度，使 2.0 m/s 的切换需要约 1.5 m 旧路径余量，切换点离旧路径末端更近时直接报 `BRAKE_INFEASIBLE`，此时只能由上层重规划。
5. 控制器不自动重规划。`REPLANNING` 只发请求并保持悬停，接入新轨迹依赖上层。面板已把请求接到规划队列，ROS 入口尚未接入该事件。
6. 最小硬约束裕度仍在 1e-2 m 量级，与改造前相同，未证明存在额外抗扰余量；离线结果为确定性合成数据，不代表实飞安全、递归可行性或硬实时保证。
7. 面板与离线脚本按新字段改写并通过测试，但实时循环未在真机或 ROS 上联调；`run_panel.bat` 的 8765 面板需要重启才能加载新版本。
