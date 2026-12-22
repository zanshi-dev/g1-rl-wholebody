# G1 C++17 MuJoCo Sim2Sim

独立运行 MuJoCo 与 ONNX Runtime CPU 推理，不依赖 unitree_sdk2、ROS2 或训练环境。
系统依赖为 CMake >= 3.18、C++17 编译器、yaml-cpp、Eigen3、GLFW 和 OpenGL。
Python 校验额外需要 numpy 与 onnxruntime。

## 构建与运行

在仓库根目录运行。第三方发行包应提供以下文件，运行时 RPATH 指向两者的 `lib/`：

```text
deploy_cpp/third_party/mujoco/include/mujoco/mujoco.h
deploy_cpp/third_party/mujoco/lib/libmujoco.so
deploy_cpp/third_party/onnxruntime/include/onnxruntime_cxx_api.h
deploy_cpp/third_party/onnxruntime/lib/libonnxruntime.so
```

若发行包的 SONAME 是 `libonnxruntime.so.1`，其 `lib/` 中也应包含同名文件或软链接。
可以用 CMake 的 `MUJOCO_ROOT`、`ONNXRUNTIME_ROOT` 覆盖发行包路径。

```bash
cmake -S deploy_cpp -B deploy_cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build deploy_cpp/build -j4
python scripts/verify_onnx_parity.py
deploy_cpp/build/g1_sim2sim \
  --model assets/g1/scene_29dof.xml \
  --policy policies/day1_smoke/exported/policy.onnx \
  --config policies/day1_smoke/params/deploy.yaml \
  --headless --duration 8.0 --cmd 0.3 0.0 0.0
ctest --test-dir deploy_cpp/build --output-on-failure
```

`--duration` 表示 **RL_WALK 的仿真秒数**。headless 默认使用 `--standup-mode direct`，
将骨盆置于 `(0,0,0.80)`，四元数置为单位旋转，29 个关节置为默认角度，速度清零，
从 t=0 进入 RL。指定 `--standup-mode harness` 时，先用吊带辅助起立 1 秒，再自动进入 RL。
headless 无需显示服务器，以尽可能快的速度运行固定步长仿真，摔倒后立即切纯阻尼并结束评测。
退出码：0 为正常结束，1 为配置/模型/推理/物理异常，2 为摔倒或急停。
示例模型及策略允许提前摔倒，程序不会为达到指定时长修改策略、模型或保护阈值。

替换为 `--gui` 可启动 GLFW 三维界面。GUI 默认不限时，并使用 `harness` 模式。
1 秒起立后继续保持吊带支撑，按 Enter 才进入 RL。提前按 Enter 会等待起立插值结束。
GUI 也可显式选择 `direct`，或用 `--duration` 限制 RL 时长。
GUI 按墙钟时间推进物理，渲染卡顿时会降低仿真实时率，但物理步长和控制间隔始终固定。

| 操作 | 行为 |
| --- | --- |
| Enter | STAND_UP → RL_WALK |
| W / S | vx ±0.1 m/s |
| A / D | vy ±0.1 m/s |
| Q / E | wz ±0.1 rad/s |
| Space | 命令速度归零 |
| P | 骨盆受到世界 +Y 方向 100 N 推力，持续 0.15 仿真秒 |
| Backspace | E_STOP，立即切纯阻尼；GUI 继续模拟保护状态 |
| R | 重置物理、状态机、命令、动作历史和评测统计 |
| Esc | 退出 GUI |
| 左键拖动 | 旋转相机，Shift 切换旋转轴 |
| 右键拖动 | 平移相机，Shift 切换平移平面 |
| 中键拖动 / 滚轮 | 缩放 |

命令速度按 YAML 的 `commands.base_velocity.ranges` 限幅。

## 离屏录制

`--record` 通过隐藏 GLFW 窗口使用 MuJoCo 的离屏缓冲，需要 WSLg、X11 或 Xvfb 以及带 libx264 的 FFmpeg。默认从 direct 姿态开始，`--duration` 表示包括起立和急停在内的仿真时长。每 10 个物理步读回一帧，按 1280×720、50 fps 写入 MP4。

```bash
run=logs/full_v2_seed42
deploy_cpp/build/g1_sim2sim --model assets/g1/scene_29dof.xml \
  --policy "$run/exported/policy.onnx" --config "$run/params/deploy.yaml" \
  --record /tmp/g1_walk.mp4 --duration 6 --standup-mode harness \
  --cmd-script '1:0.5,0,0;3:0,0.3,0;5:estop'
bash scripts/record_demo.sh
```

指令脚本以 reset 后的仿真秒数为时钟，时刻须严格递增并对齐 20 ms，`estop` 可作为末项。脚本急停后继续录制纯阻尼阶段，正常收尾时退出码为 0。摔倒同样录到指定时长，退出码为 2。合成脚本读取 Stage 4 Benchmark 与本地策略导出，使用 Noto Sans CJK SC（Ubuntu 包 `fonts-noto-cjk`）烧录字幕，在 `media/` 写入 75 秒修正版、两张 GIF 和三个消融候选。

## 真实资产核验与索引约定

当前 `day1_smoke/params/deploy.yaml` 中：

- `step_dt=0.02`；`joint_ids_map` 是 0..28 的 29 维置换。
- `stiffness`、`damping`、`default_joint_pos`、动作 `scale`、`offset` 均为 29 维；所有 clip 均为 null。
- 六个观测项按 YAML 顺序为 `base_ang_vel`、`projected_gravity`、`velocity_commands`、
  `joint_pos_rel`、`joint_vel_rel`、`last_action`；维度为 3、3、3、29、29、29，各保留 5 帧，总长 480。
- 顶层没有 `joint_names`，使用 `sdkJointNames()` 中显式列出的标准 SDK 名称。
  `actions.JointPositionAction.joint_names: [.*]` 是动作选择正则，不是具体的关节名列表。
- 支持顶层 `joint_names` 提供 29 个具体名称，**此列表按 SDK 序排列**，与 Kp/Kd 对齐。

对每个 Policy 下标 p，唯一的映射为 `s=joint_ids_map[p]`。
Kp/Kd、名称及 MuJoCo 绑定表按 SDK 下标 s；默认角度、动作 scale/offset/clip、ONNX 输出、
关节位置/速度/上次动作观测均按 Policy 下标 p。模型的关节和 actuator 数组顺序可以不同。
启动时逐项打印全部 29 个关节的名称、qpos/dof/actuator 地址及有效力矩上限。

`assets/g1/g1_29dof.xml` 和 `scene_29dof.xml` 的核验结果：

- 骨盆 body 为 `pelvis`，自由关节是命名为 `floating_base_joint` 的 `<joint type="free">`。
  程序先用 `mj_name2id` 找 pelvis，再发现其自由关节名称并解析地址，不依赖自由关节名字或数组偏移。
- 29 个关节分别是双腿各 6 个、腰 3 个、双臂各 7 个，对应标准 SDK 29 维名称。
- 29 个执行器均为 `<motor>`，gear/gain 默认是 1，没有 actuator `forcerange`。
  `ctrlrange`：髋关节及腰 yaw 为 ±88 Nm、膝为 ±139 Nm、踝及腰 roll/pitch 为 ±50 Nm、
  肩/肘/腕 roll 为 ±25 Nm、腕 pitch/yaw 为 ±5 Nm；joint 的 `actuatorfrcrange` 与之相同。
- 两个 XML 均未设置 `<option timestep>`；载入后默认 0.002 s，程序仍强制设置为 0.002 s。
- `mj_name2id` 解析 29 个关节，再通过 `actuator_trnid[2*a]` 匹配执行器。
  任一缺失/重复、非 hinge 关节、未绑定执行器或非单位力矩 motor 都直接报错。
  力矩限幅取有效 ctrlrange、forcerange、joint actuatorfrcrange 的最严格对称界限。
  没有有效 ctrlrange 时按 SDK 序使用实机 88/139/25/5 Nm 表兜底。

## 观测与控制

每项观测先 clip 后 scale，进入该项自己的 RingBuffer。reset 后首次 push 用首帧回填全部 H 槽。
每项按最旧到最新展开，再按 YAML 的 term 顺序拼接。历史只在推理 tick 推进；
进入 RL 和重置均清除历史，`last_action` 保存上一原始 ONNX 输出，第一帧为零。
这些行为对齐 [Isaac Lab CircularBuffer](https://isaac-sim.github.io/IsaacLab/develop/_modules/isaaclab/utils/buffers/circular_buffer.html)
及 [ObservationManager](https://isaac-sim.github.io/IsaacLab/v2.2.0/_modules/isaaclab/managers/observation_manager.html)。

机身四元数使用 MuJoCo 的 wxyz，重力和世界系 freejoint 线速度通过共轭旋转到机身系；
freejoint qvel 的后三维已经是机身系角速度，直接读取。
Actor 只接收上述六项，不包含实际线速度。
摔倒条件为 `acos(clamp(-projected_gravity.z,-1,1))>1.05` 或 pelvis 距下方地形的高度 `<0.35`，
因此 yaw 不会造成误判。物理步后调用 `mj_forward` 同步姿态和速度对应的运动学状态。

500 Hz 显式 PD 只有一层：

```text
s = joint_ids_map[p]
q_des[p] = action[p] * scale[p] + offset[p]
tau[s] = clip(Kp[s] * (q_des[p] - q[s]) - Kd[s] * dq[s], -tau_max[s], tau_max[s])
ctrl[act_id[s]] = tau[s]
```

若动作 clip 非 null，作用于仿射变换后的目标位置，与
[Isaac Lab JointAction.process_actions](https://github.com/isaac-sim/IsaacLab/blob/v2.2.0/source/isaaclab/isaaclab/envs/mdp/actions/joint_actions.py)
一致。支持共享 `[min,max]`、每个 Policy 分量一对边界，或按具体关节名称正则匹配的字典。
观测 clip 支持共享边界或逐分量边界。

在 harness 模式中，STAND_UP 从模型的初始关节角度以 `3t²-2t³` 插值至默认角度。
此阶段的吊带用有界支撑力和阻尼矩将骨盆维持在约 0.79 m 的直立姿态。
进入 RL 的同一物理步清零所有物体的 `xfrc_applied`。RL 阶段可显式开启手动或定时推扰。
RL 每 `lround(step_dt/0.002)` 个物理步推理一次，并在间隔内保持 q_des。
step_dt 必须是 0.002 的整数倍。E_STOP 将 Kp 项清零，仅保留 `-Kd*dq` 的限幅阻尼。

## 评测与校验

评测仅包含 RL_WALK；每个物理步采样一次机身系 `[vx,vy,wz]` 与该步命令的误差，分别输出 RMSE。
“峰值力矩饱和比例”指一个 RL 物理步内达到限幅的关节数 / 29，再对全程取最大值。
推理计时只覆盖单次 CPU Session.Run，包含首次实际推理，P99 使用 nearest-rank。
`--debug-ticks N` 打印前 N 次 RL 推理的仿真时刻、骨盆高度、倾斜角、机身系重力与角速度，
以及相对关节角、原始动作和限幅后关节力矩的最大绝对值。诊断在当前推理步积分前记录，默认关闭。

压测开关默认关闭。`--payload-mass KG` 在 `pelvis` 加质量并按质量比缩放惯量，
`--payload-body NAME` 可选择其他刚体，`--com-offset X Y Z` 按刚体局部系偏移质心。
`--friction MU` 覆盖全部 world 静态几何体及相关显式接触对的滑动摩擦。
`--kp-scale F` 和 `--kd-scale F` 缩放显式 PD 增益。
`--action-delay-ms MS` 每 2 ms 推进一次目标位置队列，启动时预填站立目标。
时长须是 2 ms 的整数倍，Actor 历史仍记录原始推理动作。
`--headless --push-force N` 以 3 s 默认间隔和 0.15 s 默认时长施加世界系的
`+Y、-Y、+X、-X` 骨盆脉冲，可用 `--push-interval S` 和 `--push-duration S` 覆盖。
第一段脉冲在进入 RL 后经过一个间隔才开始。`--push-dv M/S` 则在每个周期开始时，
按机器人 yaw 朝向叠加一次水平速度增量。两种定时推扰互斥。

`--json-out PATH` 保存评测和终止原因。单足与世界静态地形存在法向力至少 1 N 的接触时计为支撑。
摆动净空从鞋底碰撞体的最低点测到其下方地形。完整摆动必须经历离地和落地，
首尾截断段不计入 `mean_peak_swing_clearance_m`。`max_foot_z_m` 仍记录踝连杆原点的最高世界 Z。
`leg_torque_sat_ratio` 是 12 个腿关节跨全部 RL 物理步的饱和比例，
`peak_torque_util` 是已限幅力矩相对上限的峰值，`push_impulse_ns` 是时间积分后的力脉冲冲量总量。
对应样本不存在时写 `null`。

YAML 同时提供 `velocity_limit`（rad/s）和 `saturation_effort`（N·m）时，PD 使用四象限线性力矩包络。
两项均为 SDK 序的 29 维有限正值数组，有效力矩上限仍取自 MuJoCo 模型。两项均省略时使用固定力矩上限。

评测 JSON 的 `mech_power_w` 是各步关节绝对机械功率之和的时间均值。
`cot` 除以机器人重量（含负载）和实测机身平面平均速率，速率低于 0.3 m/s 时为 `null`。
`torque_rate_rms` 对关节与 RL 物理步取 RMS，跳过首步。`all_torque_sat_ratio` 对 29 个关节及全部 RL 物理步统计触顶比例。
Duty 与 GRF 的 SI 计算为左右差值绝对值除以左右均值并转为百分比。Duty 以单足总法向力 ≥ 20 N 计承重支撑，
GRF 使用法向力时间积分。`foot_slip_mps` 对总法向力 ≥ 20 N 的足端支撑样本取世界系 XY 速率均值。

从仓库根目录运行评测矩阵，可传入多个策略。默认评测运行 M1/M2/M3 的全部协议时长，
`--quick` 保留所有 13 个条件并缩短试验时长，提前定时推扰。

```bash
python3 scripts/eval_matrix.py --quick --output-dir logs/eval_matrix \
  rough_full_seed42=policies/rough_full_seed42/exported/policy.onnx:policies/rough_full_seed42/params/deploy.yaml
```

`--suite v2` 增加 M4 宽速域和 M5 阶梯冲量工况。新增工况按设定指令运行，包含超出 YAML 训练范围的指令。
M5 每个力级独立运行，完成试验且实际施加脉冲计为存活。`--quick` 下 M5 运行 4 s，首个脉冲仍在 3 s。

```bash
python3 scripts/eval_matrix.py --suite v2 --quick \
  rough_full_seed42=policies/rough_full_seed42/exported/policy.onnx:policies/rough_full_seed42/params/deploy.yaml
```

输出包含 `results.csv`、`results.json`、`comparison.md` 和各次运行的原始日志。

`verify_onnx_parity.py` 使用固定种子 20261203 生成 16 个 `[1,480]` float32 正态样本，
将相同字节交给 Python ORT 和 `test_onnx_parity`，严格要求 `max_abs_diff < 1e-5`。
支持 `--policy` 和 `--cpp-bin`；二进制交换文件无头，使用当前主机 IEEE float32 字节序，完成后自动删除。
两侧均用 CPU EP、单线程、顺序执行并关闭线程忙等。

额外的 `test_sim_contracts` 通过 CTest 运行，验证历史初始化/回绕/重置、term-major 和 clip/scale 顺序、
配置维度及置换校验、名称优先级、动作正则 clip，以及非零 freejoint 地址、关节和执行器乱序、
力矩限幅、yaw 解耦、线/角速度坐标系、摔倒阈值、显式 PD、原始 last_action、10 步推理间隔和纯阻尼急停。
还检查 direct 重置时的实际姿态和速度，以及真实场景中 harness 的支撑高度、倾斜角和释放前后的外力。
测试模型与 YAML 只写入临时目录，结束后自动清理。

物理初值对齐后的三组 Day 1 原始日志保存在 `build/validation/standup_alignment/`。

## Phase 1C-1 多策略闭环

`g1_wbc_sim` 复用上述 MuJoCo 和 ONNX Runtime 基座，另需 OpenSSL Crypto
开发库（Debian/Ubuntu 的 `libssl-dev`）校验动作文件。准备各自的 ONNX 和
部署 YAML。运动配置可使用 `motion_track_term_major_v1`，包含 8 项单帧观测、
Policy 序动作字段、SDK 序 PD 增益与电机参数。也可沿用 Python 评估的 BaselineV2
电机模板，此时使用训练的 273D 观测和缩放。顶层 `action_clip` 限定归一化
动作，运动策略默认值为 10。动作块内的 `clip` 限定处理后的关节目标。

```bash
motion_run=logs/motion_tracking/phase1b_gate1_adaptive_500
baseline=policies/v2_baseline_v2_seed42
motion_bin=/tmp/g1_phase1b_bin
python scripts/export_motion_bin.py \
  --manifest motion/processed/phase1b_suite/motion_manifest.json --out "$motion_bin"
python scripts/verify_cpp_motion_parity.py \
  --policy "$motion_run/exported/policy.onnx" --config "$motion_run/params/deploy.yaml"

deploy_cpp/build/g1_wbc_sim \
  --model assets/g1/scene_29dof.xml \
  --loco-policy "$baseline/exported/policy.onnx" --loco-config "$baseline/params/deploy.yaml" \
  --motion-policy "$motion_run/exported/policy.onnx" --motion-config "$motion_run/params/deploy.yaml" \
  --motion "squat_stand=$motion_bin/squat_stand.g1m" \
  --headless --duration 10 --blend-steps 120 \
  --cmd-script '0:0.25,0,0;1.5:0,0,0;2.5:motion=squat_stand;8.6:0.25,0,0' \
  --json-out /tmp/g1_squat_blend120.json
```

`--motion ID=FILE` 可重复指定，启动时预加载。脚本时间须对齐 20 ms，事件
包括三轴速度、`motion=ID`、`loco` 和 `estop`。到达末帧时自动切回
`LOCO_V2`。混合结束且连续 10 个控制步满足平面速度 < 0.18 m/s、偏航角速度
绝对值 < 0.25 rad/s 后，才执行后续速度指令。非激活槽位每控制步从已应用的
目标角反算动作并更新历史。

默认混合持续 120 个物理步。用 `--blend-steps 0` 做硬切换对照。JSON 在每次切换
前后 0.5 s 内统计关节力矩变化率 RMS 的峰值、峰值力矩利用率、触顶比例和热同步
动作裁剪率。若提前急停，窗口仅使用已执行的物理步。用 `--record OUT.mp4`
替换 `--headless`，可录制 1280×720 @ 50 fps 并显示策略、混合进度和 sim_time。
推理超过 `--inference-timeout-ms`（默认 20 ms）、倾倒或动作超时会触发锁存急停。

`--phase-match-window K` 可在前 `K+1` 帧内用编码器位置和速度匹配起始相位，
默认 `0` 从首帧切入。`--entry-gate` 启用关节误差门控，`--entry-max-joint-err`
默认 `1.0 rad`。JSON 中的 `entry_diagnostics` 记录选中帧、关节位置和速度误差，
以及拒切原因。`post_return_metrics` 以 500 Hz 统计自动回切后有效行走指令期间的
时长、机身前向速度均值和指令追踪 RMSE。没有有效采样时，时长为 0，速度和 RMSE 为 `null`。

G1M v1 使用小端编码。16 字节头依次包含 `G1M\0` 和三个 uint32
（版本、帧数、帧率）。后接四段连续 float32 数组
`joint_pos[T,29]`、`joint_vel[T,29]`、`anchor_quat_wxyz[T,4]`
及 `anchor_pos_w[T,3]`，关节使用 `POLICY_JOINT_NAMES`。末尾 32 字节是
头及数组的 SHA-256 原始摘要。
