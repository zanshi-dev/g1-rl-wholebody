# 中文面试版修改记录

[中文成片](g1_wbc_demo_interview_cn.mp4) · [学习效率](learning_efficiency_cn.png) · [逐动作误差](per_action_errors_cn.png) · [初始扰动](perturbation_robustness_cn.png)

- 全片 60 秒。多技能动作跟踪与策略切换、策略切换平滑性对比、训练策略消融、动作切换准入检测分别从 00:02、00:26、00:36、00:48 开始，00:56 进入总结。
- 封面、字幕和三张图统一中文术语。画面保留原生策略状态、混合进度和仿真时钟。输出使用新文件名，原版视频、首页 GIF 和冻结图表保留。
- 273D 输入包含机身角速度、投影重力、相对关节位置和速度、上一动作、参考关节位置和速度预览、六维相对朝向。策略推理为 50 Hz，底层控制为 500 Hz，120 个底层步为 0.24 s。 [观测定义](../../training/g1_wholebody/observations.py) · [控制频率](../../deploy_cpp/include/policy_blender.hpp)
- 切换窗口为事件前后各 0.5 s。力矩变化率为每个底层步按 29 个关节计算的 RMS，再取窗口峰值。力矩饱和关节占比峰值是该窗口内，触及四象限电机包络的关节在单个底层步中占比的最大值。 [运行时统计](../../deploy_cpp/src/wbc_main.cpp) · [电机包络](../../deploy_cpp/include/dc_motor.hpp)
- 均匀采样按可用起始帧等概率抽样。自适应采样按历史失败风险分配权重，保留 20% 均匀采样。消融包含两种采样各五个检查点，每个检查点测试五种动作，每种动作有一次无扰动和五次扰动，共 300 次独立闭环。图表取自冻结 CSV，推理候选选择依据为末轮完整轨迹成功数与世界坐标系 MPKPE。 [采样实现](../../training/g1_wholebody/samplers.py) · [评估实现](../../scripts/eval_ablation_checkpoints.py)
- 跨语言结果取五段动作共 25 个快照上的最大绝对误差。保留转身反例、弓步强切跌倒和门控拒切。结尾注明单种子 MuJoCo 仿真、IK 下蹲参考、未做真机验证和未完成统一配置的五动作闭环。

使用带 Pillow、Matplotlib 和 FontTools 的 Python 环境，并安装 Noto Sans CJK SC。在已准备 Release 运行时和冻结输入的仓库根目录执行：

```bash
python scripts/record_phase1_demo.py --qa-dir "$(mktemp -d)"
```
