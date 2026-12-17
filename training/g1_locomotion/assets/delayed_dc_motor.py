"""Explicit delayed DC motor with per-environment friction randomization."""

import torch
from isaaclab.actuators import DCMotor, DCMotorCfg
from isaaclab.utils import DelayBuffer, configclass
from isaaclab.utils.types import ArticulationActions

from .dc_motor_math import apply_joint_friction, clip_dc_motor_effort


class DelayedDCMotorActuator(DCMotor):
    def __init__(self, cfg, *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)
        self._env_indices = torch.arange(self._num_envs, device=self._device)
        self._position_delay = DelayBuffer(cfg.max_delay, self._num_envs, self._device)
        self._velocity_delay = DelayBuffer(cfg.max_delay, self._num_envs, self._device)
        self._effort_delay = DelayBuffer(cfg.max_delay, self._num_envs, self._device)
        self._coulomb_friction = self.computed_effort.new_zeros((self._num_envs, 1))
        self._viscous_friction = torch.zeros_like(self._coulomb_friction)

    def reset(self, env_ids):
        if isinstance(env_ids, torch.Tensor):
            env_ids = env_ids.to(device=self._device)
        ids = self._env_indices if env_ids is None else self._env_indices[env_ids]
        if ids.numel() == 0:
            return
        super().reset(ids)
        lags = torch.randint(self.cfg.min_delay, self.cfg.max_delay + 1, (ids.numel(),),
                             dtype=torch.int, device=self._device)
        # 三路命令共享同一环境的延迟，重置时仅清理这些环境的历史。
        for buffer in (self._position_delay, self._velocity_delay, self._effort_delay):
            buffer.set_time_lag(lags, ids)
            buffer.reset(ids)
        for values, bounds in ((self._coulomb_friction, self.cfg.coulomb_friction_range),
                               (self._viscous_friction, self.cfg.viscous_friction_range)):
            values[ids] = values.new_empty((ids.numel(), 1)).uniform_(*bounds)

    def _clip_effort(self, effort):
        # 复用 DCMotor 的 PD 路径和瞬时关节速度，裁剪上下界与 MuJoCo 部署保持一致。
        return clip_dc_motor_effort(effort, self._joint_vel, self.effort_limit,
                                    self._saturation_effort, self.velocity_limit)

    def compute(self, control_action: ArticulationActions, joint_pos, joint_vel) -> ArticulationActions:
        control_action.joint_positions = self._position_delay.compute(control_action.joint_positions)
        control_action.joint_velocities = self._velocity_delay.compute(control_action.joint_velocities)
        control_action.joint_efforts = self._effort_delay.compute(control_action.joint_efforts)
        action = super().compute(control_action, joint_pos, joint_vel)
        self.applied_effort = apply_joint_friction(self.applied_effort, joint_vel,
                                                  self._coulomb_friction, self._viscous_friction)
        action.joint_efforts = self.applied_effort
        return action


@configclass
class DelayedDCMotorActuatorCfg(DCMotorCfg):
    class_type: type = DelayedDCMotorActuator
    min_delay: int = 0
    max_delay: int = 2
    coulomb_friction_range: tuple[float, float] = (0.0, 0.0)
    viscous_friction_range: tuple[float, float] = (0.0, 0.0)
