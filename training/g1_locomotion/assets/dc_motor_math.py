"""Tensor math shared by the training motor model and CPU contract tests."""

import torch


def dc_motor_effort_bounds(joint_vel, effort_limit, saturation_effort, velocity_limit):
    limit = torch.as_tensor(effort_limit, device=joint_vel.device)
    speed = joint_vel / velocity_limit
    # 超速时同向力矩减为零，反向制动仍受额定力矩限幅。
    upper = torch.minimum((saturation_effort * (1.0 - speed)).clamp_min(0.0), limit)
    lower = torch.maximum((saturation_effort * (-1.0 - speed)).clamp_max(0.0), -limit)
    return lower, upper


def clip_dc_motor_effort(torques, joint_vel, effort_limit, saturation_effort, velocity_limit):
    limit = torch.as_tensor(effort_limit, dtype=torques.dtype, device=torques.device)
    lower, upper = dc_motor_effort_bounds(joint_vel, limit, saturation_effort, velocity_limit)
    return torch.clamp(torques, min=lower, max=upper)


def apply_joint_friction(torques, joint_vel, coulomb, viscous):
    # 在零速附近用 tanh 平滑库仑摩擦，两个摩擦项都抵抗当前运动。
    return torques - (coulomb * torch.tanh(joint_vel / 0.1) + viscous * joint_vel)
