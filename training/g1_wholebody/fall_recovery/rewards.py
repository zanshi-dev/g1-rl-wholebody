"""HoST-style grouped recovery rewards.

All reward terms are rates before multiplication by step_dt.
No Isaac Lab dependency.
"""

from dataclasses import dataclass

import torch

from .observations import STEP_DT


REWARD_GROUP_WEIGHTS = (1.0, 1.0, 1.0, 1.0)


@dataclass(frozen=True)
class RewardConfig:
    task_upright: float = 1.0
    task_lift: float = 1.0
    task_mid_height: float = 2.0
    task_stand_height: float = 3.0
    task_stand_upright: float = 2.0

    style_feet_contact: float = 1.0
    style_stance_width: float = 0.5
    style_pelvis_support: float = 1.0
    style_head_alignment: float = 0.5

    regu_action_rate: float = 0.02
    regu_soft_limits: float = 1.0
    regu_power: float = 0.0002
    regu_torque_rate: float = 0.00001
    regu_overload: float = 0.5
    regu_impact: float = 0.1

    post_lin_vel: float = 1.0
    post_ang_vel: float = 1.0
    post_default_pose: float = 2.0

    stance_width_target: float = 0.25
    stance_width_sigma: float = 0.12
    support_sigma: float = 0.12
    head_alignment_sigma: float = 0.15

    contact_force_threshold: float = 20.0
    impact_threshold_bw: float = 3.0

    post_lin_vel_sigma: float = 0.25
    post_ang_vel_sigma: float = 0.35
    post_joint_sigma: float = 0.35

    step_dt: float = STEP_DT


@dataclass
class RecoveryRewardState:
    # All positions are world-frame positions.
    # pelvis_height is relative to local ground.
    pelvis_height: torch.Tensor
    pelvis_pos: torch.Tensor
    head_pos: torch.Tensor
    feet_pos: torch.Tensor

    projected_gravity: torch.Tensor
    base_lin_vel: torch.Tensor
    base_ang_vel: torch.Tensor

    joint_pos: torch.Tensor
    joint_vel: torch.Tensor
    default_joint_pos: torch.Tensor

    soft_joint_lower: torch.Tensor
    soft_joint_upper: torch.Tensor

    action: torch.Tensor
    previous_action: torch.Tensor

    # Applied torques, not position targets.
    torque: torch.Tensor
    previous_torque: torch.Tensor

    # Unclipped requested motor torque.
    requested_torque: torch.Tensor

    # Velocity-dependent four-quadrant torque bounds.
    torque_lower: torch.Tensor
    torque_upper: torch.Tensor

    # Positive vertical foot forces, [N, 2].
    foot_vertical_force: torch.Tensor

    # Peak contact-force norm across bodies/substeps.
    peak_contact_force: torch.Tensor

    # Actual robot mass including mass randomization.
    robot_mass: torch.Tensor


def ramp(x, lower, upper):
    if upper <= lower:
        raise ValueError("Invalid ramp interval")

    return (
        (x - lower) / (upper - lower)
    ).clamp(0.0, 1.0)


def gaussian(error_squared, sigma):
    return torch.exp(
        -error_squared / (sigma * sigma)
    )


def squared_norm(x):
    return x.square().sum(dim=-1)


def tilt_from_gravity(projected_gravity):
    norm = torch.linalg.vector_norm(
        projected_gravity, dim=-1
    ).clamp_min(1e-8)

    upright = (
        -projected_gravity[:, 2] / norm
    ).clamp(-1.0, 1.0)

    return torch.acos(upright)


def task_rewards(state, cfg):
    h = state.pelvis_height.reshape(-1)

    tilt = tilt_from_gravity(
        state.projected_gravity
    )

    upright = (
        1.0 - tilt / torch.pi
    ).clamp(0.0, 1.0)

    # Stage 1 fades out over the overlap interval.
    stage1 = 1.0 - ramp(h, 0.25, 0.28)

    # Stage 2 rises from 0.25 m to 0.55 m.
    stage2 = ramp(h, 0.25, 0.55)

    # Stage 3 targets 0.75 m.
    stage3 = ramp(h, 0.55, 0.75)

    # Preserve the accumulated height reward
    # instead of removing it at stage boundaries.
    return {
        "task/upright": (
            cfg.task_upright
            * stage1 * upright
        ),
        "task/lift": (
            cfg.task_lift
            * ramp(h, 0.05, 0.28)
        ),
        "task/mid_height": (
            cfg.task_mid_height * stage2
        ),
        "task/stand_height": (
            cfg.task_stand_height * stage3
        ),
        "task/stand_upright": (
            cfg.task_stand_upright
            * ramp(h, 0.50, 0.55)
            * upright.square()
        ),
    }


def style_rewards(state, cfg):
    h = state.pelvis_height.reshape(-1)

    # Suppress standing-style rewards during
    # the initial ground recovery phase.
    gate = ramp(h, 0.28, 0.55)

    forces = state.foot_vertical_force.clamp_min(0.0)

    support = (
        forces / cfg.contact_force_threshold
    ).clamp(0.0, 1.0)

    both_feet = support.prod(dim=-1)

    left = state.feet_pos[:, 0, :2]
    right = state.feet_pos[:, 1, :2]
    pelvis = state.pelvis_pos[:, :2]

    foot_axis = right - left

    width = torch.linalg.vector_norm(
        foot_axis, dim=-1
    )

    width_reward = gaussian(
        (width - cfg.stance_width_target).square(),
        cfg.stance_width_sigma,
    )

    # Distance from pelvis projection to the
    # segment connecting the two foot centers.
    fraction = (
        ((pelvis - left) * foot_axis).sum(dim=-1)
        / squared_norm(foot_axis).clamp_min(1e-8)
    ).clamp(0.0, 1.0)

    closest = (
        left + fraction.unsqueeze(-1) * foot_axis
    )

    support_error = squared_norm(
        pelvis - closest
    )

    pelvis_reward = gaussian(
        support_error,
        cfg.support_sigma,
    )

    head_offset = (
        state.head_pos - state.pelvis_pos
    )

    head_reward = gaussian(
        squared_norm(head_offset[:, :2]),
        cfg.head_alignment_sigma,
    )

    # A head below the pelvis is never rewarded.
    head_reward = head_reward * (
        head_offset[:, 2] > 0.0
    ).to(head_reward.dtype)

    return {
        "style/feet_contact": (
            cfg.style_feet_contact
            * gate * both_feet
        ),
        "style/stance_width": (
            cfg.style_stance_width
            * gate * both_feet * width_reward
        ),
        "style/pelvis_support": (
            cfg.style_pelvis_support
            * gate * both_feet * pelvis_reward
        ),
        "style/head_alignment": (
            cfg.style_head_alignment
            * gate * head_reward
        ),
    }


def regularization_rewards(state, cfg):
    action_rate = squared_norm(
        state.action - state.previous_action
    )

    lower_error = (
        state.soft_joint_lower - state.joint_pos
    ).clamp_min(0.0)

    upper_error = (
        state.joint_pos - state.soft_joint_upper
    ).clamp_min(0.0)

    soft_limit_error = (
        lower_error.square()
        + upper_error.square()
    ).sum(dim=-1)

    # Absolute mechanical power penalizes both
    # motoring and braking effort.
    power = (
        state.torque * state.joint_vel
    ).abs().sum(dim=-1)

    torque_rate = squared_norm(
        (state.torque - state.previous_torque)
        / cfg.step_dt
    )

    # Measure requested torque outside the actual
    # velocity-dependent four-quadrant envelope.
    overload_positive = (
        state.requested_torque - state.torque_upper
    ).clamp_min(0.0)

    overload_negative = (
        state.torque_lower - state.requested_torque
    ).clamp_min(0.0)

    nominal_capacity = torch.maximum(
        state.torque_upper.abs(),
        state.torque_lower.abs(),
    ).clamp_min(1.0)

    overload = (
        (overload_positive / nominal_capacity).square()
        + (overload_negative / nominal_capacity).square()
    ).sum(dim=-1)

    body_weight = (
        state.robot_mass.reshape(-1) * 9.81
    ).clamp_min(1.0)

    impact = (
        state.peak_contact_force.reshape(-1)
        / body_weight
        - cfg.impact_threshold_bw
    ).clamp_min(0.0).square()

    return {
        "regu/action_rate": (
            -cfg.regu_action_rate * action_rate
        ),
        "regu/soft_limits": (
            -cfg.regu_soft_limits * soft_limit_error
        ),
        "regu/power": (
            -cfg.regu_power * power
        ),
        "regu/torque_rate": (
            -cfg.regu_torque_rate * torque_rate
        ),
        "regu/overload": (
            -cfg.regu_overload * overload
        ),
        "regu/impact": (
            -cfg.regu_impact * impact
        ),
    }


def post_rewards(state, cfg):
    h = state.pelvis_height.reshape(-1)

    tilt = tilt_from_gravity(
        state.projected_gravity
    )

    gate = (
        (h >= 0.68) & (tilt < 0.22)
    ).to(h.dtype)

    lin_reward = gaussian(
        squared_norm(state.base_lin_vel),
        cfg.post_lin_vel_sigma,
    )

    ang_reward = gaussian(
        squared_norm(state.base_ang_vel),
        cfg.post_ang_vel_sigma,
    )

    joint_error = (
        state.joint_pos - state.default_joint_pos
    ).square().mean(dim=-1)

    pose_reward = gaussian(
        joint_error,
        cfg.post_joint_sigma,
    )

    return {
        "post/lin_vel": (
            cfg.post_lin_vel * gate * lin_reward
        ),
        "post/ang_vel": (
            cfg.post_ang_vel * gate * ang_reward
        ),
        "post/default_pose": (
            cfg.post_default_pose * gate * pose_reward
        ),
    }


def compute_recovery_rewards(state, cfg=None):
    """Return [N, 4] step rewards and unscaled rates."""

    cfg = RewardConfig() if cfg is None else cfg

    terms = {}
    groups = []

    for function in (
        task_rewards,
        style_rewards,
        regularization_rewards,
        post_rewards,
    ):
        group_terms = function(state, cfg)

        terms.update(group_terms)

        groups.append(
            torch.stack(
                tuple(group_terms.values()),
                dim=-1,
            ).sum(dim=-1)
        )

    rates = torch.stack(groups, dim=-1)

    return rates * cfg.step_dt, rates, terms
