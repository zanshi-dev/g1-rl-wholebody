"""Whole-body tracking objectives and failure criteria."""

from dataclasses import dataclass

import torch

from .observations import (
    normalize_quat,
    quat_conjugate,
    quat_mul,
    heading_alignment,
)


TRACK_BODY_NAMES = (
    "pelvis",
    "torso_link",
    "left_knee_link",
    "right_knee_link",
    "left_ankle_roll_link",
    "right_ankle_roll_link",
    "left_shoulder_roll_link",
    "right_shoulder_roll_link",
    "left_elbow_link",
    "right_elbow_link",
    "left_wrist_yaw_link",
    "right_wrist_yaw_link",
)

NUM_TRACK_BODIES = len(TRACK_BODY_NAMES)


@dataclass(frozen=True)
class BodyState:
    pos: torch.Tensor
    quat: torch.Tensor
    lin_vel: torch.Tensor
    ang_vel: torch.Tensor


@dataclass(frozen=True)
class RewardCfg:
    anchor_pos_sigma: float = 0.12
    anchor_rot_sigma: float = 0.4
    body_pos_sigma: float = 0.10
    body_rot_sigma: float = 0.4
    body_lin_vel_sigma: float = 1.0
    body_ang_vel_sigma: float = 3.14

    anchor_pos_weight: float = 1.0
    anchor_rot_weight: float = 0.5
    body_pos_weight: float = 1.0
    body_rot_weight: float = 1.0
    body_lin_vel_weight: float = 1.0
    body_ang_vel_weight: float = 1.0

    action_rate_weight: float = 0.03
    joint_limit_weight: float = 10.0


def body_indices(body_names, device="cpu"):
    names = tuple(body_names)

    if len(set(names)) != len(names):
        raise ValueError("Duplicate body names")

    missing = set(TRACK_BODY_NAMES) - set(names)

    if missing:
        raise ValueError(f"Missing bodies: {missing}")

    return torch.tensor(
        [names.index(name) for name in TRACK_BODY_NAMES],
        dtype=torch.long,
        device=device,
    )


def select_body_state(frame, indices):
    return BodyState(
        pos=frame["body_pos_w"].index_select(1, indices),
        quat=frame["body_quat_w"].index_select(1, indices),
        lin_vel=frame["body_lin_vel_w"].index_select(1, indices),
        ang_vel=frame["body_ang_vel_w"].index_select(1, indices),
    )


def quat_rotate(q, v):
    """Rotate vectors by wxyz unit quaternions."""
    q = normalize_quat(q)

    xyz = q[..., 1:]

    t = 2.0 * torch.linalg.cross(xyz, v, dim=-1)

    return v + q[..., :1] * t + torch.linalg.cross(
        xyz, t, dim=-1
    )


def quat_angle(a, b):
    """Shortest rotation angle in [0, pi]."""
    delta = normalize_quat(
        quat_mul(quat_conjugate(a), b)
    )

    return 2.0 * torch.atan2(
        torch.linalg.vector_norm(delta[..., 1:], dim=-1),
        delta[..., 0].abs(),
    )


def align_reference(ref, alignment, translation):
    """
    Fixed episode transform.
    alignment: yaw-only quaternion [N, 4]
    translation: world-frame offset [N, 3]
    """
    q = alignment[:, None, :]

    return BodyState(
        pos=quat_rotate(q, ref.pos)
            + translation[:, None, :],

        quat=normalize_quat(
            quat_mul(q, ref.quat)
        ),

        lin_vel=quat_rotate(q, ref.lin_vel),
        ang_vel=quat_rotate(q, ref.ang_vel),
    )


def reanchor_body_poses(actual, target):
    """
    Non-anchor targets:
      align yaw to current pelvis,
      align XY to current pelvis,
      preserve reference pelvis height.
    """
    yaw = heading_alignment(
        actual.quat[:, 0],
        target.quat[:, 0],
    )[:, None, :]

    return _reanchor_body_poses(actual, target, yaw)


def _reanchor_body_poses(actual, target, yaw):
    origin = torch.cat((
        actual.pos[:, 0, :2],
        target.pos[:, 0, 2:3],
    ), dim=-1)

    offset = target.pos[:, 1:] - target.pos[:, :1]

    pos = quat_rotate(yaw, offset) + origin[:, None]

    quat = normalize_quat(
        quat_mul(yaw, target.quat[:, 1:])
    )

    return pos, quat


def squared_norm(x):
    return x.square().sum(dim=-1)


def tracking_errors(actual, target):
    yaw = heading_alignment(
        actual.quat[:, 0],
        target.quat[:, 0],
    )[:, None, :]

    target_pos, target_quat = _reanchor_body_poses(
        actual, target, yaw
    )
    target_lin_vel = quat_rotate(yaw, target.lin_vel[:, 1:])
    target_ang_vel = quat_rotate(yaw, target.ang_vel[:, 1:])

    return {
        "anchor_position": squared_norm(
            actual.pos[:, 0] - target.pos[:, 0]
        ),

        "anchor_orientation": quat_angle(
            actual.quat[:, 0], target.quat[:, 0]
        ).square(),

        "body_position": squared_norm(
            actual.pos[:, 1:] - target_pos
        ).mean(dim=1),

        "body_orientation": quat_angle(
            actual.quat[:, 1:], target_quat
        ).square().mean(dim=1),

        "body_linear_velocity": squared_norm(
            actual.lin_vel[:, 1:] - target_lin_vel
        ).mean(dim=1),

        "body_angular_velocity": squared_norm(
            actual.ang_vel[:, 1:] - target_ang_vel
        ).mean(dim=1),
    }


def tracking_reward(
    actual,
    target,
    joint_pos,
    soft_joint_limits,
    action,
    previous_action,
    cfg=RewardCfg(),
):
    errors = tracking_errors(actual, target)

    specifications = (
        ("anchor_position",
         cfg.anchor_pos_sigma, cfg.anchor_pos_weight),

        ("anchor_orientation",
         cfg.anchor_rot_sigma, cfg.anchor_rot_weight),

        ("body_position",
         cfg.body_pos_sigma, cfg.body_pos_weight),

        ("body_orientation",
         cfg.body_rot_sigma, cfg.body_rot_weight),

        ("body_linear_velocity",
         cfg.body_lin_vel_sigma, cfg.body_lin_vel_weight),

        ("body_angular_velocity",
         cfg.body_ang_vel_sigma, cfg.body_ang_vel_weight),
    )

    terms = {
        name: weight * torch.exp(
            -errors[name] / sigma**2
        )
        for name, sigma, weight in specifications
    }

    terms["action_rate"] = (
        -cfg.action_rate_weight
        * (action - previous_action).square().sum(dim=-1)
    )

    lower = soft_joint_limits[..., 0]
    upper = soft_joint_limits[..., 1]

    violation = (
        (lower - joint_pos).clamp_min(0)
        + (joint_pos - upper).clamp_min(0)
    )

    terms["joint_limit"] = (
        -cfg.joint_limit_weight
        * violation.sum(dim=-1)
    )

    reward = torch.stack(
        tuple(terms.values()), dim=-1
    ).sum(dim=-1)

    return reward, terms


def failure_mask(
    actual,
    target,
    ground_z=0.0,
    min_pelvis_height=0.35,
    max_height_error=0.25,
    max_tilt=0.8,
    max_xy_error=0.75,
):
    """Initial failure thresholds for squat tracking."""

    pelvis_height = actual.pos[:, 0, 2] - ground_z

    height_error = (
        actual.pos[:, 0, 2] - target.pos[:, 0, 2]
    ).abs()

    xy_error = torch.linalg.vector_norm(
        actual.pos[:, 0, :2] - target.pos[:, 0, :2],
        dim=-1,
    )

    up = torch.zeros_like(actual.pos[:, 0])
    up[:, 2] = 1.0

    robot_up = quat_rotate(actual.quat[:, 0], up)

    tilt = torch.acos(
        robot_up[:, 2].clamp(-1, 1)
    )

    finite = torch.ones_like(
        pelvis_height, dtype=torch.bool
    )

    for value in (
        actual.pos,
        actual.quat,
        actual.lin_vel,
        actual.ang_vel,
    ):
        finite &= torch.isfinite(value).flatten(1).all(1)

    return (
        (pelvis_height < min_pelvis_height)
        | (height_error > max_height_error)
        | (tilt > max_tilt)
        | (xy_error > max_xy_error)
        | (~finite)
    )
