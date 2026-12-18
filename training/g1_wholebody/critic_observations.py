"""Privileged observations, used exclusively during RL training."""

import torch

from .observations import (
    ACTOR_DIM,
    quat_mul,
    quat_conjugate,
    quat_to_6d,
)

from .rewards import (
    NUM_TRACK_BODIES,
    quat_rotate,
)


NUM_NON_ANCHOR_BODIES = NUM_TRACK_BODIES - 1

CRITIC_DIM = (
    ACTOR_DIM
    + 3
    + 3
    + 1
    + 2 * NUM_NON_ANCHOR_BODIES * 9
)

assert CRITIC_DIM == 478


def local_body_pose(state):
    """Non-anchor body poses in their own pelvis frame."""
    q_inv = quat_conjugate(state.quat[:, :1])

    offset = state.pos[:, 1:] - state.pos[:, :1]

    pos = quat_rotate(q_inv, offset)

    rot = quat_mul(
        q_inv,
        state.quat[:, 1:],
    )

    rot6 = quat_to_6d(rot)

    return torch.cat((pos, rot6), dim=-1)


def build_critic_obs(
    actor_obs,
    actual,
    target,
    ground_z=0.0,
):
    if actor_obs.ndim != 2:
        raise ValueError("Actor observations must be [N, D]")

    N = actor_obs.shape[0]

    if actor_obs.shape[-1] != ACTOR_DIM:
        raise ValueError("Actor observation dimension mismatch")

    pelvis_inv = quat_conjugate(
        actual.quat[:, 0]
    )

    base_lin_vel_b = quat_rotate(
        pelvis_inv, actual.lin_vel[:, 0]
    )

    anchor_pos_error_b = quat_rotate(
        pelvis_inv,
        target.pos[:, 0] - actual.pos[:, 0],
    )

    pelvis_height = (
        actual.pos[:, 0, 2] - ground_z
    ).reshape(N, 1)

    actual_pose = local_body_pose(actual).reshape(N, -1)
    target_pose = local_body_pose(target).reshape(N, -1)

    critic_obs = torch.cat((
        actor_obs,
        base_lin_vel_b,
        anchor_pos_error_b,
        pelvis_height,
        actual_pose,
        target_pose,
    ), dim=-1)

    if critic_obs.shape != (N, CRITIC_DIM):
        raise RuntimeError("Critic observation dimension mismatch")

    return critic_obs
