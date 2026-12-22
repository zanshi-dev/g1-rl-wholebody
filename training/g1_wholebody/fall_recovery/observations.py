"""Shared CPU/GPU observation contract for fall recovery."""

import torch

from g1_locomotion.contracts import POLICY_JOINT_NAMES


JOINT_DIM = 29
HISTORY_LENGTH = 5
FRAME_DIM = 93
ACTOR_OBS_DIM = 466
ACTION_DIM = 29

ACTION_SCALE = 0.5
ACTION_CLIP = 10.0

BETA_MIN = 0.4
BETA_MAX = 0.8
BETA_DEFAULT = 0.6

STEP_DT = 0.02

OBS_TERMS = (
    ("base_ang_vel", 3, 0.25),
    ("projected_gravity", 3, 1.0),
    ("joint_pos_rel", 29, 1.0),
    ("joint_vel", 29, 0.05),
    ("last_action", 29, 1.0),
)

assert len(POLICY_JOINT_NAMES) == JOINT_DIM
assert sum(d for _, d, _ in OBS_TERMS) == FRAME_DIM
assert HISTORY_LENGTH * FRAME_DIM + 1 == ACTOR_OBS_DIM


def build_actor_frame(
    base_ang_vel,
    projected_gravity,
    joint_pos,
    joint_vel,
    last_action,
    default_joint_pos,
):
    """Construct one scaled proprioceptive frame."""

    return torch.cat(
        (
            base_ang_vel * 0.25,
            projected_gravity,
            joint_pos - default_joint_pos,
            joint_vel * 0.05,
            last_action,
        ),
        dim=-1,
    )


def pack_actor_observation(history, beta):
    """Pack [B, 5, 93] history in term-major order."""

    if history.ndim != 3 or history.shape[1:] != (
        HISTORY_LENGTH, FRAME_DIM
    ):
        raise ValueError(
            f"Invalid history shape: {history.shape}"
        )

    if beta.ndim == 1:
        beta = beta.unsqueeze(-1)

    if beta.shape != (history.shape[0], 1):
        raise ValueError(
            f"Invalid beta shape: {beta.shape}"
        )

    terms = []
    start = 0

    for _, dim, _ in OBS_TERMS:
        end = start + dim

        terms.append(
            history[:, :, start:end].reshape(
                history.shape[0], -1
            )
        )

        start = end

    terms.append(beta)

    return torch.cat(terms, dim=-1)


class ActorHistory:
    """Batched history with per-environment reset."""

    def __init__(
        self,
        num_envs,
        device="cpu",
        dtype=torch.float32,
    ):
        self.buffer = torch.zeros(
            num_envs,
            HISTORY_LENGTH,
            FRAME_DIM,
            device=device,
            dtype=dtype,
        )

    def reset(self, env_ids, frame):
        """Fill all five history slots with reset frame."""

        self.buffer[env_ids] = (
            frame.unsqueeze(1).expand(
                -1, HISTORY_LENGTH, -1
            )
        )

    def append(self, frame):
        """Advance history by exactly one policy step."""

        if frame.shape != self.buffer[:, 0].shape:
            raise ValueError(
                f"Invalid frame shape: {frame.shape}"
            )

        self.buffer[:, :-1] = (
            self.buffer[:, 1:].clone()
        )

        self.buffer[:, -1] = frame

    def observation(self, beta):
        return pack_actor_observation(
            self.buffer, beta
        )


def sample_beta(
    num_envs,
    device="cpu",
    dtype=torch.float32,
    generator=None,
):
    """Sample episode-constant action rescaler."""

    return BETA_MIN + (
        BETA_MAX - BETA_MIN
    ) * torch.rand(
        num_envs,
        1,
        device=device,
        dtype=dtype,
        generator=generator,
    )


def action_to_joint_target(
    action,
    default_joint_pos,
    beta,
):
    """Return joint target and actual clipped action."""

    if beta.ndim == 1:
        beta = beta.unsqueeze(-1)

    clipped = action.clamp(
        -ACTION_CLIP, ACTION_CLIP
    )

    q_des = default_joint_pos + (
        beta * ACTION_SCALE
    ) * clipped

    return q_des, clipped


def reset_action_from_pose(
    joint_pos,
    default_joint_pos,
    beta,
):
    """Inverse action mapping for reset history.

    Returns:
        initial_action: clipped inverse action
        residual: reconstructed target minus reset pose

    The residual must be checked by the reset caller.
    """

    if beta.ndim == 1:
        beta = beta.unsqueeze(-1)

    raw_action = (
        joint_pos - default_joint_pos
    ) / (beta * ACTION_SCALE)

    reconstructed, initial_action = (
        action_to_joint_target(
            raw_action,
            default_joint_pos,
            beta,
        )
    )

    return initial_action, reconstructed - joint_pos
