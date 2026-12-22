"""Privileged observation contract for fall recovery."""

import torch


ACTOR_DIM = 466
PRIVILEGED_DIM = 15
CRITIC_DIM = ACTOR_DIM + PRIVILEGED_DIM

PRIVILEGED_TERMS = (
    ("base_lin_vel_b", 3),
    ("pelvis_height", 1),
    ("left_foot_force_w", 3),
    ("right_foot_force_w", 3),
    ("static_friction", 1),
    ("dynamic_friction", 1),
    ("torso_mass_delta", 1),
    ("applied_pull_force", 1),
    ("remaining_time_ratio", 1),
)

CRITIC_SLICES = {
    "clean_actor_obs": slice(0, ACTOR_DIM)
}

_offset = ACTOR_DIM

for _name, _dim in PRIVILEGED_TERMS:
    CRITIC_SLICES[_name] = slice(
        _offset, _offset + _dim
    )
    _offset += _dim

assert _offset == CRITIC_DIM


def build_critic_obs(
    clean_actor_obs,
    *,
    base_lin_vel_b,
    pelvis_height,
    left_foot_force_w,
    right_foot_force_w,
    static_friction,
    dynamic_friction,
    torso_mass_delta,
    applied_pull_force,
    remaining_time_ratio,
    check_finite=False,
):
    """Build [N, 481] before critic normalization.

    All privileged quantities use physical units.
    The actor history must not contain observation noise.
    """

    if (
        clean_actor_obs.ndim != 2
        or clean_actor_obs.shape[1] != ACTOR_DIM
    ):
        raise ValueError(
            "clean_actor_obs must have shape [N, 466]"
        )

    if not clean_actor_obs.is_floating_point():
        raise TypeError(
            "Actor observations must be floating point"
        )

    n = clean_actor_obs.shape[0]

    fields = {
        "base_lin_vel_b": base_lin_vel_b,
        "pelvis_height": pelvis_height,
        "left_foot_force_w": left_foot_force_w,
        "right_foot_force_w": right_foot_force_w,
        "static_friction": static_friction,
        "dynamic_friction": dynamic_friction,
        "torso_mass_delta": torso_mass_delta,
        "applied_pull_force": applied_pull_force,
        "remaining_time_ratio": remaining_time_ratio,
    }

    terms = [clean_actor_obs]

    for name, dim in PRIVILEGED_TERMS:
        value = fields[name]

        if not isinstance(value, torch.Tensor):
            raise TypeError(
                f"{name} must be a tensor"
            )

        if dim == 1 and value.shape == (n,):
            value = value.unsqueeze(-1)

        if value.shape != (n, dim):
            raise ValueError(
                f"{name}: expected {(n, dim)}, "
                f"got {tuple(value.shape)}"
            )

        if value.device != clean_actor_obs.device:
            raise ValueError(
                f"{name}: device mismatch"
            )

        if value.dtype != clean_actor_obs.dtype:
            raise TypeError(
                f"{name}: dtype mismatch"
            )

        terms.append(value)

    result = torch.cat(terms, dim=-1)

    if result.shape != (n, CRITIC_DIM):
        raise RuntimeError(
            "Critic observation dimension mismatch"
        )

    if check_finite:
        if not torch.isfinite(result).all():
            raise ValueError(
                "Non-finite critic observations"
            )

        ratio = fields["remaining_time_ratio"]

        if not ((ratio >= 0) & (ratio <= 1)).all():
            raise ValueError(
                "remaining_time_ratio outside [0, 1]"
            )

    return result
