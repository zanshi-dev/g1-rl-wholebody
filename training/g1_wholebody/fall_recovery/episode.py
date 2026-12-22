"""Recovery episode boundaries and locked assistance."""

import torch

from .curriculum import vertical_pull_force


def episode_done_masks(finite, episode_steps, max_steps=400):
    terminated = ~finite.bool()
    truncated = (episode_steps >= max_steps) & ~terminated
    return terminated, truncated


def locked_vertical_force(
    height,
    episode_force,
    fade_start=0.55,
    zero_height=0.70,
):
    if height.shape != episode_force.shape:
        raise ValueError("Height/assistance shape mismatch")

    fraction = vertical_pull_force(
        height, 1.0, fade_start, zero_height
    )

    force = fraction * episode_force

    return torch.where(
        torch.isfinite(height),
        force,
        torch.zeros_like(force),
    )


class LockedAssistance:
    """Existing episodes retain their original curriculum stage."""

    def __init__(self, num_envs, curriculum, device):
        self.curriculum = curriculum

        self.force_n = torch.zeros(
            num_envs, device=device
        )

        self.stage = torch.full(
            (num_envs,), -1,
            dtype=torch.long, device=device,
        )

    def reset(self, env_ids):
        self.force_n[env_ids] = self.curriculum.force_n

        self.stage[env_ids] = (
            self.curriculum.num_reductions
        )

    def observe_completed(self, env_ids, success):
        current = self.curriculum.num_reductions

        eligible = self.stage[env_ids] == current

        result = success[eligible]

        if result.numel() == 0:
            return False

        return self.curriculum.observe(result)

    def force(self, height):
        return locked_vertical_force(
            height,
            self.force_n,
            self.curriculum.cfg.fade_start_height,
            self.curriculum.cfg.zero_force_height,
        )


def successor_snapshot(policy, critic):
    """Independent storage, not a view into resettable caches."""

    return {
        "next_actor_obs": policy.detach().clone(),
        "next_critic_obs": critic.detach().clone(),
    }
