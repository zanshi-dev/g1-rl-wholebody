"""Simulator-independent rollout collection and telemetry."""

import torch

from .pose_pool import POSTURES


def validate_observation(obs, num_envs):

    expected = {
        "policy": (num_envs, 466),
        "critic": (num_envs, 481),
    }

    for key, shape in expected.items():

        value = obs[key]

        if value.shape != shape:
            raise ValueError(
                f"{key}: {value.shape} != {shape}"
            )

        if not torch.isfinite(value).all():
            raise FloatingPointError(
                f"Nonfinite {key} observation"
            )


@torch.no_grad()
def collect_rollout(env, model, buffer, obs):
    """Collect raw actions and actual pre-reset successors."""

    validate_observation(obs, env.num_envs)

    reward_sum = torch.zeros(
        4, device=buffer.device
    )

    terminated_count = 0
    truncated_count = 0

    clipped_sum = 0.0
    log_sums = {}

    completed_postures = []
    completed_stand = []
    completed_stable = []
    completed_force = []

    for _ in range(buffer.num_steps):

        # Store independent pre-step states.
        actor_obs = obs["policy"].clone()
        critic_obs = obs["critic"].clone()

        sample = model.act(
            actor_obs, critic_obs
        )

        action = sample["action"]

        if not torch.isfinite(action).all():
            raise FloatingPointError("Nonfinite PPO action")

        next_obs, rewards, terminated, truncated, extras = (
            env.step(action.clone())
        )

        if rewards.shape != (env.num_envs, 4):
            raise RuntimeError(
                f"Expected four reward groups: {rewards.shape}"
            )

        if not torch.isfinite(rewards).all():
            raise FloatingPointError("Nonfinite step rewards")

        terminated = terminated.reshape(-1, 1).bool()
        truncated = truncated.reshape(-1, 1).bool()

        if (terminated & truncated).any():
            raise RuntimeError("Overlapping done flags")

        # Never substitute next_obs here: it may contain
        # initial observations of a different episode.
        successor_actor = extras["next_actor_obs"]
        successor_critic = extras["next_critic_obs"]

        validate_observation(
            {
                "policy": successor_actor,
                "critic": successor_critic,
            },
            env.num_envs,
        )

        successor_value = model.value(
            successor_critic
        )

        # Nonfinite termination has no bootstrap.
        # Time-limit truncation retains its actual value.
        successor_value = torch.where(
            terminated,
            torch.zeros_like(successor_value),
            successor_value,
        )

        buffer.add(
            actor_obs=actor_obs,
            critic_obs=critic_obs,
            next_actor_obs=successor_actor,
            next_critic_obs=successor_critic,
            action=action,
            old_mean=sample["mean"],
            old_std=sample["std"],
            old_log_prob=sample["log_prob"],
            value=sample["value"],
            next_value=successor_value,
            reward_groups=rewards,
            terminated=terminated,
            truncated=truncated,
        )

        reward_sum += rewards.mean(dim=0)

        terminated_count += int(
            terminated.sum().item()
        )

        truncated_count += int(
            truncated.sum().item()
        )

        clipped_sum += float(
            (action.abs() > 10.0).float().mean().item()
        )

        for name, value in extras.get("log", {}).items():

            value = (
                float(value.item())
                if isinstance(value, torch.Tensor)
                else float(value)
            )

            log_sums[name] = (
                log_sums.get(name, 0.0) + value
            )

        if "completed_posture_id" in extras:

            completed_postures.append(
                extras["completed_posture_id"].detach().clone()
            )

            completed_stand.append(
                extras["completed_stand_success"].detach().clone()
            )

            completed_stable.append(
                extras["completed_stable_success"].detach().clone()
            )

            completed_force.append(
                extras["completed_assist_n"].detach().clone()
            )

        # Continue from post-reset observations.
        obs = next_obs

    steps = buffer.num_steps

    stats = {
        key: value / steps
        for key, value in log_sums.items()
    }

    stats["Rollout/terminated"] = terminated_count
    stats["Rollout/truncated"] = truncated_count
    stats["Rollout/action_clip_ratio"] = clipped_sum / steps

    for i, group in enumerate(
        ("task", "style", "regu", "post")
    ):
        stats[f"Rollout/step_reward_{group}"] = (
            float(reward_sum[i].item()) / steps
        )

    stats["Rollout/step_reward_total"] = (
        float(reward_sum.sum().item()) / steps
    )

    if completed_postures:

        posture = torch.cat(completed_postures)
        stood = torch.cat(completed_stand)
        stable = torch.cat(completed_stable)
        forces = torch.cat(completed_force)

        stats["Episode/count"] = posture.numel()

        if posture.numel():

            stats["Episode/stand_rate"] = (
                stood.float().mean().item()
            )

            stats["Episode/stable_rate"] = (
                stable.float().mean().item()
            )

            stats["Episode/mean_locked_assist_n"] = (
                forces.mean().item()
            )

            zero_force = forces == 0.0

            stats["Episode/zero_assist_count"] = (
                int(zero_force.sum().item())
            )

            if zero_force.any():

                stats["Episode/zero_assist_stand_rate"] = (
                    stood[zero_force].float().mean().item()
                )

                stats["Episode/zero_assist_stable_rate"] = (
                    stable[zero_force].float().mean().item()
                )

        for i, name in enumerate(POSTURES):

            mask = posture == i

            stats[f"Episode/{name}/count"] = (
                int(mask.sum().item())
            )

            if mask.any():

                stats[f"Episode/{name}/stand_rate"] = (
                    stood[mask].float().mean().item()
                )

                stats[f"Episode/{name}/stable_rate"] = (
                    stable[mask].float().mean().item()
                )

    return obs, stats
