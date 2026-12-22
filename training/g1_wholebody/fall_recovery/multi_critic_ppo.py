"""Independent multi-critic PPO core for fall recovery.

No Isaac Lab dependency.
"""

from dataclasses import dataclass

import torch
from torch import nn
from torch.distributions import Normal

from .observations import ACTOR_OBS_DIM, ACTION_DIM


CRITIC_OBS_DIM = 481

REWARD_GROUPS = (
    "task",
    "style",
    "regu",
    "post",
)

NUM_REWARD_GROUPS = len(REWARD_GROUPS)


@dataclass(frozen=True)
class PPOConfig:
    num_steps_per_env: int = 24
    gamma: float = 0.99
    lam: float = 0.95
    clip_param: float = 0.2
    value_loss_coef: float = 1.0
    entropy_coef: float = 0.005
    num_learning_epochs: int = 5
    num_mini_batches: int = 4
    learning_rate: float = 1e-3
    desired_kl: float = 0.01
    max_grad_norm: float = 1.0
    init_noise_std: float = 1.0

    use_clipped_value_loss: bool = True
    schedule: str = "adaptive"

    lambda_l2c2_actor: float = 0.1
    lambda_l2c2_critic: float = 0.1

    min_learning_rate: float = 1e-5
    max_learning_rate: float = 1e-2


def build_mlp(input_dim, output_dim, hidden_dims):
    layers = []
    previous = input_dim

    for width in hidden_dims:
        layers.extend((
            nn.Linear(previous, width),
            nn.ELU(),
        ))
        previous = width

    layers.append(
        nn.Linear(previous, output_dim)
    )

    return nn.Sequential(*layers)


class RunningNormalizer(nn.Module):
    """Running population moments, updated explicitly.

    Statistics remain fixed during each rollout and
    its subsequent PPO optimization.
    """

    def __init__(self, dim, eps=1e-5):
        super().__init__()

        self.eps = eps

        self.register_buffer(
            "mean", torch.zeros(dim)
        )

        self.register_buffer(
            "var", torch.ones(dim)
        )

        self.register_buffer(
            "count",
            torch.zeros((), dtype=torch.float64),
        )

    @torch.no_grad()
    def update(self, x):
        x = x.detach().reshape(
            -1, self.mean.numel()
        )

        if x.shape[0] == 0:
            return

        if not torch.isfinite(x).all():
            raise ValueError(
                "Nonfinite critic observations"
            )

        batch_mean = x.mean(dim=0)
        batch_var = x.var(
            dim=0, unbiased=False
        )

        n = x.shape[0]

        if self.count.item() == 0:
            self.mean.copy_(batch_mean)
            self.var.copy_(batch_var)
            self.count.fill_(n)
            return

        total = self.count + n

        old_fraction = (
            self.count / total
        ).to(x.dtype)

        new_fraction = (
            n / total
        ).to(x.dtype)

        delta = batch_mean - self.mean

        new_mean = (
            self.mean + delta * new_fraction
        )

        new_var = (
            old_fraction * self.var
            + new_fraction * batch_var
            + old_fraction * new_fraction
            * delta.square()
        )

        self.mean.copy_(new_mean)
        self.var.copy_(new_var.clamp_min(0.0))
        self.count.copy_(total)

    def forward(self, x):
        return (
            x - self.mean
        ) * torch.rsqrt(
            self.var + self.eps
        )


class MultiCriticActorCritic(nn.Module):
    """One deployable actor and independent value MLPs."""

    def __init__(
        self,
        actor_obs_dim=ACTOR_OBS_DIM,
        critic_obs_dim=CRITIC_OBS_DIM,
        action_dim=ACTION_DIM,
        critic_mode="multi",
        hidden_dims=(512, 256, 128),
        init_noise_std=1.0,
    ):
        super().__init__()

        if critic_mode not in ("multi", "single"):
            raise ValueError(
                f"Invalid critic mode: {critic_mode}"
            )

        if init_noise_std <= 0:
            raise ValueError(
                "Noise std must be positive"
            )

        self.critic_mode = critic_mode
        self.num_critics = (
            4 if critic_mode == "multi" else 1
        )

        self.actor_obs_dim = actor_obs_dim
        self.critic_obs_dim = critic_obs_dim
        self.action_dim = action_dim

        self.actor = build_mlp(
            actor_obs_dim,
            action_dim,
            hidden_dims,
        )

        self.critics = nn.ModuleList([
            build_mlp(
                critic_obs_dim,
                1,
                hidden_dims,
            )
            for _ in range(self.num_critics)
        ])

        self.critic_normalizer = (
            RunningNormalizer(critic_obs_dim)
        )

        self.log_std = nn.Parameter(
            torch.full(
                (action_dim,),
                float(init_noise_std),
            ).log()
        )

    def forward(self, actor_obs):
        """Deterministic actor, suitable for ONNX."""
        return self.actor(actor_obs)

    def distribution(self, actor_obs):
        mean = self(actor_obs)

        std = self.log_std.exp().expand_as(mean)

        return Normal(mean, std)

    def value(self, critic_obs):
        normalized = self.critic_normalizer(
            critic_obs
        )

        return torch.cat([
            head(normalized)
            for head in self.critics
        ], dim=-1)

    @torch.no_grad()
    def act(self, actor_obs, critic_obs):
        dist = self.distribution(actor_obs)
        action = dist.sample()

        return {
            "action": action,
            "log_prob": dist.log_prob(
                action
            ).sum(dim=-1, keepdim=True),
            "value": self.value(critic_obs),
            "mean": dist.mean,
            "std": dist.stddev,
        }

    def evaluate_actions(
        self,
        actor_obs,
        critic_obs,
        action,
    ):
        dist = self.distribution(actor_obs)

        return {
            "log_prob": dist.log_prob(
                action
            ).sum(dim=-1, keepdim=True),
            "entropy": dist.entropy().sum(
                dim=-1, keepdim=True
            ),
            "value": self.value(critic_obs),
            "mean": dist.mean,
            "std": dist.stddev,
        }


def validate_reward_weights(weights, reference):
    weights = torch.as_tensor(
        weights,
        device=reference.device,
        dtype=reference.dtype,
    )

    if weights.shape != (NUM_REWARD_GROUPS,):
        raise ValueError(
            "Expected four reward group weights"
        )

    if (
        not torch.isfinite(weights).all()
        or (weights < 0).any()
        or weights.sum() <= 0
    ):
        raise ValueError(
            "Invalid reward group weights"
        )

    return weights


def aggregate_rewards(
    rewards,
    reward_weights,
    critic_mode,
):
    """Identical reward groups and weights in both modes."""

    if rewards.shape[-1] != NUM_REWARD_GROUPS:
        raise ValueError(
            "Expected four reward groups"
        )

    weights = validate_reward_weights(
        reward_weights, rewards
    )

    if critic_mode == "multi":
        return rewards

    if critic_mode == "single":
        return (
            rewards * weights
        ).sum(dim=-1, keepdim=True)

    raise ValueError(
        f"Invalid critic mode: {critic_mode}"
    )


@torch.no_grad()
def compute_gae(
    rewards,
    values,
    next_values,
    terminated,
    truncated,
    gamma=0.99,
    lam=0.95,
):
    """Independent GAE for tensors shaped [T, N, K].

    next_values must correspond to the actual successor
    state before any automatic environment reset.
    """

    if rewards.ndim != 3:
        raise ValueError(
            "Expected rewards [T, N, K]"
        )

    if (
        values.shape != rewards.shape
        or next_values.shape != rewards.shape
    ):
        raise ValueError(
            "Reward/value shape mismatch"
        )

    expected = (*rewards.shape[:2], 1)

    if (
        terminated.shape != expected
        or truncated.shape != expected
    ):
        raise ValueError(
            "Expected done flags [T, N, 1]"
        )

    terminated = terminated.bool()
    truncated = truncated.bool()

    # Time limits bootstrap from the pre-reset state.
    bootstrap = ~terminated

    # Neither termination nor truncation may propagate
    # advantages into a different episode.
    continuation = ~(
        terminated | truncated
    )

    safe_next_values = torch.where(
        bootstrap,
        next_values,
        torch.zeros_like(next_values),
    )

    delta = (
        rewards
        + gamma * safe_next_values
        - values
    )

    advantages = torch.zeros_like(rewards)
    running = torch.zeros_like(rewards[0])

    for t in reversed(range(rewards.shape[0])):
        running = (
            delta[t]
            + gamma * lam
            * torch.where(
                continuation[t],
                running,
                torch.zeros_like(running),
            )
        )

        advantages[t] = running

    returns = advantages + values

    return advantages, returns


def normalize_advantages(
    advantages,
    eps=1e-8,
):
    """Normalize each critic independently over T and N."""

    if advantages.ndim != 3:
        raise ValueError(
            "Expected advantages [T, N, K]"
        )

    mean = advantages.mean(
        dim=(0, 1), keepdim=True
    )

    std = advantages.std(
        dim=(0, 1),
        unbiased=False,
        keepdim=True,
    )

    return (
        advantages - mean
    ) / (std + eps)


def combine_advantages(
    advantages,
    reward_weights,
    critic_mode,
    rewards=None,
):
    normalized = normalize_advantages(
        advantages
    )

    weights = validate_reward_weights(
        reward_weights, advantages
    )

    if critic_mode == "multi":
        if advantages.shape[-1] != 4:
            raise ValueError(
                "Multi mode requires four heads"
            )

        # Prevent low-signal critic residuals from
        # becoming unit-variance policy advantages.
        std = advantages.std(
            dim=(0, 1),
            unbiased=False,
            keepdim=True,
        )

        active = (std >= 1e-3) & (weights > 0)

        if rewards is not None:
            if rewards.shape != advantages.shape:
                raise ValueError(
                    "Reward/advantage shape mismatch"
                )

            reward_signal = rewards.abs().amax(
                dim=(0, 1), keepdim=True
            )

            active = active & (reward_signal >= 1e-6)

        normalized = torch.where(
            active,
            normalized,
            torch.zeros_like(normalized),
        )

        effective_weights = (
            weights * active.to(advantages.dtype)
        )

        total_weight = effective_weights.sum(
            dim=-1, keepdim=True
        )

        denominator = torch.where(
            total_weight > 0,
            total_weight,
            torch.ones_like(total_weight),
        )

        combined = (
            normalized * effective_weights
        ).sum(dim=-1, keepdim=True) / denominator

    elif critic_mode == "single":
        if advantages.shape[-1] != 1:
            raise ValueError(
                "Single mode requires one head"
            )

        combined = normalized

    else:
        raise ValueError(
            f"Invalid critic mode: {critic_mode}"
        )

    return combined, normalized


class RolloutBuffer:
    """Fixed-length rollout with explicit successor states."""

    def __init__(
        self,
        num_steps,
        num_envs,
        actor_obs_dim=ACTOR_OBS_DIM,
        critic_obs_dim=CRITIC_OBS_DIM,
        action_dim=ACTION_DIM,
        critic_mode="multi",
        device="cpu",
    ):
        if critic_mode not in ("multi", "single"):
            raise ValueError("Invalid critic mode")

        self.num_steps = num_steps
        self.num_envs = num_envs
        self.critic_mode = critic_mode

        self.num_critics = (
            4 if critic_mode == "multi" else 1
        )

        self.device = torch.device(device)
        self.step = 0
        self.ready = False

        shape = (num_steps, num_envs)

        def zeros(dim, dtype=torch.float32):
            return torch.zeros(
                *shape, dim,
                device=device,
                dtype=dtype,
            )

        self.data = {
            "actor_obs": zeros(actor_obs_dim),
            "next_actor_obs": zeros(actor_obs_dim),
            "critic_obs": zeros(critic_obs_dim),
            "next_critic_obs": zeros(critic_obs_dim),
            "action": zeros(action_dim),
            "old_mean": zeros(action_dim),
            "old_std": zeros(action_dim),
            "old_log_prob": zeros(1),
            "value": zeros(self.num_critics),
            "next_value": zeros(self.num_critics),
            "reward_groups": zeros(4),
            "terminated": zeros(1, torch.bool),
            "truncated": zeros(1, torch.bool),
            "non_terminal_mask": zeros(1, torch.bool),
        }

    @torch.no_grad()
    def add(self, **transition):
        if self.step >= self.num_steps:
            raise RuntimeError("Rollout buffer full")

        required = set(self.data) - {
            "non_terminal_mask"
        }

        if set(transition) != required:
            raise ValueError(
                f"Missing: {required-set(transition)}, "
                f"Extra: {set(transition)-required}"
            )

        for name in required:
            target = self.data[name][self.step]
            value = transition[name]

            if value.shape != target.shape:
                raise ValueError(
                    f"{name}: {value.shape} "
                    f"!= {target.shape}"
                )

        for name in required:
            self.data[name][self.step].copy_(
                transition[name].detach()
            )

        # Exclude all episode boundaries from L2C2.
        self.data["non_terminal_mask"][
            self.step
        ] = ~(
            transition["terminated"].bool()
            | transition["truncated"].bool()
        )

        self.step += 1

    @torch.no_grad()
    def finish(
        self,
        reward_weights,
        gamma=0.99,
        lam=0.95,
    ):
        if self.step != self.num_steps:
            raise RuntimeError("Incomplete rollout")

        d = self.data

        rewards = aggregate_rewards(
            d["reward_groups"],
            reward_weights,
            self.critic_mode,
        )

        advantages, returns = compute_gae(
            rewards,
            d["value"],
            d["next_value"],
            d["terminated"],
            d["truncated"],
            gamma,
            lam,
        )

        combined, normalized = combine_advantages(
            advantages,
            reward_weights,
            self.critic_mode,
            rewards=rewards,
        )

        d["advantages_raw"] = advantages
        d["advantages_normalized"] = normalized
        d["advantages"] = combined
        d["returns"] = returns

        self.ready = True

    def mini_batches(
        self,
        num_mini_batches,
        num_epochs=1,
        generator=None,
    ):
        if not self.ready:
            raise RuntimeError(
                "Call finish before mini_batches"
            )

        size = self.num_steps * self.num_envs

        if not 1 <= num_mini_batches <= size:
            raise ValueError(
                "Invalid mini-batch count"
            )

        flat = {
            name: tensor.reshape(
                size, *tensor.shape[2:]
            )
            for name, tensor in self.data.items()
        }

        for _ in range(num_epochs):
            indices = torch.randperm(
                size,
                device=self.device,
                generator=generator,
            )

            for idx in torch.tensor_split(
                indices, num_mini_batches
            ):
                yield {
                    name: tensor[idx]
                    for name, tensor in flat.items()
                }

    def clear(self):
        # Derived rollout fields must not become inputs
        # required by add() during the next iteration.
        for key in (
            "advantages_raw",
            "advantages_normalized",
            "advantages",
            "returns",
        ):
            self.data.pop(key, None)

        self.step = 0
        self.ready = False


def interpolate_observations(
    actor_obs,
    next_actor_obs,
    critic_obs,
    next_critic_obs,
    non_terminal_mask,
    u=None,
    generator=None,
):
    """Interpolate valid adjacent states only.

    The same scalar u is used for actor and critic
    observations belonging to each transition.
    """

    n = actor_obs.shape[0]

    if (
        actor_obs.shape != next_actor_obs.shape
        or critic_obs.shape != next_critic_obs.shape
        or critic_obs.shape[0] != n
        or non_terminal_mask.shape != (n, 1)
    ):
        raise ValueError(
            "Invalid L2C2 transition shapes"
        )

    valid = non_terminal_mask[:, 0].bool()

    a0 = actor_obs[valid]
    a1 = next_actor_obs[valid]

    c0 = critic_obs[valid]
    c1 = next_critic_obs[valid]

    if u is None:
        u = torch.rand(
            a0.shape[0], 1,
            device=a0.device,
            dtype=a0.dtype,
            generator=generator,
        )
    else:
        if u.shape != (n, 1):
            raise ValueError("Expected u [N, 1]")

        u = u[valid]

        if (
            not torch.isfinite(u).all()
            or (u < 0).any()
            or (u > 1).any()
        ):
            raise ValueError("Invalid interpolation u")

    a_bar = a0 + u * (a1 - a0)
    c_bar = c0 + u * (c1 - c0)

    return a0, a_bar, c0, c_bar


def compute_l2c2_loss(
    model,
    batch,
    u=None,
    generator=None,
    enable_actor=True,
    enable_critic=True,
):
    """Local output consistency at interpolated states."""

    zero = next(model.parameters()).new_zeros(())

    if not enable_actor and not enable_critic:
        return zero, zero

    a0, a_bar, c0, c_bar = (
        interpolate_observations(
            batch["actor_obs"],
            batch["next_actor_obs"],
            batch["critic_obs"],
            batch["next_critic_obs"],
            batch["non_terminal_mask"],
            u=u,
            generator=generator,
        )
    )

    if a0.shape[0] == 0:
        return zero, zero

    actor_loss = zero
    critic_loss = zero

    if enable_actor:
        actor_loss = (
            model(a_bar) - model(a0)
        ).square().mean()

    if enable_critic:
        critic_loss = (
            model.value(c_bar)
            - model.value(c0)
        ).square().mean()

    return actor_loss, critic_loss


def clipped_policy_loss(
    new_log_prob,
    old_log_prob,
    advantages,
    clip_param,
):
    ratio = (
        new_log_prob - old_log_prob
    ).exp()

    surrogate = ratio * advantages

    clipped = ratio.clamp(
        1.0 - clip_param,
        1.0 + clip_param,
    ) * advantages

    return -torch.minimum(
        surrogate, clipped
    ).mean()


def per_head_value_loss(
    values,
    old_values,
    returns,
    clip_param,
    use_clipped=True,
):
    loss = (
        values - returns
    ).square()

    if use_clipped:
        clipped_values = old_values + (
            values - old_values
        ).clamp(
            -clip_param,
            clip_param,
        )

        clipped_loss = (
            clipped_values - returns
        ).square()

        loss = torch.maximum(
            loss, clipped_loss
        )

    return loss.mean(dim=0)


@torch.no_grad()
def gaussian_kl(
    old_mean,
    old_std,
    new_mean,
    new_std,
):
    """KL(old policy || new policy)."""

    kl = (
        torch.log(new_std / old_std)
        + (
            old_std.square()
            + (old_mean - new_mean).square()
        ) / (2.0 * new_std.square())
        - 0.5
    )

    return kl.sum(dim=-1).mean().clamp_min(0.0)


class MultiCriticPPO:
    """PPO with independent value heads and L2C2."""

    def __init__(
        self,
        model,
        reward_weights,
        cfg=None,
    ):
        self.model = model

        self.cfg = (
            PPOConfig() if cfg is None else cfg
        )

        self.reward_weights = (
            validate_reward_weights(
                reward_weights,
                next(model.parameters()),
            ).detach().clone()
        )

        if self.cfg.schedule not in (
            "adaptive", "fixed"
        ):
            raise ValueError("Invalid LR schedule")

        if (
            self.cfg.lambda_l2c2_actor < 0
            or self.cfg.lambda_l2c2_critic < 0
        ):
            raise ValueError(
                "L2C2 coefficients must be nonnegative"
            )

        self.learning_rate = self.cfg.learning_rate

        self.optimizer = torch.optim.Adam(
            model.parameters(),
            lr=self.learning_rate,
        )

    def adapt_learning_rate(self, kl):
        if self.cfg.schedule != "adaptive":
            return

        desired = self.cfg.desired_kl

        if desired <= 0:
            return

        if kl > 2.0 * desired:
            self.learning_rate = max(
                self.cfg.min_learning_rate,
                self.learning_rate / 1.5,
            )

        elif 0.0 < kl < 0.5 * desired:
            self.learning_rate = min(
                self.cfg.max_learning_rate,
                self.learning_rate * 1.5,
            )

        for group in self.optimizer.param_groups:
            group["lr"] = self.learning_rate

    def compute_loss(
        self,
        batch,
        generator=None,
    ):
        cfg = self.cfg

        evaluated = self.model.evaluate_actions(
            batch["actor_obs"],
            batch["critic_obs"],
            batch["action"],
        )

        policy_loss = clipped_policy_loss(
            evaluated["log_prob"],
            batch["old_log_prob"],
            batch["advantages"],
            cfg.clip_param,
        )

        head_losses = per_head_value_loss(
            evaluated["value"],
            batch["value"],
            batch["returns"],
            cfg.clip_param,
            cfg.use_clipped_value_loss,
        )

        value_loss = head_losses.mean()

        entropy = evaluated["entropy"].mean()

        actor_l2c2, critic_l2c2 = (
            compute_l2c2_loss(
                self.model,
                batch,
                generator=generator,
                enable_actor=(
                    cfg.lambda_l2c2_actor > 0
                ),
                enable_critic=(
                    cfg.lambda_l2c2_critic > 0
                ),
            )
        )

        total = (
            policy_loss
            + cfg.value_loss_coef * value_loss
            - cfg.entropy_coef * entropy
            + cfg.lambda_l2c2_actor * actor_l2c2
            + cfg.lambda_l2c2_critic * critic_l2c2
        )

        kl = gaussian_kl(
            batch["old_mean"],
            batch["old_std"],
            evaluated["mean"].detach(),
            evaluated["std"].detach(),
        )

        metrics = {
            "Loss/total": total.detach(),
            "Loss/policy": policy_loss.detach(),
            "Loss/value": value_loss.detach(),
            "Loss/entropy": entropy.detach(),
            "Loss/l2c2_actor": actor_l2c2.detach(),
            "Loss/l2c2_critic": critic_l2c2.detach(),
            "Policy/KL": kl,
            "Policy/NoiseStd": (
                self.model.log_std.exp()
                .mean().detach()
            ),
            "Policy/L2C2ValidFraction": (
                batch["non_terminal_mask"]
                .float().mean()
            ),
        }

        names = (
            REWARD_GROUPS
            if self.model.num_critics == 4
            else ("total",)
        )

        for i, name in enumerate(names):
            metrics[f"ValueLoss/{name}"] = (
                head_losses[i].detach()
            )

        return total, metrics

    def update(
        self,
        buffer,
        generator=None,
    ):
        """Optimize one rollout with frozen critic stats."""

        if buffer.critic_mode != self.model.critic_mode:
            raise ValueError("Critic mode mismatch")

        cfg = self.cfg

        buffer.finish(
            self.reward_weights,
            gamma=cfg.gamma,
            lam=cfg.lam,
        )

        totals = {}
        sample_count = 0
        updates = 0

        for batch in buffer.mini_batches(
            cfg.num_mini_batches,
            cfg.num_learning_epochs,
            generator=generator,
        ):
            self.optimizer.zero_grad(
                set_to_none=True
            )

            loss, metrics = self.compute_loss(
                batch,
                generator=generator,
            )

            if not torch.isfinite(loss):
                raise FloatingPointError(
                    "Nonfinite PPO loss"
                )

            self.adapt_learning_rate(
                metrics["Policy/KL"].item()
            )

            loss.backward()

            grad_norm = nn.utils.clip_grad_norm_(
                self.model.parameters(),
                cfg.max_grad_norm,
                error_if_nonfinite=True,
            )

            self.optimizer.step()

            metrics["Optimization/GradNorm"] = (
                grad_norm.detach()
            )

            n = batch["action"].shape[0]

            for key, value in metrics.items():
                totals[key] = (
                    totals.get(key, 0.0)
                    + float(value.item()) * n
                )

            sample_count += n
            updates += 1

        if sample_count == 0:
            raise RuntimeError("Empty PPO update")

        # Update critic statistics only after optimization.
        # The new statistics are used by the next rollout.
        self.model.critic_normalizer.update(
            buffer.data["critic_obs"]
        )

        result = {
            key: value / sample_count
            for key, value in totals.items()
        }

        result["Optimization/LearningRate"] = (
            self.learning_rate
        )

        result["Optimization/Updates"] = updates

        buffer.clear()

        return result

    def state_dict(self):
        return {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "learning_rate": self.learning_rate,
            "critic_mode": self.model.critic_mode,
            "reward_weights": self.reward_weights.clone(),
            "ppo_config": dict(vars(self.cfg)),
        }

    def load_state_dict(self, state):
        if state["critic_mode"] != self.model.critic_mode:
            raise ValueError(
                "Checkpoint critic mode mismatch"
            )

        if state["ppo_config"] != dict(vars(self.cfg)):
            raise ValueError(
                "Checkpoint PPO config mismatch"
            )

        weights = state["reward_weights"].to(
            self.reward_weights
        )

        if not torch.equal(
            weights, self.reward_weights
        ):
            raise ValueError(
                "Checkpoint reward weights mismatch"
            )

        self.model.load_state_dict(state["model"])

        self.optimizer.load_state_dict(
            state["optimizer"]
        )

        self.learning_rate = float(
            state["learning_rate"]
        )

        for group in self.optimizer.param_groups:
            group["lr"] = self.learning_rate
