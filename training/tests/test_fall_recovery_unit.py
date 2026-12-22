"""CPU unit tests for Phase 2 fall recovery."""

import pytest
import torch

from g1_wholebody.fall_recovery.observations import (
    ACTION_DIM,
    ACTOR_OBS_DIM,
    FRAME_DIM,
    HISTORY_LENGTH,
    ActorHistory,
    action_to_joint_target,
    build_actor_frame,
    pack_actor_observation,
    reset_action_from_pose,
    sample_beta,
)


def test_recovery_dimensions():
    assert ACTION_DIM == 29
    assert FRAME_DIM == 93
    assert HISTORY_LENGTH == 5
    assert ACTOR_OBS_DIM == 466


def test_actor_frame_scaling():
    n = 3

    ang = torch.full((n, 3), 4.0)
    gravity = torch.tensor(
        [[0., 0., -1.]]
    ).repeat(n, 1)

    q = torch.full((n, 29), 0.5)
    q_default = torch.full((29,), 0.2)
    qdot = torch.full((n, 29), 20.)
    action = torch.full((n, 29), -0.4)

    frame = build_actor_frame(
        ang, gravity, q, qdot,
        action, q_default,
    )

    assert frame.shape == (n, 93)

    torch.testing.assert_close(
        frame[:, :3],
        torch.ones(n, 3),
    )

    torch.testing.assert_close(
        frame[:, 3:6], gravity
    )

    torch.testing.assert_close(
        frame[:, 6:35],
        torch.full((n, 29), 0.3),
    )

    torch.testing.assert_close(
        frame[:, 35:64],
        torch.ones(n, 29),
    )

    torch.testing.assert_close(
        frame[:, 64:93], action
    )


def test_term_major_layout():
    history = torch.arange(
        5 * 93, dtype=torch.float32
    ).reshape(1, 5, 93)

    beta = torch.tensor([[0.6]])

    obs = pack_actor_observation(
        history, beta
    )

    assert obs.shape == (1, 466)

    expected = torch.cat(
        [
            history[0, :, 0:3].flatten(),
            history[0, :, 3:6].flatten(),
            history[0, :, 6:35].flatten(),
            history[0, :, 35:64].flatten(),
            history[0, :, 64:93].flatten(),
            beta.flatten(),
        ]
    )

    torch.testing.assert_close(
        obs[0], expected
    )


def test_history_reset_fill():
    history = ActorHistory(3)

    frame = torch.arange(
        93, dtype=torch.float32
    ).unsqueeze(0)

    history.reset(
        torch.tensor([1]), frame
    )

    for i in range(5):
        torch.testing.assert_close(
            history.buffer[1, i], frame[0]
        )

    assert torch.count_nonzero(
        history.buffer[0]
    ) == 0

    assert torch.count_nonzero(
        history.buffer[2]
    ) == 0


def test_history_temporal_order():
    history = ActorHistory(2)

    for t in range(7):
        history.append(
            torch.full((2, 93), float(t))
        )

    expected = torch.tensor(
        [2., 3., 4., 5., 6.]
    )

    torch.testing.assert_close(
        history.buffer[0, :, 0],
        expected,
    )


def test_history_partial_reset_isolation():
    history = ActorHistory(3)

    history.append(torch.ones(3, 93))
    before = history.buffer.clone()

    history.reset(
        torch.tensor([1]),
        torch.full((1, 93), 9.0),
    )

    torch.testing.assert_close(
        history.buffer[0], before[0]
    )

    torch.testing.assert_close(
        history.buffer[2], before[2]
    )

    assert torch.all(
        history.buffer[1] == 9.
    )


def test_beta_sampling():
    generator = torch.Generator()
    generator.manual_seed(42)

    beta = sample_beta(
        4096, generator=generator
    )

    assert beta.shape == (4096, 1)
    assert torch.all(beta >= 0.4)
    assert torch.all(beta <= 0.8)
    assert abs(beta.mean().item() - 0.6) < 0.01


@pytest.mark.parametrize(
    "beta_value", [0.4, 0.6, 0.8]
)
def test_action_mapping(beta_value):
    beta = torch.full(
        (2, 1), beta_value
    )

    default = torch.zeros(29)

    action = torch.stack(
        [
            torch.full((29,), 12.),
            torch.full((29,), -12.),
        ]
    )

    target, clipped = action_to_joint_target(
        action, default, beta
    )

    assert torch.all(clipped[0] == 10.)
    assert torch.all(clipped[1] == -10.)

    torch.testing.assert_close(
        target,
        0.5 * beta * clipped,
    )


@pytest.mark.parametrize(
    "beta_value", [0.4, 0.6, 0.8]
)
def test_reset_action_roundtrip(beta_value):
    beta = torch.full(
        (2, 1), beta_value
    )

    default = torch.zeros(29)

    q = torch.linspace(
        -1., 1., 29
    ).repeat(2, 1)

    action, residual = reset_action_from_pose(
        q, default, beta
    )

    target, _ = action_to_joint_target(
        action, default, beta
    )

    torch.testing.assert_close(
        target, q, atol=1e-6, rtol=0.
    )

    assert residual.abs().max() < 1e-6


def test_reset_action_clipping_is_detectable():
    q = torch.full((1, 29), 3.)
    default = torch.zeros(29)
    beta = torch.tensor([[0.4]])

    action, residual = reset_action_from_pose(
        q, default, beta
    )

    assert torch.all(action == 10.)

    torch.testing.assert_close(
        residual,
        torch.full((1, 29), -1.),
    )


def test_invalid_history_shape():
    with pytest.raises(ValueError):
        pack_actor_observation(
            torch.zeros(2, 4, 93),
            torch.ones(2, 1),
        )


def test_invalid_beta_shape():
    with pytest.raises(ValueError):
        pack_actor_observation(
            torch.zeros(2, 5, 93),
            torch.ones(2, 2),
        )


from g1_wholebody.fall_recovery.multi_critic_ppo import (
    CRITIC_OBS_DIM,
    MultiCriticActorCritic,
    RunningNormalizer,
    RolloutBuffer,
    aggregate_rewards,
    compute_gae,
    normalize_advantages,
    combine_advantages,
)


@pytest.mark.parametrize(
    "mode,k", [("multi", 4), ("single", 1)]
)
def test_actor_critic_shapes(mode, k):
    model = MultiCriticActorCritic(
        critic_mode=mode,
        hidden_dims=(32, 16),
    )

    obs = torch.randn(8, 466)
    critic = torch.randn(8, CRITIC_OBS_DIM)

    out = model.act(obs, critic)

    assert model(obs).shape == (8, 29)
    assert out["action"].shape == (8, 29)
    assert out["value"].shape == (8, k)
    assert out["log_prob"].shape == (8, 1)

    evaluated = model.evaluate_actions(
        obs, critic, out["action"]
    )

    torch.testing.assert_close(
        evaluated["log_prob"],
        out["log_prob"],
    )


def test_critic_heads_are_independent():
    model = MultiCriticActorCritic(
        hidden_dims=(16,)
    )

    parameter_ids = [
        {id(p) for p in head.parameters()}
        for head in model.critics
    ]

    for i in range(4):
        for j in range(i + 1, 4):
            assert not (
                parameter_ids[i] & parameter_ids[j]
            )

    critic = torch.randn(5, CRITIC_OBS_DIM)

    before = model.value(critic).detach()

    with torch.no_grad():
        model.critics[0][-1].bias.add_(1.0)

    after = model.value(critic).detach()

    torch.testing.assert_close(
        after[:, 0],
        before[:, 0] + 1.0,
    )

    torch.testing.assert_close(
        after[:, 1:],
        before[:, 1:],
    )


def test_critic_head_gradient_isolation():
    model = MultiCriticActorCritic(
        hidden_dims=(16,)
    )

    critic = torch.randn(5, CRITIC_OBS_DIM)

    model.value(critic)[:, 2].sum().backward()

    for i, head in enumerate(model.critics):
        norm = sum(
            p.grad.abs().sum().item()
            for p in head.parameters()
            if p.grad is not None
        )

        if i == 2:
            assert norm > 0
        else:
            assert norm == 0


def test_running_normalizer_merge():
    generator = torch.Generator().manual_seed(42)

    x = torch.randn(
        100, 7, generator=generator
    ) * 3 + 4

    norm = RunningNormalizer(7)

    norm.update(x[:31])
    norm.update(x[31:])

    torch.testing.assert_close(
        norm.mean, x.mean(dim=0)
    )

    torch.testing.assert_close(
        norm.var,
        x.var(dim=0, unbiased=False),
    )

    assert norm.count.item() == 100

    y = norm(x)

    torch.testing.assert_close(
        y.mean(dim=0),
        torch.zeros(7),
        atol=1e-6,
        rtol=0,
    )


def test_actor_independent_of_critic_normalization():
    model = MultiCriticActorCritic(
        hidden_dims=(16,)
    )

    obs = torch.randn(5, 466)
    before = model(obs).detach().clone()

    model.critic_normalizer.update(
        torch.randn(20, CRITIC_OBS_DIM) + 10
    )

    torch.testing.assert_close(
        model(obs), before,
        atol=0, rtol=0,
    )


def test_critic_normalizer_forward_does_not_update():
    norm = RunningNormalizer(3)

    norm.update(torch.randn(20, 3))

    count = norm.count.clone()
    mean = norm.mean.clone()

    norm(torch.randn(10, 3) + 100)

    torch.testing.assert_close(
        norm.count, count
    )

    torch.testing.assert_close(
        norm.mean, mean
    )


def test_gae_manual_calculation():
    rewards = torch.tensor([
        [[1.0, 2.0, 3.0, 4.0]],
        [[2.0, 4.0, 6.0, 8.0]],
    ])

    values = torch.zeros_like(rewards)

    done = torch.zeros(
        2, 1, 1, dtype=torch.bool
    )

    adv, returns = compute_gae(
        rewards, values, values,
        done, done,
        gamma=0.9,
        lam=0.8,
    )

    expected = rewards.clone()

    expected[0] += 0.72 * rewards[1]

    torch.testing.assert_close(
        adv, expected
    )

    torch.testing.assert_close(
        returns, expected
    )


def test_gae_termination_no_bootstrap():
    rewards = torch.ones(2, 1, 4)
    values = torch.zeros_like(rewards)
    next_values = torch.full_like(
        rewards, 100.
    )

    terminated = torch.ones(
        2, 1, 1, dtype=torch.bool
    )

    truncated = torch.zeros_like(terminated)

    adv, _ = compute_gae(
        rewards, values, next_values,
        terminated, truncated,
    )

    torch.testing.assert_close(
        adv, rewards
    )


def test_gae_truncation_bootstrap_no_leak():
    rewards = torch.tensor([
        [[1.0]],
        [[100.0]],
    ])

    values = torch.zeros_like(rewards)

    next_values = torch.tensor([
        [[10.0]],
        [[0.0]],
    ])

    terminated = torch.zeros(
        2, 1, 1, dtype=torch.bool
    )

    truncated = torch.tensor([
        [[True]],
        [[False]],
    ])

    adv, _ = compute_gae(
        rewards, values, next_values,
        terminated, truncated,
        gamma=0.99,
        lam=0.95,
    )

    torch.testing.assert_close(
        adv[0],
        torch.tensor([[10.9]]),
    )

    torch.testing.assert_close(
        adv[1],
        torch.tensor([[100.0]]),
    )


def test_gae_terminal_nan_successor_is_masked():
    rewards = torch.ones(1, 1, 4)
    values = torch.zeros_like(rewards)

    next_values = torch.full_like(
        rewards, float("nan")
    )

    terminated = torch.ones(
        1, 1, 1, dtype=torch.bool
    )

    truncated = torch.zeros_like(terminated)

    adv, returns = compute_gae(
        rewards, values, next_values,
        terminated, truncated,
    )

    assert torch.isfinite(adv).all()
    assert torch.isfinite(returns).all()

    torch.testing.assert_close(
        adv, rewards
    )


def test_independent_advantage_normalization():
    base = torch.arange(
        24, dtype=torch.float32
    ).reshape(6, 4, 1)

    advantages = base * torch.tensor(
        [1., 10., 100., 1000.]
    ) + torch.tensor(
        [0., 50., -200., 5000.]
    )

    normalized = normalize_advantages(
        advantages
    )

    torch.testing.assert_close(
        normalized.mean(dim=(0, 1)),
        torch.zeros(4),
        atol=1e-6,
        rtol=0,
    )

    torch.testing.assert_close(
        normalized.std(
            dim=(0, 1), unbiased=False
        ),
        torch.ones(4),
        atol=1e-6,
        rtol=0,
    )


def test_constant_advantage_is_finite():
    x = torch.ones(3, 2, 4)

    y = normalize_advantages(x)

    assert torch.isfinite(y).all()
    assert torch.count_nonzero(y) == 0


def test_weighted_advantage_combination():
    base = torch.arange(6, dtype=torch.float32).reshape(3, 2, 1)

    advantages = torch.cat(
        (base, -base, base.square(), -base.square()),
        dim=-1,
    )

    weights = torch.tensor([1., 2., 3., 4.])
    rewards = torch.ones_like(advantages)

    combined, normalized = combine_advantages(
        advantages, weights, "multi", rewards=rewards
    )

    expected = (
        normalize_advantages(advantages) * weights
    ).sum(dim=-1, keepdim=True) / weights.sum()

    torch.testing.assert_close(combined, expected)
    torch.testing.assert_close(
        normalized, normalize_advantages(advantages)
    )


def test_multi_advantage_masks_zero_reward_group():
    base = torch.arange(6, dtype=torch.float32).reshape(3, 2, 1)

    advantages = torch.cat(
        (base, base * 0.01, -base, base * 0.02),
        dim=-1,
    )

    rewards = torch.ones_like(advantages)
    rewards[..., 1] = 0.0
    rewards[..., 3] = 0.0

    combined, normalized = combine_advantages(
        advantages, [1., 1., 2., 1.], "multi",
        rewards=rewards,
    )

    assert torch.count_nonzero(normalized[..., 1]) == 0
    assert torch.count_nonzero(normalized[..., 3]) == 0

    expected = (
        normalized[..., 0:1] + 2 * normalized[..., 2:3]
    ) / 3

    torch.testing.assert_close(combined, expected)


def test_multi_advantage_masks_low_variance_and_tiny_reward():
    base = torch.arange(6, dtype=torch.float32).reshape(3, 2, 1)

    advantages = torch.cat(
        (base, base * 1e-5, -base, base),
        dim=-1,
    )

    rewards = torch.ones_like(advantages)
    rewards[..., 2] = 1e-8

    combined, normalized = combine_advantages(
        advantages, [1., 1., 1., 0.], "multi",
        rewards=rewards,
    )

    assert torch.count_nonzero(normalized[..., 1:]) == 0

    torch.testing.assert_close(
        combined, normalize_advantages(base)
    )


def test_multi_advantage_all_inactive_is_finite_zero():
    advantages = torch.randn(4, 3, 4)
    rewards = torch.zeros_like(advantages)

    combined, normalized = combine_advantages(
        advantages, [1., 1., 1., 1.], "multi",
        rewards=rewards,
    )

    assert torch.isfinite(combined).all()
    assert torch.count_nonzero(combined) == 0
    assert torch.count_nonzero(normalized) == 0


def test_single_advantage_contract_unchanged():
    advantages = torch.arange(
        6, dtype=torch.float32
    ).reshape(3, 2, 1) * 1e-4

    combined, normalized = combine_advantages(
        advantages, [1., 1., 1., 1.], "single",
        rewards=torch.zeros_like(advantages),
    )

    expected = normalize_advantages(advantages)

    torch.testing.assert_close(normalized, expected)
    torch.testing.assert_close(combined, expected)



def test_single_critic_reward_weights():
    rewards = torch.tensor([
        [[1., 2., -3., 4.]]
    ])

    weights = torch.tensor([
        1., 0.5, 0.2, 0.8
    ])

    single = aggregate_rewards(
        rewards, weights, "single"
    )

    multi = aggregate_rewards(
        rewards, weights, "multi"
    )

    torch.testing.assert_close(
        single,
        (multi * weights).sum(
            dim=-1, keepdim=True
        ),
    )


def test_single_multi_gae_linearity():
    generator = torch.Generator().manual_seed(42)

    rewards = torch.randn(
        6, 3, 4, generator=generator
    )

    values = torch.randn(
        6, 3, 4, generator=generator
    )

    next_values = torch.randn(
        6, 3, 4, generator=generator
    )

    terminated = torch.zeros(
        6, 3, 1, dtype=torch.bool
    )

    truncated = torch.zeros_like(terminated)

    terminated[2, 0] = True
    truncated[3, 1] = True

    weights = torch.tensor([
        1., 0.5, 0.2, 0.8
    ])

    def weighted(x):
        return (
            x * weights
        ).sum(dim=-1, keepdim=True)

    multi_adv, _ = compute_gae(
        rewards, values, next_values,
        terminated, truncated,
    )

    single_adv, _ = compute_gae(
        weighted(rewards),
        weighted(values),
        weighted(next_values),
        terminated,
        truncated,
    )

    torch.testing.assert_close(
        single_adv,
        weighted(multi_adv),
        atol=2e-6,
        rtol=1e-5,
    )


@pytest.mark.parametrize(
    "mode,k", [("multi", 4), ("single", 1)]
)
def test_rollout_buffer_complete(mode, k):
    buffer = RolloutBuffer(
        num_steps=4,
        num_envs=3,
        actor_obs_dim=6,
        critic_obs_dim=8,
        action_dim=2,
        critic_mode=mode,
    )

    for t in range(4):
        terminated = torch.zeros(
            3, 1, dtype=torch.bool
        )

        truncated = torch.zeros_like(terminated)

        if t == 1:
            terminated[0] = True
            truncated[1] = True

        buffer.add(
            actor_obs=torch.full(
                (3, 6), float(t)
            ),
            next_actor_obs=torch.full(
                (3, 6), float(t + 1)
            ),
            critic_obs=torch.randn(3, 8),
            next_critic_obs=torch.randn(3, 8),
            action=torch.randn(3, 2),
            old_mean=torch.zeros(3, 2),
            old_std=torch.ones(3, 2),
            old_log_prob=torch.zeros(3, 1),
            value=torch.zeros(3, k),
            next_value=torch.ones(3, k),
            reward_groups=torch.randn(3, 4),
            terminated=terminated,
            truncated=truncated,
        )

    buffer.finish(
        reward_weights=[1., 1., 1., 1.]
    )

    assert buffer.data["returns"].shape == (
        4, 3, k
    )

    assert buffer.data["advantages"].shape == (
        4, 3, 1
    )

    assert not buffer.data[
        "non_terminal_mask"
    ][1, 0, 0]

    assert not buffer.data[
        "non_terminal_mask"
    ][1, 1, 0]

    assert buffer.data[
        "non_terminal_mask"
    ][1, 2, 0]

    batches = list(
        buffer.mini_batches(
            num_mini_batches=5,
            num_epochs=2,
        )
    )

    assert len(batches) == 10

    assert sum(
        b["action"].shape[0]
        for b in batches
    ) == 24

    for batch in batches:
        assert torch.isfinite(
            batch["advantages"]
        ).all()

        torch.testing.assert_close(
            batch["next_actor_obs"],
            batch["actor_obs"] + 1,
        )

    buffer.clear()

    assert buffer.step == 0
    assert not buffer.ready


import copy
import math
from dataclasses import replace

from g1_wholebody.fall_recovery.multi_critic_ppo import (
    PPOConfig,
    MultiCriticPPO,
    interpolate_observations,
    compute_l2c2_loss,
    clipped_policy_loss,
    per_head_value_loss,
    gaussian_kl,
)


def make_l2c2_batch(n=6):
    return {
        "actor_obs": torch.randn(n, 6),
        "next_actor_obs": torch.randn(n, 6),
        "critic_obs": torch.randn(n, 8),
        "next_critic_obs": torch.randn(n, 8),
        "non_terminal_mask": torch.ones(
            n, 1, dtype=torch.bool
        ),
    }


def make_small_model(mode="multi"):
    return MultiCriticActorCritic(
        actor_obs_dim=6,
        critic_obs_dim=8,
        action_dim=2,
        critic_mode=mode,
        hidden_dims=(16, 8),
    )


def test_l2c2_interpolation_exact():
    batch = make_l2c2_batch(3)

    batch["actor_obs"].zero_()
    batch["next_actor_obs"].fill_(4.0)

    batch["critic_obs"].fill_(2.0)
    batch["next_critic_obs"].fill_(6.0)

    u = torch.tensor([
        [0.0], [0.25], [1.0]
    ])

    a0, abar, c0, cbar = (
        interpolate_observations(
            **batch, u=u
        )
    )

    torch.testing.assert_close(
        abar,
        (4.0 * u).expand_as(abar),
    )

    torch.testing.assert_close(
        cbar,
        (2.0 + 4.0 * u).expand_as(cbar),
    )


def test_l2c2_masks_invalid_successors():
    batch = make_l2c2_batch(4)

    batch["non_terminal_mask"][1] = False
    batch["non_terminal_mask"][3] = False

    batch["next_actor_obs"][[1, 3]] = float("nan")
    batch["next_critic_obs"][[1, 3]] = float("nan")

    model = make_small_model()

    actor_loss, critic_loss = (
        compute_l2c2_loss(
            model,
            batch,
            u=torch.full((4, 1), 0.5),
        )
    )

    assert torch.isfinite(actor_loss)
    assert torch.isfinite(critic_loss)

    (actor_loss + critic_loss).backward()

    for p in model.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()


def test_l2c2_all_invalid_zero():
    batch = make_l2c2_batch()

    batch["non_terminal_mask"].zero_()

    batch["next_actor_obs"].fill_(float("nan"))
    batch["next_critic_obs"].fill_(float("nan"))

    actor_loss, critic_loss = compute_l2c2_loss(
        make_small_model(), batch
    )

    assert actor_loss.item() == 0
    assert critic_loss.item() == 0


def test_l2c2_identical_states_zero():
    batch = make_l2c2_batch()

    batch["next_actor_obs"] = (
        batch["actor_obs"].clone()
    )

    batch["next_critic_obs"] = (
        batch["critic_obs"].clone()
    )

    actor_loss, critic_loss = compute_l2c2_loss(
        make_small_model(), batch
    )

    assert actor_loss.item() == 0
    assert critic_loss.item() == 0


def test_l2c2_uses_interpolated_network_output():
    model = MultiCriticActorCritic(
        actor_obs_dim=1,
        critic_obs_dim=1,
        action_dim=1,
        hidden_dims=(),
    )

    with torch.no_grad():
        model.actor[0].weight.fill_(2.0)
        model.actor[0].bias.zero_()

        model.critic_normalizer.var.fill_(
            1.0 - model.critic_normalizer.eps
        )

        for i, head in enumerate(model.critics):
            head[0].weight.fill_(i + 1.0)
            head[0].bias.zero_()

    batch = {
        "actor_obs": torch.zeros(2, 1),
        "next_actor_obs": torch.ones(2, 1),
        "critic_obs": torch.zeros(2, 1),
        "next_critic_obs": torch.ones(2, 1),
        "non_terminal_mask": torch.ones(
            2, 1, dtype=torch.bool
        ),
    }

    actor_loss, critic_loss = compute_l2c2_loss(
        model,
        batch,
        u=torch.full((2, 1), 0.25),
    )

    torch.testing.assert_close(
        actor_loss,
        torch.tensor(0.25),
    )

    torch.testing.assert_close(
        critic_loss,
        torch.tensor(0.46875),
    )


def test_l2c2_all_critic_heads_receive_gradients():
    torch.manual_seed(42)

    model = make_small_model()
    batch = make_l2c2_batch()

    actor_loss, critic_loss = compute_l2c2_loss(
        model,
        batch,
        u=torch.full((6, 1), 0.5),
    )

    (actor_loss + critic_loss).backward()

    for network in [model.actor, *model.critics]:
        grads = [
            p.grad
            for p in network.parameters()
            if p.grad is not None
        ]

        assert grads

        assert all(
            torch.isfinite(g).all()
            for g in grads
        )

        assert sum(
            g.abs().sum().item()
            for g in grads
        ) > 0


def test_l2c2_can_be_disabled():
    batch = make_l2c2_batch()

    actor_loss, critic_loss = compute_l2c2_loss(
        make_small_model(),
        batch,
        enable_actor=False,
        enable_critic=False,
    )

    assert actor_loss.item() == 0
    assert critic_loss.item() == 0


def test_l2c2_independent_disable():
    model = make_small_model()
    batch = make_l2c2_batch()

    u = torch.full((6, 1), 0.5)

    a, c = compute_l2c2_loss(
        model, batch, u=u
    )

    a_disabled, c_enabled = compute_l2c2_loss(
        model,
        batch,
        u=u,
        enable_actor=False,
    )

    a_enabled, c_disabled = compute_l2c2_loss(
        model,
        batch,
        u=u,
        enable_critic=False,
    )

    assert a_disabled.item() == 0
    assert c_disabled.item() == 0

    torch.testing.assert_close(a_enabled, a)
    torch.testing.assert_close(c_enabled, c)


def test_ppo_clipped_policy_loss_manual():
    ratio = torch.tensor([
        [1.5], [0.5]
    ])

    advantages = torch.tensor([
        [1.0], [-1.0]
    ])

    loss = clipped_policy_loss(
        ratio.log(),
        torch.zeros_like(ratio),
        advantages,
        0.2,
    )

    torch.testing.assert_close(
        loss,
        torch.tensor(-0.2),
    )


def test_clipped_value_loss_per_head():
    values = torch.tensor([
        [1., 2., 3., 4.]
    ])

    old_values = torch.zeros_like(values)

    returns = values.clone()

    losses = per_head_value_loss(
        values,
        old_values,
        returns,
        0.2,
        use_clipped=True,
    )

    expected = (
        returns[0] - 0.2
    ).square()

    torch.testing.assert_close(
        losses, expected
    )


def test_unclipped_value_loss():
    values = torch.tensor([
        [1., 2., 3., 4.]
    ])

    losses = per_head_value_loss(
        values,
        torch.zeros_like(values),
        values,
        0.2,
        use_clipped=False,
    )

    assert torch.count_nonzero(losses) == 0


def test_gaussian_kl_manual():
    old_mean = torch.zeros(3, 2)
    old_std = torch.ones(3, 2)

    new_mean = torch.ones(3, 2)
    new_std = torch.ones(3, 2)

    kl = gaussian_kl(
        old_mean,
        old_std,
        new_mean,
        new_std,
    )

    torch.testing.assert_close(
        kl, torch.tensor(1.0)
    )


def test_adaptive_learning_rate():
    ppo = MultiCriticPPO(
        make_small_model(),
        [1., 1., 1., 1.],
    )

    initial = ppo.learning_rate

    ppo.adapt_learning_rate(0.03)

    assert math.isclose(
        ppo.learning_rate,
        initial / 1.5,
    )

    ppo.adapt_learning_rate(0.001)

    assert math.isclose(
        ppo.learning_rate,
        initial,
    )

    for group in ppo.optimizer.param_groups:
        assert group["lr"] == ppo.learning_rate


def test_fixed_learning_rate():
    cfg = replace(
        PPOConfig(),
        schedule="fixed",
    )

    ppo = MultiCriticPPO(
        make_small_model(),
        [1., 1., 1., 1.],
        cfg,
    )

    ppo.adapt_learning_rate(1.0)

    assert ppo.learning_rate == cfg.learning_rate


def make_ppo_rollout(model):
    buffer = RolloutBuffer(
        num_steps=4,
        num_envs=4,
        actor_obs_dim=6,
        critic_obs_dim=8,
        action_dim=2,
        critic_mode=model.critic_mode,
    )

    for t in range(4):
        actor_obs = torch.randn(4, 6)
        critic_obs = torch.randn(4, 8)

        next_actor_obs = (
            actor_obs + 0.1 * torch.randn(4, 6)
        )

        next_critic_obs = (
            critic_obs + 0.1 * torch.randn(4, 8)
        )

        terminated = torch.zeros(
            4, 1, dtype=torch.bool
        )

        truncated = torch.zeros_like(terminated)

        if t == 2:
            terminated[0] = True
            truncated[1] = True

        out = model.act(
            actor_obs, critic_obs
        )

        with torch.no_grad():
            next_value = model.value(
                next_critic_obs
            )

        buffer.add(
            actor_obs=actor_obs,
            next_actor_obs=next_actor_obs,
            critic_obs=critic_obs,
            next_critic_obs=next_critic_obs,
            action=out["action"],
            old_mean=out["mean"],
            old_std=out["std"],
            old_log_prob=out["log_prob"],
            value=out["value"],
            next_value=next_value,
            reward_groups=torch.randn(4, 4),
            terminated=terminated,
            truncated=truncated,
        )

    return buffer


@pytest.mark.parametrize(
    "mode", ["multi", "single"]
)
def test_complete_ppo_update(mode):
    torch.manual_seed(42)

    model = make_small_model(mode)

    cfg = replace(
        PPOConfig(),
        num_learning_epochs=2,
        num_mini_batches=2,
    )

    ppo = MultiCriticPPO(
        model,
        [1., 0.5, 0.2, 0.8],
        cfg,
    )

    before = {
        name: p.detach().clone()
        for name, p in model.named_parameters()
    }

    buffer = make_ppo_rollout(model)

    metrics = ppo.update(buffer)

    assert all(
        math.isfinite(float(v))
        for v in metrics.values()
    )

    assert metrics["Optimization/Updates"] == 4

    assert metrics["Loss/l2c2_actor"] > 0
    assert metrics["Loss/l2c2_critic"] > 0

    assert model.critic_normalizer.count.item() == 16

    assert buffer.step == 0
    assert not buffer.ready

    assert any(
        not torch.equal(p, before[name])
        for name, p in model.named_parameters()
        if name.startswith("actor.")
    )

    for i in range(model.num_critics):
        assert any(
            not torch.equal(p, before[name])
            for name, p in model.named_parameters()
            if name.startswith(f"critics.{i}.")
        )

    names = (
        ("task", "style", "regu", "post")
        if mode == "multi"
        else ("total",)
    )

    for name in names:
        assert f"ValueLoss/{name}" in metrics


def test_ppo_update_without_l2c2():
    model = make_small_model()

    cfg = replace(
        PPOConfig(),
        lambda_l2c2_actor=0.0,
        lambda_l2c2_critic=0.0,
        num_learning_epochs=1,
        num_mini_batches=2,
    )

    ppo = MultiCriticPPO(
        model,
        [1., 1., 1., 1.],
        cfg,
    )

    metrics = ppo.update(
        make_ppo_rollout(model)
    )

    assert metrics["Loss/l2c2_actor"] == 0
    assert metrics["Loss/l2c2_critic"] == 0


def test_ppo_checkpoint_roundtrip():
    cfg = replace(
        PPOConfig(),
        num_learning_epochs=1,
        num_mini_batches=2,
    )

    model = make_small_model()

    ppo = MultiCriticPPO(
        model,
        [1., 1., 1., 1.],
        cfg,
    )

    ppo.update(make_ppo_rollout(model))

    state = copy.deepcopy(
        ppo.state_dict()
    )

    restored_model = make_small_model()

    restored = MultiCriticPPO(
        restored_model,
        [1., 1., 1., 1.],
        cfg,
    )

    restored.load_state_dict(state)

    obs = torch.randn(8, 6)
    critic = torch.randn(8, 8)

    torch.testing.assert_close(
        model(obs),
        restored_model(obs),
        atol=0, rtol=0,
    )

    torch.testing.assert_close(
        model.value(critic),
        restored_model.value(critic),
        atol=0, rtol=0,
    )

    assert (
        restored.learning_rate
        == ppo.learning_rate
    )

    assert (
        len(restored.optimizer.state)
        == len(ppo.optimizer.state)
    )


def test_checkpoint_rejects_reward_weight_change():
    ppo = MultiCriticPPO(
        make_small_model(),
        [1., 1., 1., 1.],
    )

    other = MultiCriticPPO(
        make_small_model(),
        [1., 2., 1., 1.],
    )

    with pytest.raises(ValueError):
        other.load_state_dict(
            ppo.state_dict()
        )


from g1_wholebody.fall_recovery.rewards import (
    RewardConfig,
    RecoveryRewardState,
    REWARD_GROUP_WEIGHTS,
    compute_recovery_rewards,
    task_rewards,
    style_rewards,
    regularization_rewards,
    post_rewards,
)

from g1_wholebody.fall_recovery.curriculum import (
    PullForceConfig,
    PullForceCurriculum,
    vertical_pull_force,
    world_pull_force,
)


def make_reward_state(n=4, height=0.75):
    h = torch.full((n,), height)

    pelvis = torch.zeros(n, 3)
    pelvis[:, 2] = h

    head = pelvis.clone()
    head[:, 2] += 0.35

    feet = torch.zeros(n, 2, 3)
    feet[:, 0, 1] = 0.125
    feet[:, 1, 1] = -0.125

    gravity = torch.zeros(n, 3)
    gravity[:, 2] = -1.0

    z29 = torch.zeros(n, 29)
    z3 = torch.zeros(n, 3)

    return RecoveryRewardState(
        pelvis_height=h,
        pelvis_pos=pelvis,
        head_pos=head,
        feet_pos=feet,
        projected_gravity=gravity,
        base_lin_vel=z3.clone(),
        base_ang_vel=z3.clone(),
        joint_pos=z29.clone(),
        joint_vel=z29.clone(),
        default_joint_pos=z29.clone(),
        soft_joint_lower=torch.full_like(z29, -1.0),
        soft_joint_upper=torch.full_like(z29, 1.0),
        action=z29.clone(),
        previous_action=z29.clone(),
        torque=z29.clone(),
        previous_torque=z29.clone(),
        requested_torque=z29.clone(),
        torque_lower=torch.full_like(z29, -50.0),
        torque_upper=torch.full_like(z29, 50.0),
        foot_vertical_force=torch.full((n, 2), 170.0),
        peak_contact_force=torch.full((n,), 170.0),
        robot_mass=torch.full((n,), 35.112142),
    )


def test_recovery_reward_groups_and_dt():
    state = make_reward_state()

    step_rewards, rates, terms = (
        compute_recovery_rewards(state)
    )

    assert step_rewards.shape == (4, 4)
    assert rates.shape == (4, 4)
    assert len(terms) == 18

    assert torch.isfinite(step_rewards).all()

    torch.testing.assert_close(
        step_rewards, rates * 0.02
    )

    for i, group in enumerate(
        ("task", "style", "regu", "post")
    ):
        expected = sum(
            v for k, v in terms.items()
            if k.startswith(group + "/")
        )

        torch.testing.assert_close(
            rates[:, i], expected
        )


def test_reward_group_weights_shared():
    _, rates, _ = compute_recovery_rewards(
        make_reward_state()
    )

    multi = aggregate_rewards(
        rates, REWARD_GROUP_WEIGHTS, "multi"
    )

    single = aggregate_rewards(
        rates, REWARD_GROUP_WEIGHTS, "single"
    )

    torch.testing.assert_close(
        single,
        multi.sum(dim=-1, keepdim=True),
    )


def test_task_reward_height_progression():
    state = make_reward_state(n=5)

    state.pelvis_height = torch.tensor([
        0.10, 0.25, 0.40, 0.55, 0.75
    ])

    terms = task_rewards(
        state, RewardConfig()
    )

    assert terms["task/mid_height"][0] == 0
    assert terms["task/mid_height"][-1] == 2

    assert terms["task/stand_height"][2] == 0
    torch.testing.assert_close(
        terms["task/stand_height"][-1],
        torch.tensor(3.0),
        atol=1e-6,
        rtol=0,
    )

    assert terms["task/stand_upright"][0] == 0
    assert terms["task/stand_upright"][-1] == 2

    total = sum(terms.values())

    assert total[-1] > total[0]


def test_task_prefers_upright():
    state = make_reward_state(n=2, height=0.2)

    state.projected_gravity[1] = torch.tensor([
        1.0, 0.0, 0.0
    ])

    terms = task_rewards(
        state, RewardConfig()
    )

    assert (
        terms["task/upright"][0]
        > terms["task/upright"][1]
    )


def test_style_disabled_on_ground():
    state = make_reward_state(height=0.2)

    terms = style_rewards(
        state, RewardConfig()
    )

    for value in terms.values():
        assert torch.count_nonzero(value) == 0


def test_style_requires_both_feet():
    state = make_reward_state(n=2)

    state.foot_vertical_force[1, 0] = 0

    terms = style_rewards(
        state, RewardConfig()
    )

    assert terms["style/feet_contact"][0] > 0
    assert terms["style/feet_contact"][1] == 0

    assert terms["style/stance_width"][1] == 0
    assert terms["style/pelvis_support"][1] == 0


def test_style_pelvis_support_geometry():
    state = make_reward_state(n=2)

    state.pelvis_pos[1, 0] = 0.5

    terms = style_rewards(
        state, RewardConfig()
    )

    assert (
        terms["style/pelvis_support"][0]
        > terms["style/pelvis_support"][1]
    )


def test_style_rejects_inverted_head():
    state = make_reward_state(n=2)

    state.head_pos[1, 2] = (
        state.pelvis_pos[1, 2] - 0.2
    )

    terms = style_rewards(
        state, RewardConfig()
    )

    assert terms["style/head_alignment"][0] > 0
    assert terms["style/head_alignment"][1] == 0


def test_regu_zero_for_nominal_state():
    state = make_reward_state()

    terms = regularization_rewards(
        state, RewardConfig()
    )

    for value in terms.values():
        assert torch.count_nonzero(value) == 0


def test_regu_action_rate_sum():
    state = make_reward_state()

    state.action.fill_(1.0)

    terms = regularization_rewards(
        state, RewardConfig()
    )

    torch.testing.assert_close(
        terms["regu/action_rate"],
        torch.full((4,), -0.02 * 29),
    )


def test_regu_soft_joint_limits():
    state = make_reward_state(n=2)

    state.joint_pos[0, 0] = 1.5
    state.joint_pos[1, 0] = -1.5

    terms = regularization_rewards(
        state, RewardConfig()
    )

    torch.testing.assert_close(
        terms["regu/soft_limits"],
        torch.full((2,), -0.25),
    )


def test_regu_motoring_and_braking_power():
    state = make_reward_state(n=2)

    state.torque[:, 0] = 10.0
    state.joint_vel[0, 0] = 2.0
    state.joint_vel[1, 0] = -2.0

    terms = regularization_rewards(
        state, RewardConfig()
    )

    torch.testing.assert_close(
        terms["regu/power"],
        torch.full((2,), -0.004),
    )


def test_regu_torque_rate():
    state = make_reward_state()

    state.torque[:, 0] = 2.0

    terms = regularization_rewards(
        state, RewardConfig()
    )

    torch.testing.assert_close(
        terms["regu/torque_rate"],
        torch.full((4,), -0.0001),
    )


def test_regu_velocity_dependent_overload():
    state = make_reward_state(n=3)

    state.torque_upper[:, 0] = 10.0
    state.torque_lower[:, 0] = -50.0

    state.requested_torque[0, 0] = 10.0
    state.requested_torque[1, 0] = 20.0
    state.requested_torque[2, 0] = -60.0

    terms = regularization_rewards(
        state, RewardConfig()
    )

    overload = terms["regu/overload"]

    assert overload[0] == 0
    assert overload[1] < 0
    assert overload[2] < 0

    torch.testing.assert_close(
        overload[1], overload[2]
    )


def test_regu_contact_impact():
    state = make_reward_state(n=2)

    bw = state.robot_mass * 9.81

    state.peak_contact_force[0] = 2 * bw[0]
    state.peak_contact_force[1] = 5 * bw[1]

    terms = regularization_rewards(
        state, RewardConfig()
    )

    torch.testing.assert_close(
        terms["regu/impact"],
        torch.tensor([0.0, -0.4]),
    )


def test_post_height_and_tilt_gate():
    state = make_reward_state(n=4)

    state.pelvis_height = torch.tensor([
        0.679, 0.68, 0.75, 0.75
    ])

    tilt = torch.tensor([
        0.0, 0.0, 0.21, 0.23
    ])

    state.projected_gravity[:, 0] = tilt.sin()
    state.projected_gravity[:, 2] = -tilt.cos()

    terms = post_rewards(
        state, RewardConfig()
    )

    for value in terms.values():
        assert value[0] == 0
        assert value[1] > 0
        assert value[2] > 0
        assert value[3] == 0


def test_post_prefers_still_default_pose():
    state = make_reward_state(n=2)

    state.base_lin_vel[1, 0] = 1.0
    state.base_ang_vel[1, 0] = 1.0
    state.joint_pos[1].fill_(0.5)

    terms = post_rewards(
        state, RewardConfig()
    )

    for value in terms.values():
        assert value[0] > value[1]


def test_pull_force_height_fade():
    h = torch.tensor([
        0.0, 0.55, 0.625, 0.70, 0.90
    ])

    force = vertical_pull_force(h, 200.0)

    torch.testing.assert_close(
        force,
        torch.tensor([
            200., 200., 100., 0., 0.
        ]),
        atol=1e-4,
        rtol=0,
    )

    assert torch.count_nonzero(force[-2:]) == 0


@pytest.mark.parametrize(
    "force_n", [200., 100., 20., 0.]
)
def test_pull_force_exact_zero_above_cutoff(force_n):
    h = torch.linspace(0.70, 1.5, 1000)

    force = vertical_pull_force(h, force_n)

    assert torch.count_nonzero(force) == 0


def test_pull_force_world_z_only():
    force = world_pull_force(
        torch.tensor([0.2, 0.8]),
        200.0,
    )

    torch.testing.assert_close(
        force,
        torch.tensor([
            [0., 0., 200.],
            [0., 0., 0.],
        ]),
    )


def test_curriculum_requires_full_window():
    curriculum = PullForceCurriculum(
        PullForceConfig(window_size=10)
    )

    assert not curriculum.observe(
        torch.ones(9)
    )

    assert curriculum.force_n == 200

    assert curriculum.observe(
        torch.ones(1)
    )

    assert curriculum.force_n == 180


def test_curriculum_below_success_threshold():
    curriculum = PullForceCurriculum(
        PullForceConfig(window_size=10)
    )

    assert not curriculum.observe(
        [1] * 6 + [0] * 4
    )

    assert curriculum.force_n == 200


def test_curriculum_exact_success_threshold():
    curriculum = PullForceCurriculum(
        PullForceConfig(window_size=10)
    )

    assert curriculum.observe(
        [1] * 7 + [0] * 3
    )

    assert curriculum.force_n == 180


def test_curriculum_no_reuse_old_evidence():
    curriculum = PullForceCurriculum(
        PullForceConfig(window_size=10)
    )

    assert curriculum.observe(
        torch.ones(100)
    )

    assert curriculum.force_n == 180
    assert len(curriculum.history) == 0

    assert not curriculum.observe(
        torch.ones(9)
    )

    assert curriculum.force_n == 180


def test_curriculum_decrements_to_zero():
    curriculum = PullForceCurriculum(
        PullForceConfig(window_size=10)
    )

    for i in range(10):
        assert curriculum.observe(
            torch.ones(10)
        )

        assert curriculum.force_n == (
            200 - 20 * (i + 1)
        )

    assert curriculum.num_reductions == 10

    assert not curriculum.observe(
        torch.ones(10)
    )

    assert curriculum.force_n == 0

    assert torch.count_nonzero(
        curriculum.force(torch.zeros(8))
    ) == 0


def test_curriculum_checkpoint_roundtrip():
    cfg = PullForceConfig(window_size=10)

    curriculum = PullForceCurriculum(cfg)

    curriculum.observe(torch.ones(10))
    curriculum.observe([1, 0, 1])

    restored = PullForceCurriculum(cfg)

    restored.load_state_dict(
        curriculum.state_dict()
    )

    assert restored.state_dict() == (
        curriculum.state_dict()
    )


def test_curriculum_rejects_invalid_success():
    curriculum = PullForceCurriculum()

    with pytest.raises(ValueError):
        curriculum.observe([1, 0, 0.5])
