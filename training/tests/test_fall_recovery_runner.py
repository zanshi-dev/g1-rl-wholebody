"""CPU rollout integration tests without Isaac Lab."""

from dataclasses import replace

import pytest
import torch

from g1_wholebody.fall_recovery.multi_critic_ppo import (
    PPOConfig,
    MultiCriticActorCritic,
    MultiCriticPPO,
    RolloutBuffer,
)

from g1_wholebody.fall_recovery.runner import (
    collect_rollout,
    validate_observation,
)

from g1_wholebody.fall_recovery.rewards import (
    REWARD_GROUP_WEIGHTS,
)


class FakeAutoResetEnv:
    """One truncated, one terminated, one continuing env."""

    num_envs = 3

    def __init__(self):
        self.last_raw_action = None
        self.last_clipped_action = None

    def reset(self):
        return {
            "policy": torch.zeros(3, 466),
            "critic": torch.zeros(3, 481),
        }

    def step(self, action):

        self.last_raw_action = action.clone()

        self.last_clipped_action = action.clamp(
            -10.0, 10.0
        )

        successor_actor = torch.full(
            (3, 466), 0.25
        )

        successor_critic = torch.full(
            (3, 481), 0.50
        )

        returned_actor = successor_actor.clone()
        returned_critic = successor_critic.clone()

        # Automatic reset replaces the first two rows.
        returned_actor[:2] = 0.0
        returned_critic[:2] = 0.0

        observations = {
            "policy": returned_actor,
            "critic": returned_critic,
        }

        reward_groups = torch.full((3, 4), 0.02)

        terminated = torch.tensor([
            False, True, False
        ])

        truncated = torch.tensor([
            True, False, False
        ])

        extras = {
            "next_actor_obs": successor_actor,
            "next_critic_obs": successor_critic,
            "completed_posture_id": torch.tensor([0, 1]),
            "completed_stand_success": torch.tensor([
                True, False
            ]),
            "completed_stable_success": torch.tensor([
                True, False
            ]),
            "completed_assist_n": torch.tensor([
                0.0, 200.0
            ]),
            "log": {},
        }

        return (
            observations,
            reward_groups,
            terminated,
            truncated,
            extras,
        )


def make_components(mode="multi", steps=2):

    torch.manual_seed(42)

    model = MultiCriticActorCritic(
        critic_mode=mode,
        hidden_dims=(16, 8),
    )

    config = replace(
        PPOConfig(),
        num_steps_per_env=steps,
        num_learning_epochs=1,
        num_mini_batches=1,
        schedule="fixed",
    )

    optimizer = MultiCriticPPO(
        model,
        REWARD_GROUP_WEIGHTS,
        config,
    )

    buffer = RolloutBuffer(
        num_steps=steps,
        num_envs=3,
        critic_mode=mode,
        device="cpu",
    )

    return model, optimizer, buffer


@pytest.mark.parametrize("mode", ["single", "multi"])
def test_multiple_consecutive_rollouts(mode):

    env = FakeAutoResetEnv()

    model, optimizer, buffer = make_components(mode)

    obs = env.reset()

    for _ in range(3):

        obs, _ = collect_rollout(
            env, model, buffer, obs
        )

        metrics = optimizer.update(buffer)

        assert buffer.step == 0
        assert not buffer.ready

        assert "returns" not in buffer.data
        assert "advantages" not in buffer.data

        for value in metrics.values():
            assert torch.isfinite(
                torch.tensor(value)
            )


@pytest.mark.parametrize("mode", ["single", "multi"])
def test_successor_value_before_reset(mode):

    env = FakeAutoResetEnv()

    model, _, buffer = make_components(mode, steps=1)

    obs, _ = collect_rollout(
        env, model, buffer, env.reset()
    )

    actual = buffer.data["next_critic_obs"][0]

    torch.testing.assert_close(
        actual,
        torch.full((3, 481), 0.5),
    )

    # The automatically reset observations are different.
    assert torch.count_nonzero(obs["critic"][0]) == 0

    with torch.no_grad():
        expected = model.value(actual)

    # Timeout must preserve actual successor value.
    torch.testing.assert_close(
        buffer.data["next_value"][0, 0],
        expected[0],
    )

    # True termination must not bootstrap.
    assert torch.count_nonzero(
        buffer.data["next_value"][0, 1]
    ) == 0

    # Normal continuation uses the actual successor.
    torch.testing.assert_close(
        buffer.data["next_value"][0, 2],
        expected[2],
    )

    assert (
        buffer.data["non_terminal_mask"][0, :, 0].tolist()
        == [False, False, True]
    )


def test_store_raw_action_not_clipped_action():

    env = FakeAutoResetEnv()

    model, _, buffer = make_components(steps=1)

    with torch.no_grad():

        model.actor[-1].weight.zero_()
        model.actor[-1].bias.fill_(20.0)

    initial = env.reset()

    collect_rollout(
        env, model, buffer, initial
    )

    raw_action = buffer.data["action"][0]

    assert (raw_action > 10).all()

    torch.testing.assert_close(
        raw_action,
        env.last_raw_action,
    )

    assert env.last_clipped_action.abs().max() == 10

    with torch.no_grad():

        expected_log_prob = model.distribution(
            buffer.data["actor_obs"][0]
        ).log_prob(
            raw_action
        ).sum(dim=-1, keepdim=True)

    torch.testing.assert_close(
        buffer.data["old_log_prob"][0],
        expected_log_prob,
    )


def test_zero_assist_metrics_are_separate():

    env = FakeAutoResetEnv()

    model, _, buffer = make_components(steps=1)

    _, stats = collect_rollout(
        env, model, buffer, env.reset()
    )

    assert stats["Episode/count"] == 2
    assert stats["Episode/stand_rate"] == 0.5
    assert stats["Episode/stable_rate"] == 0.5

    assert stats["Episode/zero_assist_count"] == 1
    assert stats["Episode/zero_assist_stand_rate"] == 1.0
    assert stats["Episode/zero_assist_stable_rate"] == 1.0

    assert stats["Episode/supine/stand_rate"] == 1.0
    assert stats["Episode/prone/stand_rate"] == 0.0


def test_missing_successor_fails_closed():

    class BrokenEnv(FakeAutoResetEnv):

        def step(self, action):

            obs, reward, term, trunc, extras = (
                super().step(action)
            )

            del extras["next_critic_obs"]

            return obs, reward, term, trunc, extras

    env = BrokenEnv()

    model, _, buffer = make_components(steps=1)

    with pytest.raises(KeyError):

        collect_rollout(
            env, model, buffer, env.reset()
        )


def test_invalid_observation_dimension():

    with pytest.raises(ValueError):

        validate_observation(
            {
                "policy": torch.zeros(3, 465),
                "critic": torch.zeros(3, 481),
            },
            3,
        )


def test_nonfinite_observation_rejected():

    obs = FakeAutoResetEnv().reset()

    obs["critic"][0, 0] = float("nan")

    with pytest.raises(FloatingPointError):
        validate_observation(obs, 3)
