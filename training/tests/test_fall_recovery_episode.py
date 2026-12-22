"""CPU tests of recovery episode semantics."""

import torch

from g1_wholebody.fall_recovery.curriculum import (
    PullForceConfig,
    PullForceCurriculum,
)
from g1_wholebody.fall_recovery.episode import (
    LockedAssistance,
    episode_done_masks,
    locked_vertical_force,
    successor_snapshot,
)


def test_exact_400_step_timeout():

    terminated, truncated = episode_done_masks(
        torch.tensor([True, True, True]),
        torch.tensor([398, 399, 400]),
    )

    assert terminated.tolist() == [False, False, False]
    assert truncated.tolist() == [False, False, True]


def test_nonfinite_termination_takes_priority():

    terminated, truncated = episode_done_masks(
        torch.tensor([False, False, True]),
        torch.tensor([100, 400, 400]),
    )

    assert terminated.tolist() == [True, True, False]
    assert truncated.tolist() == [False, False, True]


def test_vectorized_locked_force():

    height = torch.tensor([
        0.2, 0.625, 0.625, 0.70, 0.9
    ])

    assistance = torch.tensor([
        200., 200., 180., 180., 200.
    ])

    actual = locked_vertical_force(
        height, assistance
    )

    torch.testing.assert_close(
        actual,
        torch.tensor([200., 100., 90., 0., 0.]),
        atol=1e-4,
        rtol=0,
    )


def test_invalid_height_disables_assistance():

    height = torch.tensor([
        float("nan"), float("inf"), -float("inf")
    ])

    force = locked_vertical_force(
        height,
        torch.full((3,), 200.0),
    )

    assert torch.count_nonzero(force) == 0


def test_episode_force_is_locked():

    curriculum = PullForceCurriculum(
        PullForceConfig(window_size=2)
    )

    locked = LockedAssistance(
        4, curriculum, "cpu"
    )

    locked.reset(torch.arange(4))

    assert locked.observe_completed(
        torch.tensor([0, 1]),
        torch.tensor([True, True]),
    )

    assert curriculum.force_n == 180

    # All episodes retain their original force.
    assert locked.force_n.tolist() == [200.] * 4

    locked.reset(torch.tensor([0, 1]))

    assert locked.force_n.tolist() == [
        180., 180., 200., 200.
    ]

    assert locked.stage.tolist() == [1, 1, 0, 0]


def test_old_curriculum_results_are_discarded():

    curriculum = PullForceCurriculum(
        PullForceConfig(window_size=2)
    )

    locked = LockedAssistance(
        4, curriculum, "cpu"
    )

    locked.reset(torch.arange(4))

    locked.observe_completed(
        torch.tensor([0, 1]),
        torch.tensor([True, True]),
    )

    locked.reset(torch.tensor([0, 1]))

    assert not locked.observe_completed(
        torch.tensor([2, 3]),
        torch.tensor([True, True]),
    )

    assert len(curriculum.history) == 0

    assert curriculum.force_n == 180.0

    # Only current-stage results count.
    locked.observe_completed(
        torch.tensor([0, 1]),
        torch.tensor([True, True]),
    )

    assert curriculum.force_n == 160.0


def test_mixed_curriculum_batch():

    curriculum = PullForceCurriculum(
        PullForceConfig(window_size=2)
    )

    locked = LockedAssistance(
        4, curriculum, "cpu"
    )

    locked.reset(torch.arange(4))

    locked.observe_completed(
        torch.tensor([0, 1]),
        torch.tensor([True, True]),
    )

    locked.reset(torch.tensor([0]))

    assert not locked.observe_completed(
        torch.tensor([0, 1, 2, 3]),
        torch.tensor([False, True, True, True]),
    )

    assert list(curriculum.history) == [False]
    assert curriculum.force_n == 180.0


def test_successor_snapshot_survives_reset():

    policy = torch.randn(4, 466)
    critic = torch.randn(4, 481)

    expected_policy = policy.clone()
    expected_critic = critic.clone()

    snapshot = successor_snapshot(policy, critic)

    # Simulate automatic reset overwriting two rows.
    policy[0:2] = 0
    critic[0:2] = 0

    torch.testing.assert_close(
        snapshot["next_actor_obs"],
        expected_policy,
    )

    torch.testing.assert_close(
        snapshot["next_critic_obs"],
        expected_critic,
    )


def test_successor_snapshot_is_detached():

    policy = torch.randn(
        2, 466, requires_grad=True
    )

    critic = torch.randn(
        2, 481, requires_grad=True
    )

    snapshot = successor_snapshot(policy, critic)

    assert not snapshot["next_actor_obs"].requires_grad
    assert not snapshot["next_critic_obs"].requires_grad
