import unittest
from dataclasses import replace
from pathlib import Path

import torch

from g1_wholebody.motion_reference import MotionReference
from g1_wholebody.observations import yaw_quat

from g1_wholebody.rewards import (
    body_indices,
    select_body_state,
    align_reference,
    tracking_errors,
    tracking_reward,
    failure_mask,
    quat_rotate,
    quat_angle,
)

from g1_wholebody.critic_observations import (
    CRITIC_DIM,
    build_critic_obs,
)


ROOT = Path(__file__).resolve().parents[2]

MOTION = ROOT / "motion/processed/squat_ik_v1.npz"


class TrackingTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.ref = MotionReference(MOTION)
        cls.N = 4

        ids = torch.tensor([0, 62, 125, 249])

        cls.frame = cls.ref.frame(ids)

        indices = body_indices(cls.ref.body_names)

        cls.state = select_body_state(
            cls.frame, indices
        )

    def test_quat_rotate(self):
        q = yaw_quat(torch.tensor([torch.pi / 2]))

        v = torch.tensor([[1., 0., 0.]])

        torch.testing.assert_close(
            quat_rotate(q, v),
            torch.tensor([[0., 1., 0.]]),
            atol=1e-6,
            rtol=0,
        )

    def test_zero_error(self):
        errors = tracking_errors(
            self.state,
            self.state,
        )

        for name, value in errors.items():
            self.assertTrue(torch.isfinite(value).all(), name)

            torch.testing.assert_close(
                value,
                torch.zeros(self.N),
                atol=1e-10,
                rtol=0,
            )

    def test_quaternion_sign(self):
        angles = quat_angle(
            self.state.quat,
            -self.state.quat,
        )

        torch.testing.assert_close(
            angles,
            torch.zeros_like(angles),
            atol=1e-6,
            rtol=0,
        )

    def test_global_transform_invariance(self):
        alignment = yaw_quat(
            torch.tensor([0.1, 1.2, -2.4, 2.8])
        )

        translation = torch.tensor([
            [1., 2., 0.],
            [-2., 3., 0.],
            [5., -4., 0.],
            [2., 1., 0.],
        ])

        rotated = align_reference(
            self.state,
            alignment,
            translation,
        )

        errors = tracking_errors(rotated, rotated)

        for value in errors.values():
            torch.testing.assert_close(
                value,
                torch.zeros(self.N),
                atol=1e-9,
                rtol=0,
            )

    def test_body_velocity_targets_follow_actual_heading(self):
        target = replace(
            self.state,
            lin_vel=self.state.lin_vel + torch.tensor([1., -2., 0.3]),
            ang_vel=self.state.ang_vel + torch.tensor([-3., 1., 0.4]),
        )
        heading = yaw_quat(torch.tensor([0.4, -1.6, 2.7, -3.0]))
        actual = align_reference(target, heading, torch.zeros(self.N, 3))
        world_yaw = yaw_quat(torch.tensor([-2.8, 1.9, 0.5, -1.1]))
        translation = torch.zeros(self.N, 3)

        for measured, reference in (
            (actual, target),
            (
                align_reference(actual, world_yaw, translation),
                align_reference(target, world_yaw, translation),
            ),
        ):
            errors = tracking_errors(measured, reference)
            for name in ("body_linear_velocity", "body_angular_velocity"):
                torch.testing.assert_close(
                    errors[name].sqrt(), torch.zeros(self.N), atol=1e-5, rtol=0
                )

    def test_xy_drift_separation(self):
        shift = torch.tensor([0.2, -0.1, 0.])

        actual = replace(
            self.state,
            pos=self.state.pos + shift,
        )

        errors = tracking_errors(
            actual,
            self.state,
        )

        torch.testing.assert_close(
            errors["anchor_position"],
            torch.full((self.N,), 0.05),
        )

        torch.testing.assert_close(
            errors["body_position"],
            torch.zeros(self.N),
            atol=1e-10,
            rtol=0,
        )

    def test_height_is_not_cancelled(self):
        actual = replace(
            self.state,
            pos=self.state.pos
            + torch.tensor([0., 0., 0.2]),
        )

        errors = tracking_errors(
            actual, self.state
        )

        for name in ("anchor_position", "body_position"):
            torch.testing.assert_close(
                errors[name],
                torch.full((self.N,), 0.04),
            )

    def test_reward_and_penalties(self):
        joint_pos = torch.zeros(self.N, 29)

        limits = torch.tensor(
            [-1., 1.]
        ).expand(self.N, 29, 2)

        action = torch.zeros(self.N, 29)

        perfect, terms = tracking_reward(
            self.state,
            self.state,
            joint_pos,
            limits,
            action,
            action,
        )

        torch.testing.assert_close(
            perfect,
            torch.full((self.N,), 5.5),
        )

        bad_joint_pos = joint_pos.clone()
        bad_joint_pos[:, 0] = 1.1

        bad, terms = tracking_reward(
            self.state,
            self.state,
            bad_joint_pos,
            limits,
            torch.ones_like(action),
            action,
        )

        torch.testing.assert_close(
            terms["joint_limit"],
            torch.full((self.N,), -1.0),
        )

        torch.testing.assert_close(
            terms["action_rate"],
            torch.full((self.N,), -0.03 * 29),
        )

        torch.testing.assert_close(
            bad,
            torch.full((self.N,), 3.63),
        )

    def test_failure_detection(self):
        ok = failure_mask(self.state, self.state)

        self.assertFalse(ok.any())

        pos = self.state.pos.clone()

        pos[0, :, 2] -= 0.3
        pos[1, :, 0] += 1.0
        pos[2, 0, 0] = float("nan")

        invalid = replace(self.state, pos=pos)

        failed = failure_mask(invalid, self.state)

        self.assertEqual(
            failed.tolist(),
            [True, True, True, False],
        )

    def test_critic_contract(self):
        actor = torch.zeros(self.N, 273)

        critic = build_critic_obs(
            actor,
            self.state,
            self.state,
        )

        self.assertEqual(CRITIC_DIM, 478)

        self.assertEqual(
            critic.shape,
            (self.N, 478),
        )

        self.assertTrue(
            torch.isfinite(critic).all()
        )

        torch.testing.assert_close(
            critic[:, :273],
            actor,
        )

        modified = replace(
            self.state,
            lin_vel=self.state.lin_vel + 0.5,
        )

        critic_modified = build_critic_obs(
            actor, modified, self.state
        )

        self.assertFalse(
            torch.equal(critic, critic_modified)
        )

        torch.testing.assert_close(
            critic_modified[:, :273],
            actor,
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
