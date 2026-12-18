import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from g1_wholebody.motion_reference import (
    MotionReference,
    POLICY_JOINT_NAMES,
)

from g1_wholebody.observations import (
    ACTOR_DIM,
    ACTOR_TERMS,
    anchor_orientation_6d,
    build_actor_terms,
    heading_alignment,
    pack_actor_terms,
    quat_mul,
    quat_to_6d,
    yaw_quat,
)


ROOT = Path(__file__).resolve().parents[2]
MOTION = ROOT / "motion/processed/squat_ik_v1.npz"

IDENTITY_6D = torch.tensor(
    [1., 0., 0., 0., 1., 0.]
)


class ReferenceTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.motion = MotionReference(MOTION)

    def test_load(self):
        ref = self.motion

        self.assertEqual(ref.num_frames, 251)
        self.assertEqual(ref.fps, 50)
        self.assertEqual(ref.duration_s, 5.0)
        self.assertEqual(ref.joint_pos.shape, (251, 29))
        self.assertEqual(ref.anchor_id, 0)

        self.assertEqual(
            ref.joint_names,
            POLICY_JOINT_NAMES,
        )

    def test_preview_and_clamp(self):
        ref = self.motion

        ids = torch.tensor([0, 249, 250])

        q, qdot = ref.preview(ids)

        self.assertEqual(q.shape, (3, 3, 29))
        self.assertEqual(qdot.shape, (3, 3, 29))

        torch.testing.assert_close(
            q[0], ref.joint_pos[:3]
        )

        torch.testing.assert_close(
            q[1, 1], q[1, 2]
        )

        torch.testing.assert_close(
            q[2],
            ref.joint_pos[-1].expand(3, 29),
        )

    def test_name_reordering(self):
        with np.load(MOTION, allow_pickle=False) as src:
            arrays = {key: src[key] for key in src.files}

        arrays["joint_names"] = arrays["joint_names"][::-1]

        for key in ("joint_pos", "joint_vel"):
            arrays[key] = arrays[key][:, ::-1]

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "reversed.npz"
            np.savez(p, **arrays)

            other = MotionReference(p)

            torch.testing.assert_close(
                other.joint_pos, self.motion.joint_pos
            )

            torch.testing.assert_close(
                other.joint_vel, self.motion.joint_vel
            )

    def test_uniform_rsi(self):
        ref = self.motion

        generator = torch.Generator()
        generator.manual_seed(42)

        ids = ref.sample_start_frames(
            4096, generator=generator
        )

        self.assertEqual(ids.shape, (4096,))
        self.assertGreaterEqual(int(ids.min()), 0)
        self.assertLess(int(ids.max()), 250)

        q, qdot = ref.preview(ids)

        self.assertEqual(q.shape, (4096, 3, 29))
        self.assertEqual(qdot.shape, (4096, 3, 29))

    def test_6d_rotation_convention(self):
        identity = yaw_quat(torch.tensor([0.0]))

        torch.testing.assert_close(
            quat_to_6d(identity)[0],
            IDENTITY_6D,
        )

        rot90 = yaw_quat(torch.tensor([torch.pi / 2]))

        expected = torch.tensor(
            [0., 1., 0., -1., 0., 0.]
        )

        torch.testing.assert_close(
            quat_to_6d(rot90)[0],
            expected,
            atol=1e-6,
            rtol=0,
        )

        torch.testing.assert_close(
            quat_to_6d(rot90),
            quat_to_6d(-rot90),
        )

    def test_heading_alignment(self):
        ref = self.motion

        ids = torch.tensor([0, 50, 125, 249])

        reference = ref.anchor_quat(ids)

        heading = yaw_quat(
            torch.tensor([0.3, -1.2, 2.8, -2.1])
        )

        robot = quat_mul(heading, reference)

        alignment = heading_alignment(
            robot, reference
        )

        actual = anchor_orientation_6d(
            robot, reference, alignment
        )

        torch.testing.assert_close(
            actual,
            IDENTITY_6D.expand(4, 6),
            atol=1e-6,
            rtol=0,
        )

    def test_actor_contract(self):
        ref = self.motion
        N = 16

        ids = torch.arange(N)
        q, qdot = ref.preview(ids)

        anchor = ref.anchor_quat(ids)

        terms = build_actor_terms(
            base_ang_vel=torch.zeros(N, 3),

            projected_gravity=torch.tensor(
                [0., 0., -1.]
            ).expand(N, 3),

            joint_pos=q[:, 0],
            joint_vel=qdot[:, 0],
            default_joint_pos=torch.zeros(29),
            last_action=torch.zeros(N, 29),

            q_ref_preview=q,
            qdot_ref_preview=qdot,

            pelvis_quat=anchor,
            reference_quat=anchor,
            alignment=yaw_quat(torch.zeros(N)),
        )

        obs = pack_actor_terms(terms)

        self.assertEqual(ACTOR_DIM, 273)
        self.assertEqual(obs.shape, (N, 273))
        self.assertTrue(torch.isfinite(obs).all())

        torch.testing.assert_close(
            obs[:, 93:180], q.reshape(N, 87)
        )

        torch.testing.assert_close(
            obs[:, 180:267], qdot.reshape(N, 87)
        )

        torch.testing.assert_close(
            obs[:, 267:273],
            IDENTITY_6D.expand(N, 6),
            atol=1e-6,
            rtol=0,
        )

        self.assertEqual(
            list(terms),
            [name for name, _ in ACTOR_TERMS],
        )

        # Reject accidental privileged fields.
        invalid = dict(terms)
        invalid["base_lin_vel"] = torch.zeros(N, 3)

        with self.assertRaises(ValueError):
            pack_actor_terms(invalid)


if __name__ == "__main__":
    unittest.main(verbosity=2)
