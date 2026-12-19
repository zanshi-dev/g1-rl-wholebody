"""Validated, batched 50 Hz motion references."""

import logging
from pathlib import Path

import numpy as np
import torch


logger = logging.getLogger(__name__)


POLICY_JOINT_NAMES = (
    "left_hip_pitch_joint",
    "right_hip_pitch_joint",
    "waist_yaw_joint",
    "left_hip_roll_joint",
    "right_hip_roll_joint",
    "waist_roll_joint",
    "left_hip_yaw_joint",
    "right_hip_yaw_joint",
    "waist_pitch_joint",
    "left_knee_joint",
    "right_knee_joint",
    "left_shoulder_pitch_joint",
    "right_shoulder_pitch_joint",
    "left_ankle_pitch_joint",
    "right_ankle_pitch_joint",
    "left_shoulder_roll_joint",
    "right_shoulder_roll_joint",
    "left_ankle_roll_joint",
    "right_ankle_roll_joint",
    "left_shoulder_yaw_joint",
    "right_shoulder_yaw_joint",
    "left_elbow_joint",
    "right_elbow_joint",
    "left_wrist_roll_joint",
    "right_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "right_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_wrist_yaw_joint",
)


class ReferenceActionRangeError(ValueError):
    def __init__(self, message, max_required_action):
        super().__init__(message)
        self.max_required_action = max_required_action


class MotionReference:

    def __init__(self, path, device="cpu"):
        self.path = Path(path)
        self.device = torch.device(device)

        with np.load(self.path, allow_pickle=False) as data:
            required = (
                "joint_pos", "joint_vel",
                "body_pos_w", "body_quat_w",
                "body_lin_vel_w", "body_ang_vel_w",
                "joint_names", "body_names", "fps",
            )

            for key in required:
                if key not in data:
                    raise ValueError(f"Missing field: {key}")

            fps = np.asarray(data["fps"])

            if fps.size != 1 or float(fps.item()) != 50.0:
                raise ValueError("Reference must be 50 Hz")

            self.fps = 50
            self.dt = 1.0 / self.fps

            names = tuple(map(str, data["joint_names"]))

            if (
                len(names) != 29
                or len(set(names)) != 29
                or set(names) != set(POLICY_JOINT_NAMES)
            ):
                raise ValueError("Invalid G1 joint names")

            order = [
                names.index(name)
                for name in POLICY_JOINT_NAMES
            ]

            self.joint_names = POLICY_JOINT_NAMES
            self.body_names = tuple(
                map(str, data["body_names"])
            )

            if (
                len(self.body_names) != 30
                or len(set(self.body_names)) != 30
                or "pelvis" not in self.body_names
            ):
                raise ValueError("Invalid body names")

            self.anchor_id = self.body_names.index("pelvis")

            self.num_frames = len(data["joint_pos"])

            if self.num_frames < 2:
                raise ValueError("Reference too short")

            T = self.num_frames
            B = len(self.body_names)

            shapes = {
                "joint_pos": (T, 29),
                "joint_vel": (T, 29),
                "body_pos_w": (T, B, 3),
                "body_quat_w": (T, B, 4),
                "body_lin_vel_w": (T, B, 3),
                "body_ang_vel_w": (T, B, 3),
            }

            for key, shape in shapes.items():
                x = np.asarray(data[key], dtype=np.float32)

                if x.shape != shape:
                    raise ValueError(
                        f"{key}: expected {shape}, got {x.shape}"
                    )

                if not np.isfinite(x).all():
                    raise ValueError(f"Non-finite values: {key}")

                if key in ("joint_pos", "joint_vel"):
                    x = x[:, order]

                if key == "body_quat_w":
                    norms = np.linalg.norm(
                        x, axis=-1, keepdims=True
                    )

                    if np.max(np.abs(norms - 1.0)) > 1e-3:
                        raise ValueError(
                            "Invalid reference quaternion norms"
                        )

                    x = x / norms

                tensor = torch.as_tensor(
                    np.ascontiguousarray(x),
                    device=self.device,
                )

                setattr(self, key, tensor)

        self.duration_s = (self.num_frames - 1) * self.dt

        self.preview_offsets = torch.arange(
            3, dtype=torch.long, device=self.device
        )

    def validate_action_range(self, default_joint_pos, action_scale, action_clip):
        """Return the peak action magnitude across reference frames and defaults."""
        # The largest deviation per joint occurs at opposite extrema.
        ref_min, ref_max = torch.aminmax(self.joint_pos, dim=0)
        default_min, default_max = torch.aminmax(
            default_joint_pos.reshape(-1, len(POLICY_JOINT_NAMES)), dim=0
        )
        max_required_action = (
            torch.maximum(ref_max - default_min, default_max - ref_min).amax()
            / action_scale
        ).item()

        if max_required_action > action_clip:
            raise ReferenceActionRangeError(
                f"Reference {self.path} requires action magnitude "
                f"{max_required_action:.6g}, exceeding action_clip={action_clip:g}",
                max_required_action,
            )

        warning_threshold = 0.85 * action_clip
        if max_required_action > warning_threshold:
            logger.warning(
                "Reference %s requires action magnitude %.6g, above 85%% of "
                "action_clip=%g (threshold=%g)",
                self.path, max_required_action, action_clip, warning_threshold,
            )

        return max_required_action

    def clamp_frames(self, frame_ids):
        if frame_ids.dtype != torch.long:
            raise TypeError("frame_ids must be torch.long")

        if frame_ids.ndim != 1:
            raise ValueError("frame_ids must have shape [N]")

        return frame_ids.clamp(0, self.num_frames - 1)

    def sample_start_frames(self, num_envs, generator=None):
        # Exclude the final frame: no tracking interval remains.
        return torch.randint(
            0,
            self.num_frames - 1,
            (num_envs,),
            generator=generator,
            device=self.device,
        )

    def preview(self, frame_ids):
        frame_ids = self.clamp_frames(frame_ids)

        indices = (
            frame_ids[:, None] + self.preview_offsets
        ).clamp(max=self.num_frames - 1)

        return (
            self.joint_pos[indices],
            self.joint_vel[indices],
        )

    def anchor_quat(self, frame_ids):
        frame_ids = self.clamp_frames(frame_ids)

        return self.body_quat_w[
            frame_ids, self.anchor_id
        ]

    def frame(self, frame_ids):
        """Full reference state for reset, reward and Critic."""
        ids = self.clamp_frames(frame_ids)

        return {
            "joint_pos": self.joint_pos[ids],
            "joint_vel": self.joint_vel[ids],
            "body_pos_w": self.body_pos_w[ids],
            "body_quat_w": self.body_quat_w[ids],
            "body_lin_vel_w": self.body_lin_vel_w[ids],
            "body_ang_vel_w": self.body_ang_vel_w[ids],
        }
