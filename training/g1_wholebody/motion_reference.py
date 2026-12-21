"""Validated, batched 50 Hz motion references."""

import hashlib
import json
import logging
from pathlib import Path

import numpy as np
import torch


logger = logging.getLogger(__name__)

FRAME_FIELDS = (
    "joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w",
)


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
    def __init__(self, message, max_required_action, clip_requirements=None):
        super().__init__(message)
        self.max_required_action = max_required_action
        self.clip_requirements = clip_requirements


def _max_required_action(joint_pos, default_min, default_max, action_scale):
    ref_min, ref_max = torch.aminmax(joint_pos, dim=0)
    return torch.maximum(ref_max - default_min, default_max - ref_min).amax() / action_scale


def _warn_action_range(name, required, clip):
    if required > 0.85 * clip:
        logger.warning(
            "Reference %s requires action magnitude %.6g, above 85%% of "
            "action_clip=%g (threshold=%g)", name, required, clip, 0.85 * clip,
        )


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
        default_min, default_max = torch.aminmax(
            default_joint_pos.reshape(-1, len(POLICY_JOINT_NAMES)), dim=0
        )
        max_required_action = _max_required_action(
            self.joint_pos, default_min, default_max, action_scale
        ).item()

        if max_required_action > action_clip:
            raise ReferenceActionRangeError(
                f"Reference {self.path} requires action magnitude "
                f"{max_required_action:.6g}, exceeding action_clip={action_clip:g}",
                max_required_action,
            )

        _warn_action_range(self.path, max_required_action, action_clip)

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

        return {key: getattr(self, key)[ids] for key in FRAME_FIELDS}


def load_motion_clips(path, device="cpu"):
    """Load named clips in manifest order and verify any frozen hashes/frame counts."""
    path = Path(path)
    if path.suffix.lower() == ".npz":
        return {path.stem: MotionReference(path, device)}
    if path.suffix.lower() != ".json":
        raise ValueError(f"Expected a motion NPZ or JSON manifest, got {path}")
    manifest = json.loads(path.read_text())
    if not isinstance(manifest, dict):
        raise ValueError("Manifest must be a JSON object")
    rows = manifest.get("clips")
    if not isinstance(rows, list) or not rows or manifest.get("fps", 50) != 50:
        raise ValueError("Manifest must list at least one 50 Hz clip")
    clips = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("file"), str) or not row["file"]:
            raise ValueError("Each manifest clip must specify a file")
        name = row.get("clip_id")
        if not isinstance(name, str) or not name or name in clips:
            raise ValueError(f"Invalid or duplicate clip_id {name!r}")
        source = path.parent / row["file"]
        if "sha256" in row and hashlib.sha256(source.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"{name}: manifest SHA-256 mismatch")
        clip = MotionReference(source, device)
        if row.get("frames", clip.num_frames) != clip.num_frames:
            raise ValueError(f"{name}: manifest frame count mismatch")
        clips[name] = clip
    return clips


class MultiMotionLibrary:
    """Concatenated 50 Hz clips with clip-local frame indices."""

    def __init__(self, path, device="cpu"):
        clips = load_motion_clips(path, device)
        self.clip_ids = tuple(clips)
        refs = tuple(clips.values())
        self.device = refs[0].device
        self.dt = refs[0].dt
        self.fps = refs[0].fps
        self.joint_names = POLICY_JOINT_NAMES
        self.body_names = refs[0].body_names
        self.anchor_id = refs[0].anchor_id
        self.preview_offsets = refs[0].preview_offsets
        self.clip_paths = tuple(ref.path for ref in refs)
        self.lengths = tuple(ref.num_frames for ref in refs)
        self.clip_lengths = torch.tensor(self.lengths, device=self.device, dtype=torch.long)
        self.clip_offsets = self.clip_lengths.cumsum(0) - self.clip_lengths
        self.clip_last_frame = self.clip_lengths - 1

        body_orders = []
        for ref in refs:
            if set(ref.body_names) != set(self.body_names):
                raise ValueError(f"{ref.path}: inconsistent body names within motion library")
            body_orders.append([ref.body_names.index(name) for name in self.body_names])
        for key in FRAME_FIELDS:
            values = [getattr(ref, key) for ref in refs]
            if key.startswith("body_"):
                values = [value[:, order] for value, order in zip(values, body_orders)]
            setattr(self, key, torch.cat(values, dim=0))

    def validate_action_range(self, default_joint_pos, action_scale, action_clip):
        default_min, default_max = torch.aminmax(default_joint_pos.reshape(-1, len(self.joint_names)), dim=0)
        peaks = torch.stack([
            _max_required_action(q, default_min, default_max, action_scale)
            for q in self.joint_pos.split(self.lengths)
        ]).tolist()
        requirements = dict(zip(self.clip_ids, peaks))
        violations = {name: peak for name, peak in requirements.items() if peak > action_clip}
        if violations:
            details = ", ".join(f"{name}={peak:.6g}" for name, peak in violations.items())
            raise ReferenceActionRangeError(
                f"Required action magnitude exceeding action_clip={action_clip:g}: {details}",
                max(peaks), requirements,
            )
        for name, peak in requirements.items():
            _warn_action_range(name, peak, action_clip)
        return requirements

    def _indices(self, motion_ids, frame_ids, preview=False):
        if motion_ids.dtype != torch.long or frame_ids.dtype != torch.long:
            raise TypeError("motion_ids and frame_ids must be torch.long")
        if motion_ids.ndim != 1 or motion_ids.shape != frame_ids.shape:
            raise ValueError("motion_ids and frame_ids must share shape [N]")
        last = self.clip_last_frame.index_select(0, motion_ids)
        base = self.clip_offsets.index_select(0, motion_ids)
        local = frame_ids.clamp_min(0).minimum(last)
        if preview:
            return base[:, None] + (local[:, None] + self.preview_offsets).minimum(last[:, None])
        return base + local

    def frame(self, motion_ids, frame_ids):
        ids = self._indices(motion_ids, frame_ids)
        return {key: getattr(self, key)[ids] for key in FRAME_FIELDS}

    def preview(self, motion_ids, frame_ids):
        ids = self._indices(motion_ids, frame_ids, preview=True)
        return self.joint_pos[ids], self.joint_vel[ids]

    def anchor_quat(self, motion_ids, frame_ids):
        return self.body_quat_w[self._indices(motion_ids, frame_ids), self.anchor_id]
