"""Shared deterministic rollout and reporting for the two evaluation backends."""

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import yaml

from g1_locomotion.contracts import SDK_JOINT_NAMES

from .motion_reference import POLICY_JOINT_NAMES
from .observations import (
    ACTION_DIM,
    ACTOR_DIM,
    ACTOR_TERMS,
    build_actor_terms,
    heading_alignment,
    pack_actor_terms,
    quat_conjugate,
    quat_mul,
    yaw_quat,
)
from .rewards import (
    BodyState,
    TRACK_BODY_NAMES,
    align_reference,
    body_indices,
    failure_mask,
    quat_angle,
    quat_rotate,
    reanchor_body_poses,
    select_body_state,
    squared_norm,
    tracking_reward,
)


CONTROL_DT = 0.02
SEED = 42
TRAINING_OBS_SCALES = {"base_ang_vel": 0.2, "joint_vel_rel": 0.05, "qdot_ref_preview": 0.05}


def evaluation_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--policy", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--motion", type=Path)
    source.add_argument("--manifest", type=Path)
    parser.add_argument("--config", type=Path, required=True,
                        help="motion_track deploy.yaml or the V2 motor deploy.yaml")
    parser.add_argument("--num-trials", type=int, default=1)
    parser.add_argument("--init-pos-noise", type=float, default=0.0,
                        help="uniform perturbation half-width per pelvis XYZ axis, in meters")
    parser.add_argument("--init-yaw-noise", type=float, default=0.0,
                        help="uniform pelvis yaw perturbation half-width, in radians")
    parser.add_argument("--json-out", type=Path, help="JSON output path; defaults to stdout")
    return parser


def parse_evaluation_args(parser, argv=None):
    args = parser.parse_args(argv)
    if args.motion is not None and args.motion.suffix.lower() != ".npz":
        parser.error("--motion requires a .npz file")
    if args.manifest is not None and args.manifest.suffix.lower() != ".json":
        parser.error("--manifest requires a .json file")
    noise = (args.init_pos_noise, args.init_yaw_noise)
    if args.num_trials < 1:
        parser.error("--num-trials must be positive")
    if not all(np.isfinite(value) and value >= 0 for value in noise):
        parser.error("initial noise bounds must be finite and nonnegative")
    if args.num_trials > 1 and not any(noise):
        parser.error("--num-trials > 1 requires nonzero initial position or yaw noise")
    return args


def _vector(value, size, name, *, allow_scalar=False):
    vector = np.asarray(value, dtype=np.float64)
    if allow_scalar and vector.ndim == 0:
        vector = np.full(size, vector)
    if vector.shape != (size,) or not np.isfinite(vector).all():
        raise ValueError(f"{name} must contain {size} finite values")
    return vector


def _bounds(value, size, name):
    if value is None:
        return np.tile((-np.inf, np.inf), (size, 1))
    bounds = np.asarray(value, dtype=np.float64)
    if bounds.shape == (2,):
        bounds = np.tile(bounds, (size, 1))
    if (bounds.shape != (size, 2) or not np.isfinite(bounds).all()
            or (bounds[:, 0] > bounds[:, 1]).any()):
        raise ValueError(f"{name} must be null, [low, high], or {size} ordered pairs")
    return bounds


def _action_bounds(value):
    if not isinstance(value, dict):
        return _bounds(value, ACTION_DIM, "action target clip")

    bounds = _bounds(None, ACTION_DIM, "action target clip")
    matched = set()
    for pattern, limits in value.items():
        joints = {i for i, name in enumerate(POLICY_JOINT_NAMES) if re.fullmatch(pattern, name)}
        if not joints or joints & matched:
            raise ValueError(f"action target clip pattern {pattern!r} has no match or overlaps")
        bounds[sorted(joints)] = _bounds(limits, 1, "action target clip")[0]
        matched.update(joints)
    return bounds


@dataclass(frozen=True)
class DeploymentConfig:
    default_joint_pos: torch.Tensor
    action_scale: torch.Tensor
    action_offset: torch.Tensor
    action_clip: float
    target_bounds: torch.Tensor
    obs_scales: dict
    obs_bounds: dict
    stiffness: np.ndarray
    damping: np.ndarray
    velocity_limit: np.ndarray
    saturation_effort: np.ndarray

    @classmethod
    def load(cls, path):
        cfg = yaml.safe_load(Path(path).read_text())
        policy_type = cfg.get("policy_type", "locomotion")
        motion_schema = policy_type == "motion_track" and cfg.get("obs_schema") == "motion_track_term_major_v1"
        motor_template = (policy_type == "locomotion"
                          and cfg.get("obs_schema", "loco_v2_term_major_v1") == "loco_v2_term_major_v1")
        if not (motion_schema or motor_template):
            raise ValueError("deploy.yaml must use the motion tracking schema or the V2 motor template")
        if not np.isclose(cfg["step_dt"], CONTROL_DT, atol=1e-9, rtol=0):
            raise ValueError("motion tracking requires step_dt=0.02")

        sdk_names = cfg["joint_names"]
        ids = cfg["joint_ids_map"]
        if (len(ids) != ACTION_DIM or any(type(i) is not int for i in ids)
                or set(ids) != set(range(ACTION_DIM))
                or len(sdk_names) != ACTION_DIM or set(sdk_names) != set(SDK_JOINT_NAMES)):
            raise ValueError("deploy.yaml has invalid SDK joint names or joint_ids_map")
        action = cfg["actions"]["JointPositionAction"]
        if (tuple(sdk_names[i] for i in ids) != POLICY_JOINT_NAMES
                or tuple(action["joint_names"]) != POLICY_JOINT_NAMES):
            raise ValueError("deploy.yaml must map actions to the motion tracking policy joint order")

        # The repository V2 YAML supplies the same actuator layout. Its walking
        # observations have a different schema, so use the tracking actor's scales.
        terms = cfg["observations"] if motion_schema else {
            name: {"scale": TRAINING_OBS_SCALES.get(name, 1.0), "history_length": 1}
            for name, _ in ACTOR_TERMS
        }
        if tuple(terms) != tuple(name for name, _ in ACTOR_TERMS):
            raise ValueError("deploy.yaml has incorrect motion tracking observation term order")
        scales, bounds = {}, {}
        for name, dim in ACTOR_TERMS:
            term = terms[name]
            if term["history_length"] != 1:
                raise ValueError(f"{name} requires history_length=1")
            scales[name] = torch.tensor(
                _vector(term["scale"], dim, name, allow_scalar=True), dtype=torch.float32
            )
            bounds[name] = torch.tensor(_bounds(term.get("clip"), dim, name), dtype=torch.float32)

        action_clip = float(cfg.get("action_clip", 10.0))
        action_scale = _vector(action["scale"], ACTION_DIM, "action scale", allow_scalar=True)
        if not np.isfinite(action_clip) or action_clip <= 0 or (action_scale <= 0).any():
            raise ValueError("action clip and scale must be positive and finite")

        motors = {
            name: _vector(cfg[name], ACTION_DIM, name)[ids]
            for name in ("stiffness", "damping", "velocity_limit", "saturation_effort")
        }
        if (motors["stiffness"] < 0).any() or (motors["damping"] < 0).any():
            raise ValueError("motor stiffness and damping must be nonnegative")
        if (motors["velocity_limit"] <= 0).any() or (motors["saturation_effort"] <= 0).any():
            raise ValueError("motor velocity and saturation effort limits must be positive")

        return cls(
            default_joint_pos=torch.tensor(
                _vector(cfg["default_joint_pos"], ACTION_DIM, "default joint position"), dtype=torch.float32
            ),
            action_scale=torch.tensor(action_scale, dtype=torch.float32),
            action_offset=torch.tensor(
                _vector(action["offset"], ACTION_DIM, "action offset", allow_scalar=True), dtype=torch.float32
            ),
            action_clip=action_clip,
            target_bounds=torch.tensor(_action_bounds(action.get("clip")), dtype=torch.float32),
            obs_scales=scales,
            obs_bounds=bounds,
            **motors,
        )

    def position_target(self, action):
        target = self.action_offset + action * self.action_scale
        lower, upper = self.target_bounds.unbind(dim=-1)
        return target.clamp(min=lower, max=upper)


class OnnxActor:
    def __init__(self, path):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
        inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
        for nodes, dim in ((inputs, ACTOR_DIM), (outputs, ACTION_DIM)):
            if (len(nodes) != 1 or nodes[0].type != "tensor(float)"
                    or len(nodes[0].shape) != 2 or nodes[0].shape[1] != dim
                    or (isinstance(nodes[0].shape[0], int) and nodes[0].shape[0] != 1)):
                raise ValueError("ONNX must accept float32 [1, 273] and return float32 [1, 29]")
        self.input_name = inputs[0].name

    def __call__(self, observation):
        (action,) = self.session.run(None, {self.input_name: observation.numpy()})
        if action.shape != (1, ACTION_DIM):
            raise ValueError(f"unexpected ONNX action shape {action.shape}")
        return torch.from_numpy(action)


def build_observation(actual, q, qdot, last_action, motion, frame_id, alignment, config):
    """Build the policy input from the IMU, joint state and reference preview."""
    pelvis_quat = actual.quat[:, 0]
    pelvis_inv = quat_conjugate(pelvis_quat)
    gravity_world = pelvis_quat.new_tensor([[0.0, 0.0, -1.0]])
    q_ref, qdot_ref = motion.preview(frame_id)
    terms = build_actor_terms(
        base_ang_vel=quat_rotate(pelvis_inv, actual.ang_vel[:, 0]),
        projected_gravity=quat_rotate(pelvis_inv, gravity_world),
        joint_pos=q,
        joint_vel=qdot,
        default_joint_pos=config.default_joint_pos,
        last_action=last_action,
        q_ref_preview=q_ref,
        qdot_ref_preview=qdot_ref,
        pelvis_quat=pelvis_quat,
        reference_quat=motion.anchor_quat(frame_id),
        alignment=alignment,
    )
    for name, bounds in config.obs_bounds.items():
        lower, upper = bounds.unbind(dim=-1)
        terms[name] = terms[name].clamp(min=lower, max=upper)
    return pack_actor_terms(terms, scales=config.obs_scales)


def failure_reason(actual, target, q, qdot):
    state = (actual.pos, actual.quat, actual.lin_vel, actual.ang_vel, q, qdot)
    if not all(value.isfinite().all() for value in state):
        return "nonfinite_state"
    if failure_mask(actual, target).item():
        return "tracking_failure"
    return None


def body_errors(actual, target):
    """Frame-wise anchor errors and per-body errors in training reward frames."""
    pos, quat = reanchor_body_poses(actual, target)
    yaw = heading_alignment(actual.quat[:, 0], target.quat[:, 0])[:, None, :]
    return {
        "anchor_pos": (actual.pos[:, 0] - target.pos[:, 0]).norm(dim=-1) * 1000,
        "anchor_ori": torch.rad2deg(quat_angle(actual.quat[:, 0], target.quat[:, 0])),
        "world_body_pos": (actual.pos[:, 1:] - target.pos[:, 1:]).norm(dim=-1) * 1000,
        "body_pos": (actual.pos[:, 1:] - pos).norm(dim=-1) * 1000,
        "body_ori": torch.rad2deg(quat_angle(actual.quat[:, 1:], quat)),
        "body_lin_vel_sq": squared_norm(actual.lin_vel[:, 1:] - quat_rotate(yaw, target.lin_vel[:, 1:])),
        "body_ang_vel_sq": squared_norm(actual.ang_vel[:, 1:] - quat_rotate(yaw, target.ang_vel[:, 1:])),
    }


class TrackingMetrics:
    """Pool frames and control transitions across trials, keeping their units separate."""

    def __init__(self):
        self.frames = []
        self.rewards = []
        self.action_deltas = []
        self.max_soft_excess = 0.0

    def sample(self, actual, target, q, limits):
        self.frames.append(body_errors(actual, target))
        lo, hi = limits.unbind(dim=-1)
        excess = torch.maximum(lo - q, q - hi).clamp_min(0).amax()
        self.max_soft_excess = max(self.max_soft_excess, excess.item())

    def summarize(self):
        if self.frames:
            errors = {key: torch.cat([frame[key] for frame in self.frames]) for key in self.frames[0]}
        else:
            errors = {
                name: torch.zeros(1, len(TRACK_BODY_NAMES) - 1)
                for name in ("world_body_pos", "body_pos", "body_ori", "body_lin_vel_sq", "body_ang_vel_sq")
            }
            errors.update(anchor_pos=torch.zeros(1), anchor_ori=torch.zeros(1))

        mpkpe = errors["body_pos"].mean(dim=1)
        return {
            "anchor_pos_mean_mm": errors["anchor_pos"].mean().item(),
            "anchor_pos_max_mm": errors["anchor_pos"].max().item(),
            "anchor_ori_mean_deg": errors["anchor_ori"].mean().item(),
            "mpkpe_mean_mm": mpkpe.mean().item(),
            "mpkpe_max_mm": mpkpe.max().item(),
            "world_mpkpe_mean_mm": errors["world_body_pos"].mean().item(),
            "body_ori_mean_deg": errors["body_ori"].mean().item(),
            "body_lin_vel_rmse_mps": errors["body_lin_vel_sq"].mean().sqrt().item(),
            "body_ang_vel_rmse_rads": errors["body_ang_vel_sq"].mean().sqrt().item(),
            "per_body_metrics": {
                name: {
                    "pos_mean_mm": errors["body_pos"][:, i].mean().item(),
                    "pos_max_mm": errors["body_pos"][:, i].max().item(),
                    "ang_vel_rmse_rads": errors["body_ang_vel_sq"][:, i].mean().sqrt().item(),
                }
                for i, name in enumerate(TRACK_BODY_NAMES[1:])
            },
            "action_rate_rms": float(np.sqrt(np.mean(self.action_deltas))) if self.action_deltas else 0.0,
            "max_soft_limit_excess_rad": self.max_soft_excess,
            "mean_step_reward": float(np.mean(self.rewards)) if self.rewards else 0.0,
        }


@torch.inference_mode()
def evaluate(engine, config, motion, actor, args, *, rng=None):
    """Evaluate frame 0 and each post-step state through the final reference frame."""
    frames = torch.arange(motion.num_frames)
    ref = select_body_state(motion.frame(frames), body_indices(motion.body_names))
    alignment = yaw_quat(torch.zeros(1))
    translation = -ref.pos[:1, 0].clone()
    translation[:, 2] = 0
    targets = align_reference(ref, alignment, translation)

    if rng is None:
        rng = np.random.default_rng(SEED)
    metrics = TrackingMetrics()
    trials = []
    limits = engine.soft_joint_limits
    for _ in range(args.num_trials):
        delta_pos = rng.uniform(-args.init_pos_noise, args.init_pos_noise, (1, 3))
        delta_yaw = float(rng.uniform(-args.init_yaw_noise, args.init_yaw_noise))
        yaw = yaw_quat(torch.tensor([delta_yaw], dtype=targets.quat.dtype))
        root_pos = targets.pos[:1, 0] + torch.as_tensor(delta_pos, dtype=targets.pos.dtype)
        root_quat = quat_mul(yaw, targets.quat[:1, 0])
        root_lin = quat_rotate(yaw, targets.lin_vel[:1, 0])
        root_ang = quat_rotate(yaw, targets.ang_vel[:1, 0])
        engine.reset(
            torch.cat((root_pos, root_quat), dim=-1),
            torch.cat((root_lin, root_ang), dim=-1),
            motion.joint_pos[:1], motion.joint_vel[:1],
        )

        action = ((motion.joint_pos[:1] - config.action_offset) / config.action_scale).clamp(
            -config.action_clip, config.action_clip
        )
        previous_action = action
        survived = 0
        for i in range(motion.num_frames):
            actual, q, qdot = engine.sample()
            target = BodyState(
                targets.pos[i:i + 1], targets.quat[i:i + 1],
                targets.lin_vel[i:i + 1], targets.ang_vel[i:i + 1],
            )
            reason = failure_reason(actual, target, q, qdot)
            if reason != "nonfinite_state":
                metrics.sample(actual, target, q, limits)
            if i:
                reward = -5.5
                if reason != "nonfinite_state":
                    raw, _ = tracking_reward(actual, target, q, limits, action, previous_action)
                    if raw.isfinite().item():
                        reward = raw.item()
                metrics.rewards.append(reward * CONTROL_DT)
            if reason:
                break
            survived += 1
            if i == motion.num_frames - 1:
                reason = "completed"
                break
            obs = build_observation(actual, q, qdot, action, motion, frames[i:i + 1], alignment, config)
            if not obs.isfinite().all():
                reason = "nonfinite_observation"
                break
            raw_action = actor(obs)
            if not raw_action.isfinite().all():
                reason = "nonfinite_action"
                break
            previous_action = action
            action = raw_action.clamp(-config.action_clip, config.action_clip)
            metrics.action_deltas.append((action - previous_action).square().mean().item())
            if not engine.advance(config.position_target(action)):
                metrics.rewards.append(-5.5 * CONTROL_DT)
                reason = "nonfinite_state"
                break

        trials.append({
            "completed": reason == "completed",
            "completion_ratio": survived / motion.num_frames,
            "frames_survived": survived,
            "total_frames": motion.num_frames,
            "termination_reason": reason,
            "init_pos_delta_m": delta_pos[0].tolist(),
            "init_yaw_delta_rad": delta_yaw,
        })

    total_frames = motion.num_frames * len(trials)
    frames_survived = sum(trial["frames_survived"] for trial in trials)
    reasons = {trial["termination_reason"] for trial in trials}
    return {
        "completed": all(trial["completed"] for trial in trials),
        "completion_ratio": frames_survived / total_frames,
        "frames_survived": frames_survived,
        "total_frames": total_frames,
        "termination_reason": trials[0]["termination_reason"] if len(reasons) == 1 else "mixed",
        "num_trials": len(trials),
        "trial_completion_rate": sum(trial["completed"] for trial in trials) / len(trials),
        "trials": trials,
        **metrics.summarize(),
    }


def batch_report(clips):
    """Macro averages give every manifest clip equal weight."""
    reports = list(clips.values())
    means = {
        key: float(np.mean([row[key] for row in reports]))
        for key, value in reports[0].items()
        if type(value) in (int, float)
    }
    worst_id = min(clips, key=lambda clip: (clips[clip]["completion_ratio"], -clips[clip]["mpkpe_mean_mm"]))
    worst = clips[worst_id]
    return {
        "clip_count": len(clips),
        "clips": clips,
        "summary": {
            "means": means,
            "worst_clip": {
                "clip_id": worst_id,
                "completion_ratio": worst["completion_ratio"],
                "mpkpe_mean_mm": worst["mpkpe_mean_mm"],
            },
            "clips_at_or_above_90_pct": sum(row["completion_ratio"] >= 0.9 for row in reports),
            "clips_at_or_above_80_pct": sum(row["completion_ratio"] >= 0.8 for row in reports),
        },
    }


def write_report(report, path):
    output = json.dumps(report, indent=2, allow_nan=False)
    if path is None:
        print(output)
    else:
        path.write_text(output + "\n")
    if "clips" in report:
        for name, result in report["clips"].items():
            print(f"{name} | {result['termination_reason']} | {result['completion_ratio']:.1%} frames"
                  f" | MPKPE {result['mpkpe_mean_mm']:.2f} mm", file=sys.stderr)
        summary = report["summary"]
        mean = summary["means"]["completion_ratio"]
        print(f"Mean frame completion {mean:.1%} | worst {summary['worst_clip']['clip_id']}"
              f" | >=90% {summary['clips_at_or_above_90_pct']}/{report['clip_count']}"
              f" | >=80% {summary['clips_at_or_above_80_pct']}/{report['clip_count']}", file=sys.stderr)
        return
    print(
        f"{report['termination_reason']} | {report['frames_survived']}/{report['total_frames']} frames"
        f" | MPKPE {report['mpkpe_mean_mm']:.2f} mm"
        f" | anchor {report['anchor_pos_mean_mm']:.2f} mm"
        f" | mean step reward {report['mean_step_reward']:.4f}",
        file=sys.stderr,
    )
