#!/usr/bin/env python3
"""Compare the C++ motion slot with the Python MuJoCo actor on frozen clips."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "training"))

from scripts.eval_motion_mujoco import MujocoMotion
from scripts.export_motion_bin import export_clip
from g1_wholebody.evaluation import DeploymentConfig, OnnxActor, build_observation
from g1_wholebody.motion_reference import load_motion_clips
from g1_wholebody.observations import heading_alignment, quat_mul, yaw_quat


OBS_TOLERANCE = 1e-6
ACTION_TOLERANCE = 1e-5


def cases(engine, motion, config, actor):
    offsets = (0, 1, motion.num_frames // 2, motion.num_frames - 2, motion.num_frames - 1)
    for case, frame in enumerate(offsets):
        anchor = motion.anchor_id
        initial = quat_mul(yaw_quat(torch.tensor([(-2.8, 0.4, 2.6)[case % 3]])),
                           motion.body_quat_w[:1, anchor])
        measured = quat_mul(yaw_quat(torch.tensor([0.15 * case])), initial)
        position = motion.body_pos_w[frame:frame + 1, anchor].clone()
        position[:, :2] = torch.tensor([1.2, -0.8])
        pose = torch.cat((position, measured), dim=-1)
        velocity = torch.tensor([[0.8, 0.1, -0.03, 0.27, -0.39, 0.51]])
        q = motion.joint_pos[frame:frame + 1] + torch.linspace(-0.02, 0.02, 29)
        qdot = motion.joint_vel[frame:frame + 1] + 0.11
        engine.reset(pose, velocity, q, qdot)
        body, q, qdot = engine.sample()
        last_action = torch.linspace(-0.7, 0.9, 29)[None]
        alignment = heading_alignment(initial, motion.body_quat_w[:1, anchor])
        obs = build_observation(body, q, qdot, last_action, motion, torch.tensor([frame]), alignment, config)
        # Feed the same physical snapshot to C++. MuJoCo free-joint angular qvel is body-frame.
        angular = engine.data.qvel[engine.root_dof + 3:engine.root_dof + 6]
        # Compute gravity in C++ from the provided pelvis quaternion.
        sample = torch.cat((initial[0], body.quat[0, 0], torch.tensor(angular),
                            q[0], qdot[0], last_action[0]))
        line = " ".join([str(frame), *(format(float(x), ".17g") for x in sample)])
        yield line, obs.numpy()[0], actor(obs).numpy()[0]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--cpp", type=Path, default=ROOT / "deploy_cpp/build/g1_motion_parity")
    parser.add_argument("--manifest", type=Path, default=ROOT / "motion/processed/phase1b_suite/motion_manifest.json")
    parser.add_argument("--g1m-dir", type=Path, help="verify every manifest clip against its existing .g1m file")
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args(argv)
    config = DeploymentConfig.load(args.config)
    actor = OnnxActor(args.policy)
    clips = load_motion_clips(args.manifest)
    engine = MujocoMotion(config)
    names = clips if args.g1m_dir else ("squat_stand", "walk_natural")
    results = {}
    with TemporaryDirectory(prefix="g1-motion-parity-") as temporary:
        for name in names:
            motion = clips[name]
            binary = Path(temporary) / f"{name}.g1m"
            export_clip(motion, binary)
            if args.g1m_dir:
                frozen = args.g1m_dir / binary.name
                if frozen.read_bytes() != binary.read_bytes():
                    raise ValueError(f"{frozen} does not match the manifest clip")
                binary = frozen
            samples, observations, actions = zip(*cases(engine, motion, config, actor))
            result = subprocess.run(
                [str(args.cpp), str(args.policy), str(args.config), str(binary)],
                input="\n".join(samples) + "\n", capture_output=True, text=True, timeout=30,
            )
            if result.returncode:
                raise RuntimeError(result.stderr.strip())
            lines = result.stdout.splitlines()
            if len(lines) != len(samples) * 2:
                raise ValueError(f"{name}: incorrect number of C++ responses")
            cpp_obs = np.stack([np.fromstring(row, sep=" ") for row in lines[::2]])
            cpp_act = np.stack([np.fromstring(row, sep=" ") for row in lines[1::2]])
            if cpp_obs.shape != np.shape(observations) or cpp_act.shape != np.shape(actions):
                raise ValueError(f"{name}: unexpected C++ observation or action dimensions")
            obs_errors = np.max(np.abs(cpp_obs - observations), axis=1)
            act_errors = np.max(np.abs(cpp_act - actions), axis=1)
            obs_error = float(obs_errors.max())
            act_error = float(act_errors.max())
            print(f"{name}: obs max={obs_error:.8g}, action max={act_error:.8g}")
            if not (obs_error < OBS_TOLERANCE and act_error < ACTION_TOLERANCE):
                raise AssertionError(f"{name}: C++/Python parity failed")
            results[name] = {
                "g1m_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
                "observation_max_abs_error": obs_error,
                "action_max_abs_error": act_error,
                "snapshots": [
                    {
                        "frame": int(sample.split(" ", 1)[0]),
                        "observation_max_abs_error": float(obs),
                        "action_max_abs_error": float(act),
                    }
                    for sample, obs, act in zip(samples, obs_errors, act_errors)
                ],
            }
    if args.json_out:
        args.json_out.write_text(json.dumps({
            "passed": True,
            "policy_sha256": hashlib.sha256(args.policy.read_bytes()).hexdigest(),
            "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
            "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
            "snapshots": sum(len(clip["snapshots"]) for clip in results.values()),
            "observation_tolerance": OBS_TOLERANCE,
            "action_tolerance": ACTION_TOLERANCE,
            "observation_max_abs_error": max(clip["observation_max_abs_error"] for clip in results.values()),
            "action_max_abs_error": max(clip["action_max_abs_error"] for clip in results.values()),
            "clips": results,
        }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
