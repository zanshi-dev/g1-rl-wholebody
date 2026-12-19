#!/usr/bin/env python3
"""Train an asymmetric PPO whole-body tracking policy."""

import argparse
import hashlib
import json
import subprocess
import sys

from datetime import datetime
from importlib.metadata import version
from pathlib import Path

from isaaclab.app import AppLauncher


ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT / "training"))

parser = argparse.ArgumentParser()

parser.add_argument(
    "--num_envs", type=int, default=4096
)

parser.add_argument(
    "--max_iterations", type=int, default=500
)

parser.add_argument(
    "--save_interval", type=int, default=500
)

parser.add_argument(
    "--seed", type=int, default=42
)

parser.add_argument(
    "--run_name", default="squat_uniform"
)

parser.add_argument(
    "--no-rsi", action="store_true"
)

parser.add_argument(
    "--fixed-heading", action="store_true"
)

AppLauncher.add_app_launcher_args(parser)

args = parser.parse_args()

launcher = AppLauncher(args)
simulation_app = launcher.app

import torch

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

from rsl_rl.runners import OnPolicyRunner

from g1_wholebody.tracking_env import MotionTrackingEnv
from g1_wholebody.tracking_env_cfg import MotionTrackingEnvCfg
from g1_wholebody.ppo_cfg import MotionTrackingPPORunnerCfg

from g1_wholebody.motion_reference import (
    POLICY_JOINT_NAMES,
    ReferenceActionRangeError,
)
from g1_wholebody.export_actor import export_actor


class TrackingVecEnv(RslRlVecEnvWrapper):
    """Add tracking diagnostics to the standard wrapper."""

    def step(self, actions):
        obs, rewards, dones, infos = super().step(actions)

        raw = self.unwrapped

        log = infos.setdefault("log", {})

        for name, value in raw.last_reward_terms.items():
            log[f"Tracking/{name}"] = (
                value.detach().mean()
            )

        log["Tracking/rsi_completed_per_step"] = (
            raw.last_completed.float().sum()
        )

        log["Tracking/failed_per_step"] = (
            raw.last_failed.float().sum()
        )

        if raw.nonfinite_reward.any().item():
            raise RuntimeError(
                "Non-finite tracking reward detected"
            )

        return obs, rewards, dones, infos


def get_policy(runner):
    # Check the installed RSL-RL object, rather than
    # assuming the attribute name across versions.
    for name in ("policy", "actor_critic"):
        policy = getattr(
            runner.alg, name, None
        )

        if policy is not None:
            return policy

    raise RuntimeError(
        "Cannot locate RSL-RL ActorCritic"
    )


def check_network_dimensions(policy):
    for name, expected in (
        ("actor", 273),
        ("critic", 478),
    ):
        net = getattr(policy, name)

        first = next(
            m for m in net.modules()
            if isinstance(m, torch.nn.Linear)
        )

        if first.in_features != expected:
            raise RuntimeError(
                f"{name} expected {expected}, "
                f"got {first.in_features}"
            )

        print(
            f"{name} input: {first.in_features}",
            flush=True,
        )


def main():
    rsl_version = version("rsl-rl-lib")

    if rsl_version != "3.0.1":
        raise RuntimeError(
            f"Expected RSL-RL 3.0.1, got {rsl_version}"
        )

    if args.max_iterations < 1:
        raise ValueError("max_iterations must be positive")

    if args.save_interval < 1:
        raise ValueError("save_interval must be positive")

    torch.manual_seed(args.seed)

    cfg = MotionTrackingEnvCfg()

    cfg.scene.num_envs = args.num_envs
    cfg.sim.device = args.device
    cfg.seed = args.seed

    cfg.uniform_rsi = not args.no_rsi
    cfg.randomize_heading = not args.fixed_heading

    ppo_cfg = MotionTrackingPPORunnerCfg()

    ppo_cfg.seed = args.seed
    ppo_cfg.device = args.device
    ppo_cfg.max_iterations = args.max_iterations
    ppo_cfg.save_interval = args.save_interval
    ppo_cfg.run_name = args.run_name

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    log_dir = (
        ROOT
        / "logs/motion_tracking"
        / f"{timestamp}_{args.run_name}_seed{args.seed}"
    )

    log_dir.mkdir(parents=True, exist_ok=False)

    runner_cfg = ppo_cfg.to_dict()

    (log_dir / "ppo_cfg.json").write_text(
        json.dumps(
            runner_cfg,
            indent=2,
            default=str,
        )
    )

    metadata_path = log_dir / "run_metadata.json"
    action_metadata = {
        "motion_file": cfg.motion_file,
        "action_scale": cfg.action_scale,
        "action_clip": cfg.action_clip,
    }

    try:
        raw_env = MotionTrackingEnv(cfg)
    except ReferenceActionRangeError as error:
        metadata_path.write_text(
            json.dumps({
                **action_metadata,
                "reference_max_required_action": error.max_required_action,
                "reference_action_range_error": str(error),
            }, indent=2)
        )
        raise

    try:
        metadata = {
            "git_commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                cwd=ROOT,
                text=True,
            ).strip(),

            "seed": args.seed,
            "num_envs": args.num_envs,
            "max_iterations": args.max_iterations,

            "rsl_rl_version": rsl_version,
            "torch_version": torch.__version__,

            "physics_dt": raw_env.physics_dt,
            "policy_dt": raw_env.step_dt,

            "uniform_rsi": cfg.uniform_rsi,

            "randomize_heading":
                cfg.randomize_heading,

            "policy_joint_names":
                list(POLICY_JOINT_NAMES),

            "default_joint_pos":
                raw_env.default_joint_pos[0].cpu().tolist(),

            **action_metadata,
            "reference_max_required_action": raw_env.reference_max_required_action,

            "observation_scales":
                raw_env.obs_scales,

            "last_action_semantics":
                "clipped_action",

            "actor_dim": 273,
            "critic_dim": 478,
            "action_dim": 29,

            "motion_sha256": hashlib.sha256(
                Path(cfg.motion_file).read_bytes()
            ).hexdigest(),
        }

        metadata_path.write_text(
            json.dumps(metadata, indent=2)
        )

        env = TrackingVecEnv(
            raw_env,
            clip_actions=None,
        )

        obs = env.get_observations()

        assert obs["policy"].shape == (
            args.num_envs, 273
        )

        assert obs["critic"].shape == (
            args.num_envs, 478
        )

        assert torch.isfinite(obs["policy"]).all()
        assert torch.isfinite(obs["critic"]).all()

        print("\n=== TRAINING CONTRACT ===")

        print(json.dumps(metadata, indent=2))

        runner = OnPolicyRunner(
            env,
            runner_cfg,
            log_dir=str(log_dir),
            device=args.device,
        )

        policy = get_policy(runner)

        check_network_dimensions(policy)

        print("=== PPO TRAINING START ===")

        runner.learn(
            num_learning_iterations=args.max_iterations,

            # RSI controls episode phase explicitly.
            init_at_random_ep_len=False,
        )

        policy = get_policy(runner)

        policy.eval()

        # Compare the raw actor against the actual
        # RSL-RL inference path before exporting.
        obs = env.get_observations()

        with torch.inference_mode():
            expected = policy.act_inference(obs)

            actual = policy.actor(
                obs["policy"]
            )

            torch.testing.assert_close(
                expected,
                actual,
                rtol=1e-5,
                atol=1e-6,
            )

        export_actor(
            policy,
            log_dir / "exported",
        )

        print("=== TRAINING COMPLETE ===")
        print("LOG_DIR:", log_dir)

    finally:
        raw_env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
