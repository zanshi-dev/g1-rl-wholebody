#!/usr/bin/env python3
"""GPU integration smoke test, not a trained policy evaluation."""

import argparse
import sys
from pathlib import Path

from isaaclab.app import AppLauncher


ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT / "training"))

parser = argparse.ArgumentParser()

parser.add_argument("--num_envs", type=int, default=32)
parser.add_argument("--steps", type=int, default=500)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--no-rsi", action="store_true")
parser.add_argument("--fixed-heading", action="store_true")

AppLauncher.add_app_launcher_args(parser)

args = parser.parse_args()

launcher = AppLauncher(args)
simulation_app = launcher.app

import torch

from g1_wholebody.tracking_env import MotionTrackingEnv
from g1_wholebody.tracking_env_cfg import MotionTrackingEnvCfg


def main():
    cfg = MotionTrackingEnvCfg()

    cfg.scene.num_envs = args.num_envs
    cfg.sim.device = args.device
    cfg.seed = args.seed

    cfg.uniform_rsi = not args.no_rsi
    cfg.randomize_heading = not args.fixed_heading

    env = MotionTrackingEnv(cfg)

    failed_count = 0
    completed_count = 0
    truncated_count = 0
    reward_sum = 0.0

    try:
        obs, extras = env.reset(seed=args.seed)

        print(
            "Actor:", tuple(obs["policy"].shape),
            flush=True,
        )

        print(
            "Critic:", tuple(obs["critic"].shape),
            flush=True,
        )

        assert obs["policy"].shape == (args.num_envs, 273)
        assert obs["critic"].shape == (args.num_envs, 478)

        assert torch.isfinite(obs["policy"]).all()
        assert torch.isfinite(obs["critic"]).all()

        print("Physics dt:", env.physics_dt)
        print("Policy dt:", env.step_dt)

        assert abs(env.step_dt - 0.02) < 1e-8

        N = args.num_envs

        with torch.inference_mode():
            for step in range(args.steps):

                # Open-loop reference command.
                # This is NOT a learned tracking actor.
                q_ref, _ = env.motion.preview(env.frame_ids)

                action = (
                    q_ref[:, 1]
                    - env.default_joint_pos
                ) / cfg.action_scale

                obs, reward, terminated, truncated, info = (
                    env.step(action)
                )

                assert obs["policy"].shape == (N, 273)
                assert obs["critic"].shape == (N, 478)
                assert reward.shape == (N,)

                assert torch.isfinite(obs["policy"]).all()
                assert torch.isfinite(obs["critic"]).all()
                assert torch.isfinite(reward).all()

                if env.nonfinite_reward.any():
                    raise RuntimeError(
                        f"Nonfinite raw reward at step {step}"
                    )

                failed_count += int(
                    env.last_failed.sum().item()
                )

                completed_count += int(
                    env.last_completed.sum().item()
                )

                truncated_count += int(
                    truncated.sum().item()
                )

                reward_sum += reward.mean().item()

                if (step + 1) % 50 == 0:
                    print(
                        f"Step {step + 1}/{args.steps} "
                        f"reward={reward.mean().item():.4f} "
                        f"failed={failed_count} "
                        f"completed={completed_count}",
                        flush=True,
                    )

        print("\n=== SMOKE SUMMARY ===")
        print("Environments:", N)
        print("Steps:", args.steps)
        print("Mean reward:", reward_sum / args.steps)
        print("Failed episodes:", failed_count)
        print("Completed reference episodes:", completed_count)
        print("Truncated episodes:", truncated_count)

        print("INTERFACE SMOKE: PASS")
        print("No learned policy evaluated")

    finally:
        env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
