#!/usr/bin/env python3
"""Independent Phase 2 recovery training entrypoint."""

import argparse
import json
import math
import os
import subprocess
import sys
import time

from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT / "training"))


def parse_args():

    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser()

    parser.add_argument("--num_envs", type=int, default=64)

    parser.add_argument(
        "--max_iterations", type=int, default=20
    )

    parser.add_argument(
        "--save_interval", type=int, default=100
    )

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run_name", default="recovery")

    parser.add_argument(
        "--postures", default="supine"
    )

    parser.add_argument(
        "--critic-mode",
        choices=("single", "multi"),
        default="multi",
    )

    parser.add_argument(
        "--no-dr", action="store_true"
    )

    parser.add_argument(
        "--initial-pull-force", type=float, default=200.0
    )

    parser.add_argument(
        "--lambda-l2c2-actor", type=float, default=0.1
    )

    parser.add_argument(
        "--lambda-l2c2-critic", type=float, default=0.1
    )

    parser.add_argument(
        "--gate0", action="store_true"
    )

    parser.add_argument(
        "--runtime-evidence", type=Path
    )

    parser.add_argument(
        "--resume", type=Path
    )

    AppLauncher.add_app_launcher_args(parser)

    parser.set_defaults(headless=True)

    args = parser.parse_args()

    if (
        args.num_envs < 1
        or args.max_iterations < 1
        or args.save_interval < 1
    ):
        parser.error("Invalid environment/iteration counts")

    if not 0 <= args.initial_pull_force <= 200:
        parser.error("Invalid initial assistance")

    if (
        args.lambda_l2c2_actor < 0
        or args.lambda_l2c2_critic < 0
    ):
        parser.error("Invalid L2C2 coefficients")

    if args.gate0:

        if args.max_iterations > 20:
            parser.error("Gate 0 is limited to 20 iterations")

        if args.num_envs > 64:
            parser.error("Gate 0 is limited to 64 environments")

    elif args.runtime_evidence is None:

        parser.error(
            "Formal training requires qualified Isaac runtime evidence"
        )

    return args


def verify_runtime_evidence(path):

    from g1_wholebody.fall_recovery.asset_contract import (
        ASSET_HASHES,
    )

    with path.open(encoding="utf-8") as stream:
        evidence = json.load(stream)

    if (
        evidence.get("schema_version") != 1
        or evidence.get("status") != "PASS"
        or evidence.get("isaac_runtime_verified") is not True
        or evidence.get("asset_hashes") != ASSET_HASHES
    ):
        raise RuntimeError(
            "Invalid or incomplete Isaac runtime evidence"
        )

    return evidence


def git_output(*args):

    return subprocess.check_output(
        ["git", "-C", str(ROOT), *args],
        text=True,
    ).strip()


def atomic_json(path, data):

    temporary = path.with_suffix(path.suffix + ".tmp")

    temporary.write_text(
        json.dumps(data, indent=2, ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )

    os.replace(temporary, path)


def main(args):

    import torch

    from importlib.metadata import version
    from torch.utils.tensorboard import SummaryWriter

    from g1_wholebody.fall_recovery.asset_contract import (
        ASSET_HASHES,
        POOL_HASHES,
        sha256_file,
        verify_recovery_assets,
    )

    from g1_wholebody.fall_recovery.env_cfg import (
        FallRecoveryEnvCfg,
    )

    from g1_wholebody.fall_recovery.env import (
        FallRecoveryEnv,
    )

    from g1_wholebody.fall_recovery.pose_pool import (
        parse_postures,
    )

    from g1_wholebody.fall_recovery.rewards import (
        REWARD_GROUP_WEIGHTS,
    )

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

    verify_recovery_assets(ROOT)

    runtime_evidence = None

    if not args.gate0:
        runtime_evidence = verify_runtime_evidence(
            args.runtime_evidence
        )

    postures = parse_postures(args.postures)

    cfg = FallRecoveryEnvCfg()

    cfg.seed = args.seed
    cfg.sim.device = args.device

    cfg.scene.num_envs = args.num_envs
    cfg.postures = ",".join(postures)
    cfg.critic_mode = args.critic_mode

    cfg.enable_dr = not args.no_dr
    cfg.initial_pull_force_n = args.initial_pull_force

    ppo_cfg = replace(
        PPOConfig(),
        lambda_l2c2_actor=args.lambda_l2c2_actor,
        lambda_l2c2_critic=args.lambda_l2c2_critic,
    )

    if (
        args.num_envs * ppo_cfg.num_steps_per_env
        < ppo_cfg.num_mini_batches
    ):
        raise RuntimeError("Insufficient rollout batch size")

    source_paths = sorted(
        (ROOT / "training/g1_wholebody/fall_recovery").glob(
            "*.py"
        )
    )

    source_paths.append(Path(__file__).resolve())

    source_hashes = {
        str(path.relative_to(ROOT)): sha256_file(path)
        for path in source_paths
    }

    git_status = git_output(
        "status", "--porcelain", "--untracked-files=normal"
    )

    # Gate 0 permits uncommitted implementation.
    # Formal training does not.
    if not args.gate0 and git_status:
        raise RuntimeError("Formal training requires clean Git")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    log_dir = (
        ROOT / "logs/fall_recovery"
        / f"{stamp}_{args.run_name}_seed{args.seed}"
    )

    log_dir.mkdir(parents=True, exist_ok=False)

    metadata = {
        "schema_version": 1,
        "status": "running",
        "git_commit": git_output("rev-parse", "HEAD"),
        "git_dirty": bool(git_status),
        "source_sha256": source_hashes,
        "asset_hashes": ASSET_HASHES,
        "pool_hashes": POOL_HASHES,
        "seed": args.seed,
        "num_envs": args.num_envs,
        "max_iterations": args.max_iterations,
        "postures": list(postures),
        "critic_mode": args.critic_mode,
        "num_critics": 4 if args.critic_mode == "multi" else 1,
        "actor_dim": 466,
        "critic_dim": 481,
        "action_dim": 29,
        "history_length": 5,
        "history_layout": "term_major",
        "physics_dt": cfg.sim.dt,
        "policy_dt": cfg.sim.dt * cfg.decimation,
        "episode_length_s": cfg.episode_length_s,
        "action_scale": cfg.action_scale,
        "action_clip": cfg.action_clip,
        "beta_range": [cfg.beta_min, cfg.beta_max],
        "beta_default": 0.6,
        "dr_enabled": cfg.enable_dr,
        "ground_friction_range": cfg.ground_friction_range,
        "torso_mass_delta_range": cfg.torso_mass_delta_range,
        "initial_pull_force_n": cfg.initial_pull_force_n,
        "reward_groups": ["task", "style", "regu", "post"],
        "reward_group_weights": list(REWARD_GROUP_WEIGHTS),
        "ppo_config": asdict(ppo_cfg),
        "gate0": args.gate0,
        "runtime_evidence_path": (
            str(args.runtime_evidence)
            if args.runtime_evidence else None
        ),
        "runtime_evidence_sha256": (
            sha256_file(args.runtime_evidence)
            if args.runtime_evidence else None
        ),
        "resume_checkpoint": (
            str(args.resume) if args.resume else None
        ),
        "versions": {
            name: version(name)
            for name in (
                "isaaclab",
                "isaacsim",
                "torch",
                "numpy",
            )
        },
    }

    atomic_json(
        log_dir / "run_metadata.json", metadata
    )

    atomic_json(
        log_dir / "ppo_cfg.json", asdict(ppo_cfg)
    )

    print("LOG_DIR:", log_dir, flush=True)

    env = None
    writer = None

    try:

        torch.manual_seed(args.seed)

        env = FallRecoveryEnv(cfg)

        # Same initialization seed for the shared actor
        # in both critic ablation arms.
        torch.manual_seed(args.seed)

        model = MultiCriticActorCritic(
            critic_mode=args.critic_mode,
            init_noise_std=ppo_cfg.init_noise_std,
        ).to(env.device)

        algorithm = MultiCriticPPO(
            model,
            REWARD_GROUP_WEIGHTS,
            ppo_cfg,
        )

        buffer = RolloutBuffer(
            num_steps=ppo_cfg.num_steps_per_env,
            num_envs=args.num_envs,
            critic_mode=args.critic_mode,
            device=env.device,
        )

        generator = torch.Generator(device=env.device)
        generator.manual_seed(args.seed + 103)

        start_iteration = 0

        if args.resume:

            checkpoint = torch.load(
                args.resume,
                map_location=env.device,
                weights_only=True,
            )

            previous = checkpoint["metadata"]

            for key in (
                "critic_mode",
                "postures",
                "seed",
                "num_envs",
                "dr_enabled",
                "initial_pull_force_n",
                "reward_group_weights",
                "asset_hashes",
                "pool_hashes",
            ):

                if previous[key] != metadata[key]:
                    raise RuntimeError(
                        f"Resume configuration mismatch: {key}"
                    )

            algorithm.load_state_dict(
                checkpoint["algorithm"]
            )

            env.curriculum.load_state_dict(
                checkpoint["curriculum"]
            )

            start_iteration = checkpoint["iteration"] + 1

        if start_iteration >= args.max_iterations:
            raise RuntimeError("No remaining training iterations")

        # Resume restores model/optimizer/curriculum,
        # not a bitwise-identical PhysX simulation state.
        obs, _ = env.reset(seed=args.seed)

        validate_observation(obs, args.num_envs)

        writer = SummaryWriter(str(log_dir))

        started = time.monotonic()

        def save_checkpoint(iteration):

            path = log_dir / f"model_{iteration}.pt"

            temporary = path.with_suffix(".pt.tmp")

            torch.save(
                {
                    "schema_version": 1,
                    "iteration": iteration,
                    "algorithm": algorithm.state_dict(),
                    "curriculum": env.curriculum.state_dict(),
                    "metadata": metadata,
                },
                temporary,
            )

            os.replace(temporary, path)

            print("CHECKPOINT:", path, flush=True)

        for iteration in range(
            start_iteration, args.max_iterations
        ):

            t0 = time.monotonic()

            obs, stats = collect_rollout(
                env, model, buffer, obs
            )

            collected = time.monotonic()

            if stats["Rollout/terminated"] != 0:
                raise FloatingPointError(
                    "Nonfinite simulation termination detected"
                )

            metrics = algorithm.update(
                buffer, generator=generator
            )

            finished = time.monotonic()

            stats.update(metrics)

            # Curriculum state metrics must be current,
            # rather than averaged across a stage change.
            stats.update(env.curriculum.metrics())

            stats["Performance/steps_per_s"] = (
                args.num_envs
                * ppo_cfg.num_steps_per_env
                / (finished - t0)
            )

            stats["Performance/collection_s"] = (
                collected - t0
            )

            stats["Performance/learning_s"] = (
                finished - collected
            )

            stats["Performance/elapsed_s"] = (
                finished - started
            )

            stats["Training/total_timesteps"] = (
                (iteration + 1)
                * args.num_envs
                * ppo_cfg.num_steps_per_env
            )

            record = {"iteration": iteration}

            for name, value in stats.items():

                value = float(value)

                if not math.isfinite(value):
                    raise FloatingPointError(
                        f"Nonfinite metric: {name}"
                    )

                writer.add_scalar(
                    name, value, iteration
                )

                record[name] = value

            with (
                log_dir / "metrics.jsonl"
            ).open("a") as stream:

                stream.write(
                    json.dumps(record, allow_nan=False) + "\n"
                )

            writer.flush()

            print(
                f"\nLearning iteration "
                f"{iteration}/{args.max_iterations}",
                flush=True,
            )

            for name, value in record.items():

                if name != "iteration":
                    print(
                        f"  {name}: {value:.6g}",
                        flush=True,
                    )

            if (
                iteration % args.save_interval == 0
                or iteration == args.max_iterations - 1
            ):
                save_checkpoint(iteration)

        from g1_wholebody.fall_recovery.export import (
            export_recovery_actor,
        )

        export_report = export_recovery_actor(
            model, log_dir
        )

        metadata["onnx_parity"] = export_report

        metadata["status"] = "complete"

        metadata["final_iteration"] = (
            args.max_iterations - 1
        )

        metadata["final_pull_force_n"] = (
            env.curriculum.force_n
        )

        metadata["nonfinite_events"] = (
            env.nonfinite_events
        )

        atomic_json(
            log_dir / "run_metadata.json",
            metadata,
        )

        print("=== TRAINING COMPLETE ===", flush=True)
        print("LOG_DIR:", log_dir, flush=True)

    except BaseException as error:

        metadata["status"] = "failed"

        metadata["error"] = (
            f"{type(error).__name__}: {error}"
        )

        atomic_json(
            log_dir / "run_metadata.json",
            metadata,
        )

        raise

    finally:

        if writer is not None:
            writer.close()

        if env is not None:
            env.close()


def supervised_main():

    from g1_wholebody.fall_recovery.isaac_process import (
        isaac_session,
    )

    try:
        args = parse_args()
    except SystemExit as error:
        if error.code == 0:
            return
        raise

    with isaac_session(args):
        main(args)


if __name__ == "__main__":

    from g1_wholebody.fall_recovery.isaac_process import (
        run_supervised,
    )

    raise SystemExit(run_supervised(supervised_main))
