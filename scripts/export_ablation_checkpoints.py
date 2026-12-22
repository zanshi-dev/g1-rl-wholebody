#!/usr/bin/env python3
"""Audit and export the Phase 1B ablation checkpoints with RSL-RL on CPU."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
import yaml
from importlib.metadata import version
from rsl_rl.modules import ActorCritic

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))

from g1_wholebody.evaluation import DeploymentConfig, OnnxActor
from g1_wholebody.export_actor import export_actor
from g1_wholebody.motion_reference import POLICY_JOINT_NAMES, load_motion_clips
from g1_wholebody.observations import ACTION_DIM, ACTOR_DIM, ACTOR_TERMS

RUN_ROOT = ROOT / "logs/motion_tracking"
UNIFORM = RUN_ROOT / "20261221_072520_phase1b_uniform_2500_seed42"
ADAPTIVE = RUN_ROOT / "20261221_095044_phase1b_adaptive_2500_seed42"
GATE1 = RUN_ROOT / "20261221_062813_phase1b_gate1_adaptive_500_seed42/params/deploy.yaml"
RECORDS = ROOT / "artifacts/phase1b/ablation"
OUTPUT = ROOT / "artifacts/phase1b/final_ablation"
CHECKPOINTS = (500, 1000, 1500, 2000, 2499)
TOLERANCE = 1e-5


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def compare_conditions(runs, records):
    metadata = {k: read_json(p / "run_metadata.json") for k, p in runs.items()}
    ppo = {k: read_json(p / "ppo_cfg.json") for k, p in runs.items()}
    for configs, allowed in ((metadata, {"sampler"}), (ppo, {"run_name"})):
        a, b = configs.values()
        differences = {k for k in a.keys() | b.keys() if a.get(k) != b.get(k) or (k in a) != (k in b)}
        require(differences == allowed, f"Unexpected configuration differences: {sorted(differences ^ allowed)}")

    git_commit = (records / "git_commit.txt").read_text().strip()
    subprocess.run(["git", "cat-file", "-e", f"{git_commit}^{{commit}}"], cwd=ROOT, check=True)
    official_manifest_hash = (records / "manifest.sha256").read_text().split()[0]
    require((records / "exit_code.txt").read_text().strip() == "0", "Training launcher did not succeed")
    budgets = {}
    for sampler, meta in metadata.items():
        cfg = ppo[sampler]
        require(meta["git_commit"] == git_commit and meta["sampler"] == sampler,
                f"{sampler}: sampler or training commit mismatch")
        require(meta["seed"] == cfg["seed"] and meta["max_iterations"] == cfg["max_iterations"] == 2500,
                f"{sampler}: seed or budget inconsistency")
        require(cfg["run_name"] == f"phase1b_{sampler}_2500", f"{sampler}: run name mismatch")
        require(meta["sim2sim_dr"] and (meta["uniform_rsi"] and meta["randomize_heading"]),
                f"{sampler}: expected Phase 1B DR and RSI")
        require(meta["motion_sha256"] == official_manifest_hash == digest(ROOT / meta["manifest_file"]),
                f"{sampler}: manifest SHA-256 mismatch")
        require(meta["rsl_rl_version"] == version("rsl-rl-lib"),
                f"{sampler}: local RSL-RL differs from training")
        require(Path((records / f"{sampler}_run.txt").read_text().strip()).name == runs[sampler].name,
                f"{sampler}: recorded run directory mismatch")
        budgets[sampler] = meta["num_envs"] * cfg["num_steps_per_env"] * cfg["max_iterations"]
        with (records / f"{sampler}.log").open("rb") as stream:
            stream.seek(max(stream.seek(0, 2) - 16384, 0))
            footer = stream.read().decode(errors="replace")
        require(f"Total timesteps: {budgets[sampler]}" in footer and "=== TRAINING COMPLETE ===" in footer,
                f"{sampler}: training log lacks matching final timestep or completion")
    return metadata, ppo, {
        "training_git_commit": git_commit, "manifest_sha256": official_manifest_hash,
        "metadata_differences": ["sampler"], "ppo_differences": ["run_name"],
        "timesteps": budgets, "seed": metadata["uniform"]["seed"], "sim2sim_dr": metadata["uniform"]["sim2sim_dr"],
    }


def compare_outputs(actor, inputs, expected):
    actual = np.concatenate([actor(torch.from_numpy(row[None])).numpy() for row in inputs])
    require(np.isfinite(actual).all() and np.isfinite(expected).all(), "Nonfinite parity output")
    err = np.abs(actual - expected)
    return actual, {"max_abs": float(err.max()), "mean_abs": float(err.mean())}


def verify_original(run, expected_hash):
    export = run / "exported"
    spec = read_json(export / "onnx_parity.json")
    policy_path = export / "policy.onnx"
    require(spec["sha256"] == expected_hash == digest(policy_path), "Original ONNX SHA-256 mismatch")
    require(spec["passed"] and spec["max_abs_error"] < TOLERANCE and not spec["actor_observation_normalization"],
            "Archived ONNX parity did not pass")
    require(spec["input_shape"] == [1, ACTOR_DIM] and spec["output_shape"] == [1, ACTION_DIM],
            "Archived ONNX shape mismatch")
    n = spec["samples"]
    inputs = np.fromfile(export / "parity_input.f32", dtype="<f4").reshape(n, ACTOR_DIM)
    expected = np.fromfile(export / "parity_expected.f32", dtype="<f4").reshape(n, ACTION_DIM)
    actual, rerun = compare_outputs(OnnxActor(policy_path), inputs, expected)
    require(rerun["max_abs"] < TOLERANCE, "Original ONNX parity rerun failed")
    return inputs, actual, {"sha256": spec["sha256"], "archived_max_abs": spec["max_abs_error"], **rerun}


def deployment(meta, gate1, manifest, destination):
    template = yaml.safe_load(gate1.read_text())
    cfg = yaml.safe_load(gate1.read_text())
    order = tuple(cfg["joint_names"][i] for i in cfg["joint_ids_map"])
    action = cfg["actions"]["JointPositionAction"]
    require(tuple(meta["policy_joint_names"]) == order == tuple(action["joint_names"]) == POLICY_JOINT_NAMES,
            "Gate 1 or training joint order mismatch")
    require((cfg["policy_type"], cfg["obs_schema"]) == ("motion_track", "motion_track_term_major_v1")
            and cfg["step_dt"] == meta["policy_dt"] == 0.02, "Gate 1 actor schema or policy dt mismatch")
    require(meta["last_action_semantics"] == "clipped_action" and action["clip"] is None,
            "Training and Gate 1 action clipping differ")
    cfg.update(default_joint_pos=meta["default_joint_pos"], action_clip=meta["action_clip"])
    action.update(offset=meta["default_joint_pos"], scale=meta["action_scale"])
    require(set(meta["observation_scales"]) <= {name for name, _ in ACTOR_TERMS}, "Unknown training observation scale")
    cfg["observations"] = {
        name: {"scale": meta["observation_scales"].get(name, 1.0), "clip": None, "history_length": 1}
        for name, _ in ACTOR_TERMS
    }
    motor_cfg = yaml.safe_load((ROOT / "policies/v2_baseline_v2_seed42/params/deploy.yaml").read_text())
    for name in ("stiffness", "damping", "velocity_limit", "saturation_effort"):
        require(cfg[name] == motor_cfg[name] and len(cfg[name]) == ACTION_DIM,
                f"Gate 1 {name} differs from the verified V2 motor data")
    # Every effective field should agree with the independently validated Gate 1 configuration.
    require(cfg == template, "Deployment reconstructed from metadata differs from verified Gate 1 YAML")
    destination.write_text(yaml.safe_dump(cfg, sort_keys=False))
    config = DeploymentConfig.load(destination)
    for name, motion in manifest.items():
        peak = motion.validate_action_range(config.default_joint_pos, meta["action_scale"], config.action_clip)
        require(abs(peak - meta["reference_required_action_by_clip"][name]) < 1e-6, f"{name}: action range mismatch")
    return digest(destination)


def make_policy(meta, cfg):
    policy_cfg = cfg["policy"].copy()
    require(policy_cfg.pop("class_name") == "ActorCritic" and not policy_cfg["actor_obs_normalization"],
            "Unsupported actor class or actor observation normalizer")
    require(cfg["obs_groups"] == {"policy": ["policy"], "critic": ["critic"]}, "Unexpected training observation groups")
    require(meta["actor_dim"] == ACTOR_DIM and meta["action_dim"] == ACTION_DIM, "Training actor dimension mismatch")
    obs = {kind: torch.zeros((1, meta[dim]), device="cpu")
           for kind, dim in (("policy", "actor_dim"), ("critic", "critic_dim"))}
    return ActorCritic(obs, cfg["obs_groups"], meta["action_dim"], **policy_cfg).cpu().eval()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--uniform-run", type=Path, default=UNIFORM)
    parser.add_argument("--adaptive-run", type=Path, default=ADAPTIVE)
    parser.add_argument("--gate1-config", type=Path, default=GATE1)
    parser.add_argument("--records", type=Path, default=RECORDS)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    runs = {"uniform": args.uniform_run.resolve(), "adaptive": args.adaptive_run.resolve()}
    output = args.out.resolve()
    require(not any(output.is_relative_to(p) for p in (*runs.values(), args.records.resolve())),
            "Output must be outside the original experiment directories")
    metadata, ppo, audit = compare_conditions(runs, args.records)
    manifest = load_motion_clips(ROOT / metadata["uniform"]["manifest_file"])
    originals = {}
    for sampler, run in runs.items():
        checksum = (args.records / f"{sampler}_policy.sha256").read_text().split()[0]
        originals[sampler] = verify_original(run, checksum)

    exports = output / "exports"
    exports.mkdir(parents=True, exist_ok=False)
    audit["gate1_yaml_sha256"] = digest(args.gate1_config)
    audit["runs"] = {}
    for sampler, run in runs.items():
        dest = exports / sampler
        dest.mkdir()
        inputs, actual, original = originals[sampler]
        meta = metadata[sampler]
        report = {"source": str(run), "original_onnx": original, "checkpoints": {}}
        report["deploy_sha256"] = deployment(meta, args.gate1_config, manifest, dest / "deploy.yaml")
        policy = make_policy(meta, ppo[sampler])
        for checkpoint in CHECKPOINTS:
            source = run / f"model_{checkpoint}.pt"
            payload = torch.load(source, map_location="cpu", weights_only=True)
            require(payload["iter"] == checkpoint, f"{source}: checkpoint iteration mismatch")
            policy.load_state_dict(payload["model_state_dict"], strict=True)
            del payload
            export = export_actor(policy, dest / f"model_{checkpoint}")
            parity = read_json(export.parent / "onnx_parity.json")
            require(parity["max_abs_error"] < TOLERANCE, f"{source}: CPU export parity failed")
            row = {"checkpoint_sha256": digest(source), "onnx_sha256": digest(export), "parity_max_abs": parity["max_abs_error"]}
            report["checkpoints"][str(checkpoint)] = row
            if checkpoint == CHECKPOINTS[-1]:
                _, final = compare_outputs(OnnxActor(export), inputs, actual)
                require(final["max_abs"] < TOLERANCE, f"{source}: differs from original final ONNX")
                row["versus_original_final"] = final
            print(f"{sampler} {checkpoint}: validated and exported", flush=True)
        audit["runs"][sampler] = report
    (output / "contract_audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
