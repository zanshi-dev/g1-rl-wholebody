#!/usr/bin/env python3
"""Run the paired Phase 1B MuJoCo checkpoint evaluation and write trial/summary CSV."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import dataclass
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from eval_motion_mujoco import MujocoMotion, DeploymentConfig, OnnxActor, evaluate, load_motion_clips
from export_ablation_checkpoints import CHECKPOINTS, OUTPUT, ROOT, digest, require

SEED = 42
NUDGES = {"nominal": (1, 0.0, 0.0), "perturbed": (5, 0.02, 0.10)}
METRICS = (
    "completed", "completion_ratio", "world_mpkpe_mean_mm", "mpkpe_mean_mm", "anchor_pos_mean_mm",
    "anchor_pos_max_mm", "body_ang_vel_rmse_rads", "torque_rate_rms_nms", "peak_torque_util",
    "all_torque_sat_ratio", "foot_slip_mps", "verified_alternating_switches",
    "synchronous_complete_hops", "double_flight_ratio", "reference_contact_agreement",
    "contact_physics_steps",
)


@dataclass(frozen=True)
class Job:
    output: Path
    sampler: str
    checkpoint: int
    clip: str
    source: Path
    onnx_sha256: str
    deploy_sha256: str


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def run_clip(job):
    torch.set_num_threads(1)
    exported = job.output / "exports" / job.sampler
    config_path = exported / "deploy.yaml"
    onnx_path = exported / f"model_{job.checkpoint}/policy.onnx"
    require(digest(config_path) == job.deploy_sha256 and digest(onnx_path) == job.onnx_sha256,
            f"Audit digest mismatch for {job.sampler} {job.checkpoint}")
    config = DeploymentConfig.load(config_path)
    actor = OnnxActor(onnx_path)
    engine = MujocoMotion(config)
    motion = next(iter(load_motion_clips(job.source).values()))
    trial_dir = job.output / "trials" / job.sampler / str(job.checkpoint) / job.clip
    trial_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for condition, (count, pos_noise, yaw_noise) in NUDGES.items():
        args = SimpleNamespace(num_trials=1, init_pos_noise=pos_noise, init_yaw_noise=yaw_noise)
        rng = np.random.default_rng(SEED)
        for trial in range(count):
            path = trial_dir / f"{condition}_{trial}.json"
            identity = {
                "sampler": job.sampler, "checkpoint": job.checkpoint, "clip_id": job.clip,
                "condition": condition, "trial": trial, "perturbation_seed": SEED,
                "policy_sha256": job.onnx_sha256, "deploy_sha256": job.deploy_sha256,
            }
            engine.set_reference(motion)
            result = evaluate(engine, config, motion, actor, args, rng=rng)
            result.update(engine.hardware.summarize())
            result.update(engine.audit.summarize())
            write_json(path, {**identity, **result})
            offsets = result["trials"][0]
            rows.append({**identity, "termination_reason": result["termination_reason"],
                         "frames_survived": result["frames_survived"],
                         "reference_frames": result["total_frames"],
                         **dict(zip(("init_dx_m", "init_dy_m", "init_dz_m"), offsets["init_pos_delta_m"])),
                         "init_yaw_rad": offsets["init_yaw_delta_rad"],
                         **{name: result[name] for name in METRICS}})
    return rows


def csv_write(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    groups = {}
    for row in rows:
        for clip in (row["clip_id"], "ALL"):
            key = (row["sampler"], row["checkpoint"], clip, row["condition"])
            groups.setdefault(key, []).append(row)
    return [
        {"sampler": sampler, "checkpoint": checkpoint, "clip_id": clip, "condition": condition,
         "trials": len(trials), "completed_trials": sum(row["completed"] for row in trials),
         **{name: float(np.mean([row[name] for row in trials])) for name in METRICS}}
        for (sampler, checkpoint, clip, condition), trials in sorted(groups.items())
    ]


def verify_pairing(rows):
    offsets = {}
    for row in rows:
        key = (row["condition"], row["trial"])
        delta = tuple(row[k] for k in ("init_dx_m", "init_dy_m", "init_dz_m", "init_yaw_rad"))
        require(offsets.setdefault(key, delta) == delta, f"Perturbations differ in paired trial {key}")
    require(len({offsets["perturbed", i] for i in range(5)}) == 5, "Perturbed trials must be distinct")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--manifest", type=Path, default=ROOT / "motion/processed/phase1b_suite/motion_manifest.json")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)
    require(args.workers > 0, "workers must be positive")
    contract = json.loads((args.out / "contract_audit.json").read_text())
    require(digest(args.manifest) == contract["manifest_sha256"], "Evaluation manifest differs from training")
    rows = json.loads(args.manifest.read_text())["clips"]
    require(len(rows) == 5, "Ablation requires the five frozen clips")
    for row in rows:
        require(digest(args.manifest.parent / row["file"]) == row["sha256"], f"{row['clip_id']}: frozen hash mismatch")
    jobs = [
        Job(args.out, sampler, checkpoint, row["clip_id"], args.manifest.parent / row["file"],
            run["checkpoints"][str(checkpoint)]["onnx_sha256"], run["deploy_sha256"])
        for sampler, run in contract["runs"].items() for checkpoint in CHECKPOINTS for row in rows
    ]
    trials = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for batch in pool.map(run_clip, jobs):
            trials.extend(batch)
    require(len(trials) == 300, "Expected 300 completed evaluation runs")
    verify_pairing(trials)
    csv_write(args.out / "trials.csv", trials)
    csv_write(args.out / "checkpoint_summary.csv", summarize(trials))
    print("300 independent MuJoCo runs; paired offsets verified; wrote trials.csv and checkpoint_summary.csv")


if __name__ == "__main__":
    main()
