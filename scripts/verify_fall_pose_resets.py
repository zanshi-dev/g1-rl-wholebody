#!/usr/bin/env python3
"""Replay frozen fall poses from zero generalized velocity."""

import json
import time
from collections import Counter
from pathlib import Path

import mujoco as mj
import numpy as np

from collect_fall_poses import (
    Collector,
    TARGET_GRAVITY,
    POSTURES,
)

from audit_fall_pose_pools import load_pool

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/fall_poses"

STEPS = 500


def replay(collector, pool, index):
    m = collector.model
    d = collector.data

    mj.mj_resetData(m, d)

    d.qpos[:3] = pool["root_pos"][index]
    d.qpos[3:7] = pool["root_quat_wxyz"][index]
    d.qpos[collector.qadr] = pool["joint_pos"][index]

    d.qvel[:] = 0.
    d.ctrl[:] = 0.
    d.qfrc_applied[:] = 0.
    d.xfrc_applied[:] = 0.

    pid = int(pool["posture_id"][index])
    target = TARGET_GRAVITY[pid]

    initial_z = float(d.qpos[2])

    mj.mj_forward(m, d)

    penetration, contacts, _ = (
        collector.contact_metrics()
    )

    initial_penetration = penetration
    peak_penetration = penetration
    peak_lin = 0.
    peak_ang = 0.
    peak_joint = 0.
    peak_limit_error = 0.
    peak_height_change = 0.
    min_dot = float(
        collector.projected_gravity() @ target
    )

    initial_contacts = contacts

    for _ in range(STEPS):
        mj.mj_step(m, d)

        if not (
            np.isfinite(d.qpos).all()
            and np.isfinite(d.qvel).all()
        ):
            return {"failures": ["nonfinite"]}

        mj.mj_forward(m, d)

        penetration, contacts, _ = (
            collector.contact_metrics()
        )

        peak_penetration = max(
            peak_penetration, penetration
        )

        peak_lin = max(
            peak_lin,
            float(np.linalg.norm(d.qvel[:3])),
        )

        peak_ang = max(
            peak_ang,
            float(np.linalg.norm(d.qvel[3:6])),
        )

        peak_joint = max(
            peak_joint,
            float(np.max(np.abs(
                d.qvel[collector.vadr]
            ))),
        )

        q = d.qpos[collector.qadr]

        peak_limit_error = max(
            peak_limit_error,
            float(np.max(collector.lower - q)),
            float(np.max(q - collector.upper)),
        )

        peak_height_change = max(
            peak_height_change,
            abs(float(d.qpos[2]) - initial_z),
        )

        dot = float(
            collector.projected_gravity() @ target
        )

        min_dot = min(min_dot, dot)

    final_lin = float(
        np.linalg.norm(d.qvel[:3])
    )

    final_ang = float(
        np.linalg.norm(d.qvel[3:6])
    )

    final_joint = float(
        np.max(np.abs(d.qvel[collector.vadr]))
    )

    final_q = d.qpos[collector.qadr]

    final_limit_error = max(
        0.,
        float(np.max(collector.lower - final_q)),
        float(np.max(final_q - collector.upper)),
    )

    failures = []

    if initial_contacts == 0:
        failures.append("no_initial_ground_contact")

    if contacts == 0:
        failures.append("no_final_ground_contact")

    if peak_penetration > 0.005:
        failures.append("deep_penetration")

    if min_dot < 0.85:
        failures.append("posture_drift")

    if peak_height_change > 0.03:
        failures.append("height_drift")

    if peak_lin > 0.30:
        failures.append("root_linear_transient")

    if peak_ang > 1.0:
        failures.append("root_angular_transient")

    if peak_joint > 2.0:
        failures.append("joint_velocity_transient")

    if final_lin > 0.05:
        failures.append("final_root_linear_speed")

    if final_ang > 0.10:
        failures.append("final_root_angular_speed")

    if final_joint > 0.10:
        failures.append("final_joint_speed")

    if peak_limit_error > 0.005:
        failures.append("large_limit_excursion")

    if final_limit_error > 0:
        failures.append("final_hard_limit")

    return {
        "failures": failures,
        "initial_penetration_m": initial_penetration,
        "peak_penetration_m": peak_penetration,
        "peak_root_lin_speed": peak_lin,
        "peak_root_ang_speed": peak_ang,
        "peak_joint_speed": peak_joint,
        "peak_height_change_m": peak_height_change,
        "peak_limit_error_rad": peak_limit_error,
        "final_limit_error_rad": final_limit_error,
        "minimum_gravity_dot": min_dot,
        "final_root_lin_speed": final_lin,
        "final_root_ang_speed": final_ang,
        "final_joint_speed": final_joint,
    }


def main():
    static = json.loads(
        (DATA / "pose_pool_static_audit.json")
        .read_text()
    )

    assert static["status"] == "PASS"

    collector = Collector()

    results = {}
    total_failed = 0

    start = time.monotonic()

    for split in ("train", "test"):
        pool, _ = load_pool(split, collector)

        groups = {
            name: [] for name in POSTURES
        }

        for i in range(len(pool["posture_id"])):
            result = replay(collector, pool, i)
            result["index"] = i

            name = POSTURES[
                int(pool["posture_id"][i])
            ]

            groups[name].append(result)

            if (i + 1) % 100 == 0:
                print(
                    split,
                    i + 1,
                    "/",
                    len(pool["posture_id"]),
                    flush=True,
                )

        results[split] = {}

        for name, records in groups.items():
            failed = [
                r for r in records
                if r["failures"]
            ]

            total_failed += len(failed)

            reasons = Counter(
                reason
                for r in failed
                for reason in r["failures"]
            )

            metrics = {}

            for key in records[0]:
                if key in ("index", "failures"):
                    continue

                values = [
                    r[key] for r in records
                    if key in r
                ]

                if values:
                    metrics[key] = {
                        "min": float(min(values)),
                        "mean": float(np.mean(values)),
                        "max": float(max(values)),
                    }

            summary = {
                "total": len(records),
                "passed": len(records) - len(failed),
                "failed": len(failed),
                "failure_reasons": dict(reasons),
                "failed_indices": [
                    r["index"] for r in failed
                ],
                "metrics": metrics,
            }

            results[split][name] = summary

            print(
                "\nRESET SUMMARY",
                split, name,
                json.dumps(summary),
                flush=True,
            )

    report = {
        "schema_version": 1,
        "status": (
            "PASS" if total_failed == 0
            else "BLOCKED"
        ),
        "physics_dt": 0.002,
        "replay_duration_s": 1.0,
        "initial_velocity": "zero",
        "total_samples": 1400,
        "total_failed": total_failed,
        "elapsed_wall_s": time.monotonic() - start,
        "results": results,
    }

    out = DATA / "pose_pool_reset_audit.json"

    out.write_text(
        json.dumps(report, indent=2) + "\n"
    )

    print("\n=== RESET AUDIT FINAL ===")
    print("Status:", report["status"])
    print("Failed:", total_failed, "/ 1400")
    print("Wall seconds:", report["elapsed_wall_s"])
    print("Report:", out)

    return 0 if total_failed == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
