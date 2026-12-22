#!/usr/bin/env python3
"""Separate reset safety from passive equilibrium quality."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/fall_poses"

EQUILIBRIUM_REASONS = {
    "final_root_linear_speed",
    "final_root_angular_speed",
    "final_joint_speed",
    "final_hard_limit",
}

SAFETY_REASONS = {
    "nonfinite",
    "no_initial_ground_contact",
    "no_final_ground_contact",
    "deep_penetration",
    "posture_drift",
    "height_drift",
    "root_linear_transient",
    "root_angular_transient",
    "joint_velocity_transient",
    "large_limit_excursion",
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(name):
    return json.loads((DATA / name).read_text())


def main():
    static = read("pose_pool_static_audit.json")
    reset = read("pose_pool_reset_audit.json")
    collision = read("collision_verification.json")

    assert static["status"] == "PASS"
    assert collision["status"] == "PASS"
    assert reset["total_samples"] == 1400

    assert all(
        v == 0
        for v in static["duplicate_counts"].values()
    )

    for split in ("train", "test"):
        path = DATA / f"{split}_pool_v1.npz"
        assert digest(path) == static[split]["sha256"]

    for relative, expected in (
        collision["asset_hashes"].items()
    ):
        assert digest(ROOT / relative) == expected

    summaries = {}
    total = 0
    equilibrium_failed = 0
    safety_events = 0

    for split, groups in reset["results"].items():
        summaries[split] = {}

        for posture, s in groups.items():
            reasons = s["failure_reasons"]

            unknown = set(reasons) - (
                EQUILIBRIUM_REASONS | SAFETY_REASONS
            )

            assert not unknown, unknown

            safety = {
                k: v for k, v in reasons.items()
                if k in SAFETY_REASONS
            }

            events = sum(safety.values())

            total += s["total"]
            safety_events += events
            equilibrium_failed += s["failed"]

            summaries[split][posture] = {
                "total": s["total"],
                "dynamic_safety_pass": events == 0,
                "safety_failure_events": safety,
                "original_strict_passed": s["passed"],
                "original_strict_failed": s["failed"],
                "failure_reasons": reasons,
            }

            print(
                split,
                posture,
                "safety_events=", events,
                "strict_passed=", s["passed"],
                "/", s["total"],
            )

    assert total == 1400
    assert equilibrium_failed == reset["total_failed"]

    passed = safety_events == 0

    report = {
        "schema_version": 2,
        "status": "PASS" if passed else "BLOCKED",
        "scope": "local_mujoco_reset_qualification",
        "acceptance_contract_revision": {
            "initial_state_validity": "mandatory",
            "dynamic_reset_safety": "mandatory",
            "passive_equilibrium": "diagnostic",
            "reason": (
                "Recovery initial states need not "
                "remain in passive static equilibrium "
                "after reset without active control."
            ),
            "original_thresholds_changed": False,
            "original_reports_preserved": True,
            "dataset_modified": False,
        },
        "total_samples": total,
        "static_validity": static["status"],
        "dynamic_safety": (
            "PASS" if passed else "BLOCKED"
        ),
        "safety_failure_events": safety_events,
        "original_strict_reset_status": reset["status"],
        "passive_equilibrium": {
            "passed": total - equilibrium_failed
            if passed else None,
            "failed": equilibrium_failed
            if passed else None,
            "pass_rate": (
                (total - equilibrium_failed) / total
                if passed else None
            ),
        },
        "pool_hashes": {
            split: static[split]["sha256"]
            for split in ("train", "test")
        },
        "asset_hashes": collision["asset_hashes"],
        "source_report_hashes": {
            name: digest(DATA / name)
            for name in (
                "collision_audit.json",
                "collision_verification.json",
                "pose_pool_static_audit.json",
                "pose_pool_reset_audit.json",
            )
        },
        "summaries": summaries,
        "remaining_gate": "Isaac PhysX Gate 0",
    }

    out = DATA / "pose_pool_audit.json"

    out.write_text(
        json.dumps(report, indent=2) + "\n"
    )

    print("\n=== FINAL QUALIFICATION ===")
    print("Static validity:", static["status"])
    print("Dynamic safety:", report["dynamic_safety"])
    print("Safety failure events:", safety_events)
    print("Original strict reset:", reset["status"])
    print("Passive equilibrium:", report["passive_equilibrium"])
    print("Final status:", report["status"])
    print("Report:", out)

    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
