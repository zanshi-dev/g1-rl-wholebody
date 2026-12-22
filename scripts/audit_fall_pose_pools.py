#!/usr/bin/env python3
"""Independently validate frozen recovery pose pools."""

import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from collect_fall_poses import (
    Collector,
    POLICY_JOINT_NAMES,
    TARGET_GRAVITY,
    POSTURES,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/fall_poses"

EXPECTED = {
    "train": {
        "count": 1000,
        "seed": 42,
        "sha256": (
            "750c16f3ba3fb23e3ef462d7786a30fc10"
            "bc6abe40a03152fa31d35387a3d42d"
        ),
    },
    "test": {
        "count": 400,
        "seed": 9001,
        "sha256": (
            "f993af91a35d621f43077935f9a389e6"
            "031ab313ff73eb76f639965629d8ff09"
        ),
    },
}

COLLECTOR_SHA = (
    "91b42e2c6a2fd6704579dc79a7b1315cb"
    "65a98e60839083cee885b9ac818a76f"
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def gravity_from_quat(quats):
    result = []

    for q in quats:
        mat = np.empty(9)
        mj.mju_quat2Mat(mat, q)

        result.append(
            mat.reshape(3, 3).T
            @ np.array([0., 0., -1.])
        )

    return np.stack(result)


def load_pool(split, collector):
    expected = EXPECTED[split]
    n = expected["count"]

    path = DATA / f"{split}_pool_v1.npz"
    audit = json.loads(
        path.with_suffix(".audit.json").read_text()
    )

    assert digest(path) == expected["sha256"]
    assert audit["pool_sha256"] == expected["sha256"]
    assert audit["collector_sha256"] == COLLECTOR_SHA
    assert audit["status"] == "PASS"
    assert audit["seed"] == expected["seed"]
    assert audit["total_accepted"] == n
    assert audit["policy_joint_names"] == list(
        POLICY_JOINT_NAMES
    )

    for name, sha in audit["asset_hashes"].items():
        assert digest(ROOT / name) == sha

    with np.load(path, allow_pickle=False) as f:
        d = {key: f[key].copy() for key in f.files}

    shapes = {
        "root_pos": (n, 3),
        "root_quat_wxyz": (n, 4),
        "joint_pos": (n, 29),
        "posture_id": (n,),
        "projected_gravity": (n, 3),
        "settle_time_s": (n,),
        "penetration_m": (n,),
    }

    for key, shape in shapes.items():
        assert d[key].shape == shape, key
        assert np.isfinite(d[key]).all(), key

    ids = d["posture_id"]

    assert np.issubdtype(ids.dtype, np.integer)
    assert np.all((ids >= 0) & (ids < 4))
    assert np.all(
        np.bincount(ids, minlength=4) == n // 4
    )

    q = d["joint_pos"]
    quat = d["root_quat_wxyz"]

    assert np.all(q >= collector.lower)
    assert np.all(q <= collector.upper)
    assert np.all(d["root_pos"][:, 2] > 0)

    norm_error = np.max(
        np.abs(np.linalg.norm(quat, axis=1) - 1.)
    )

    assert norm_error <= 1e-6

    gravity = gravity_from_quat(quat)

    gravity_error = np.max(np.abs(
        gravity - d["projected_gravity"]
    ))

    assert gravity_error <= 1e-6

    dots = np.sum(
        gravity * TARGET_GRAVITY[ids],
        axis=1,
    )

    assert np.all(dots >= 0.85)
    assert np.all(d["penetration_m"] >= 0)
    assert np.all(d["penetration_m"] <= 0.005)
    assert np.all(d["settle_time_s"] >= 0.5)
    assert np.all(d["settle_time_s"] <= 8.0 + 1e-9)

    print(f"\n=== {split.upper()} STATIC ===")
    print("Count:", n)
    print("Quaternion norm error:", norm_error)
    print("Gravity reconstruction error:", gravity_error)
    print("Minimum gravity dot:", dots.min())
    print("Hard limit violations: 0")

    diversity = {}

    for pid, name in enumerate(POSTURES):
        mask = ids == pid
        a = q[mask]
        std = a.std(axis=0)

        i, j = np.triu_indices(len(a), k=1)

        rms = np.sqrt(
            np.mean((a[i] - a[j]) ** 2, axis=1)
        )

        centered = a - a.mean(axis=0)
        sv = np.linalg.svd(
            centered, compute_uv=False
        )

        energy = sv ** 2
        ratio = energy / energy.sum()

        effective_rank = np.exp(
            -np.sum(
                ratio * np.log(
                    np.maximum(ratio, 1e-30)
                )
            )
        )

        diversity[name] = {
            "mean_joint_std_rad": float(std.mean()),
            "joints_std_gt_005": int((std > .05).sum()),
            "pairwise_joint_rms_median": float(
                np.median(rms)
            ),
            "pairwise_joint_rms_min": float(rms.min()),
            "effective_rank": float(effective_rank),
        }

        print(name, diversity[name])

    return d, {
        "count": n,
        "seed": expected["seed"],
        "sha256": expected["sha256"],
        "quaternion_norm_error": float(norm_error),
        "gravity_reconstruction_error": float(
            gravity_error
        ),
        "minimum_gravity_dot": float(dots.min()),
        "hard_limit_violations": 0,
        "diversity": diversity,
    }


def duplicate_pairs(a, b, same_pool=False):
    pairs = []

    for i in range(len(a["joint_pos"])):
        dq = np.max(np.abs(
            b["joint_pos"] - a["joint_pos"][i]
        ), axis=1)

        dg = np.linalg.norm(
            b["projected_gravity"]
            - a["projected_gravity"][i],
            axis=1,
        )

        dz = np.abs(
            b["root_pos"][:, 2]
            - a["root_pos"][i, 2]
        )

        mask = (
            (dq < 0.02)
            & (dg < 0.02)
            & (dz < 0.005)
        )

        if same_pool:
            mask[:i + 1] = False

        for j in np.flatnonzero(mask):
            pairs.append([int(i), int(j)])

    return pairs


def main():
    assert digest(
        ROOT / "scripts/collect_fall_poses.py"
    ) == COLLECTOR_SHA

    collector = Collector()

    train, train_report = load_pool(
        "train", collector
    )

    test, test_report = load_pool(
        "test", collector
    )

    duplicates = {
        "within_train": duplicate_pairs(
            train, train, True
        ),
        "within_test": duplicate_pairs(
            test, test, True
        ),
        "train_test": duplicate_pairs(
            train, test
        ),
    }

    counts = {
        k: len(v) for k, v in duplicates.items()
    }

    print("\n=== YAW-INVARIANT DUPLICATES ===")

    for key, count in counts.items():
        print(key, count)

    passed = not any(counts.values())

    report = {
        "schema_version": 1,
        "status": "PASS" if passed else "BLOCKED",
        "scope": "static_pool_validation",
        "collector_sha256": COLLECTOR_SHA,
        "train": train_report,
        "test": test_report,
        "duplicate_thresholds": {
            "joint_max_abs_rad": 0.02,
            "gravity_l2": 0.02,
            "pelvis_height_m": 0.005,
        },
        "duplicate_counts": counts,
        "duplicate_pairs": duplicates,
    }

    out = DATA / "pose_pool_static_audit.json"

    out.write_text(
        json.dumps(report, indent=2) + "\n"
    )

    print("\nStatus:", report["status"])
    print("Report:", out)

    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
