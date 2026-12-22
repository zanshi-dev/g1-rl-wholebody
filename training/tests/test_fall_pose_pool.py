"""Regression tests for Phase 2 recovery pose assets."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/fall_poses"

sys.path.insert(0, str(ROOT / "scripts"))

from audit_fall_pose_pools import (
    EXPECTED,
    COLLECTOR_SHA,
    gravity_from_quat,
    duplicate_pairs,
    load_pool,
)

from collect_fall_poses import (
    Collector,
    POLICY_JOINT_NAMES,
    TARGET_GRAVITY,
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_report(name):
    return json.loads((DATA / name).read_text())


@pytest.fixture(scope="module")
def collector():
    return Collector()


@pytest.fixture(scope="module")
def pools(collector):
    return {
        split: load_pool(split, collector)[0]
        for split in ("train", "test")
    }


@pytest.mark.parametrize("split", ["train", "test"])
def test_pool_integrity(split):
    path = DATA / f"{split}_pool_v1.npz"

    assert digest(path) == EXPECTED[split]["sha256"]


@pytest.mark.parametrize("split", ["train", "test"])
def test_pool_shapes_and_finite(split, pools):
    d = pools[split]
    n = EXPECTED[split]["count"]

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
        assert d[key].shape == shape
        assert np.isfinite(d[key]).all()


@pytest.mark.parametrize("split", ["train", "test"])
def test_posture_balance(split, pools):
    ids = pools[split]["posture_id"]

    assert np.issubdtype(ids.dtype, np.integer)
    assert np.all((ids >= 0) & (ids < 4))

    assert np.all(
        np.bincount(ids, minlength=4)
        == EXPECTED[split]["count"] // 4
    )


@pytest.mark.parametrize("split", ["train", "test"])
def test_hard_joint_limits(split, pools, collector):
    q = pools[split]["joint_pos"]

    assert np.all(q >= collector.lower)
    assert np.all(q <= collector.upper)


@pytest.mark.parametrize("split", ["train", "test"])
def test_quaternion_and_gravity(split, pools):
    d = pools[split]
    quat = d["root_quat_wxyz"]

    assert np.max(np.abs(
        np.linalg.norm(quat, axis=1) - 1.
    )) <= 1e-6

    gravity = gravity_from_quat(quat)

    np.testing.assert_allclose(
        gravity,
        d["projected_gravity"],
        atol=1e-6,
        rtol=0.,
    )

    dots = np.sum(
        gravity * TARGET_GRAVITY[d["posture_id"]],
        axis=1,
    )

    assert np.all(dots >= 0.85)


@pytest.mark.parametrize("split", ["train", "test"])
def test_penetration_and_settle_time(split, pools):
    d = pools[split]

    assert np.all(d["penetration_m"] >= 0.)
    assert np.all(d["penetration_m"] <= 0.005)
    assert np.all(d["settle_time_s"] >= 0.5)
    assert np.all(d["settle_time_s"] <= 8.0 + 1e-9)


@pytest.mark.parametrize("split", ["train", "test"])
def test_no_internal_duplicates(split, pools):
    assert duplicate_pairs(
        pools[split],
        pools[split],
        same_pool=True,
    ) == []


def test_no_cross_split_duplicates(pools):
    assert duplicate_pairs(
        pools["train"],
        pools["test"],
    ) == []


def test_joint_order_and_seeds():
    for split in ("train", "test"):
        report = read_report(
            f"{split}_pool_v1.audit.json"
        )

        assert report["policy_joint_names"] == list(
            POLICY_JOINT_NAMES
        )

        assert report["seed"] == EXPECTED[split]["seed"]
        assert report["collector_sha256"] == COLLECTOR_SHA

    assert EXPECTED["train"]["seed"] != EXPECTED["test"]["seed"]


def test_frozen_collector():
    assert digest(
        ROOT / "scripts/collect_fall_poses.py"
    ) == COLLECTOR_SHA


def test_frozen_v1_assets():
    expected = {
        "assets/urdf_local/g1_29dof.urdf": (
            "e1dc89366bf96aa33ba4ef211884f6d813"
            "20ddd2ac6f8b1ad82986e64008be31"
        ),
        "assets/g1/g1_29dof.xml": (
            "423e28bd718b19f7a65cda539b6f794dd"
            "bb268b4b9bdbd85f4bd982b30729617"
        ),
    }

    for name, sha in expected.items():
        assert digest(ROOT / name) == sha


def test_recovery_collision_evidence():
    audit = read_report("collision_audit.json")
    verification = read_report(
        "collision_verification.json"
    )

    assert audit["status"] == "PRECHECK_PASS"
    assert not audit["blockers"]
    assert verification["status"] == "PASS"

    for side in ("left", "right"):
        coverage = audit["hand_coverage"][side]

        assert coverage["urdf_collision"]
        assert coverage["mujoco_collision"]

    for name, sha in verification["asset_hashes"].items():
        assert digest(ROOT / name) == sha


def test_final_qualification():
    report = read_report("pose_pool_audit.json")

    assert report["status"] == "PASS"
    assert report["static_validity"] == "PASS"
    assert report["dynamic_safety"] == "PASS"
    assert report["total_samples"] == 1400
    assert report["safety_failure_events"] == 0

    for split, sha in report["pool_hashes"].items():
        assert digest(
            DATA / f"{split}_pool_v1.npz"
        ) == sha

    for name, sha in report["source_report_hashes"].items():
        assert digest(DATA / name) == sha


def test_passive_equilibrium_evidence_preserved():
    original = read_report(
        "pose_pool_reset_audit.json"
    )

    final = read_report("pose_pool_audit.json")

    assert original["status"] == "BLOCKED"
    assert original["total_failed"] == 284

    assert final["original_strict_reset_status"] == "BLOCKED"

    equilibrium = final["passive_equilibrium"]

    assert equilibrium["passed"] == 1116
    assert equilibrium["failed"] == 284

    assert equilibrium["pass_rate"] == pytest.approx(
        1116 / 1400
    )

    revision = final["acceptance_contract_revision"]

    assert revision["initial_state_validity"] == "mandatory"
    assert revision["dynamic_reset_safety"] == "mandatory"
    assert revision["passive_equilibrium"] == "diagnostic"

    assert revision["original_reports_preserved"]
    assert not revision["dataset_modified"]
    assert not revision["original_thresholds_changed"]
