#!/usr/bin/env python3
"""Collect passive settled G1 fall poses in MuJoCo."""

import argparse
import hashlib
import json
import sys
import time
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))

from g1_locomotion.contracts import (
    POLICY_JOINT_NAMES,
    POLICY_MIRROR_PERM,
    POLICY_MIRROR_SIGN,
)

SCENE = ROOT / "assets/g1/scene_29dof_recovery.xml"
URDF = ROOT / "assets/urdf_local/g1_29dof_recovery.urdf"
DATA = ROOT / "data/fall_poses"

POSTURES = ("supine", "prone", "left", "right")

TARGET_GRAVITY = np.array([
    [-1., 0., 0.],
    [1., 0., 0.],
    [0., 1., 0.],
    [0., -1., 0.],
])

DT = 0.002
SETTLE_STEPS = 250
MAX_STEPS = 4000

LIN_VEL_MAX = 0.05
ANG_VEL_MAX = 0.10
JOINT_VEL_MAX = 0.10
GRAVITY_DOT_MIN = 0.85
PENETRATION_MAX = 0.005

JOINT_DAMPING = 0.5
DROP_CLEARANCE = (0.08, 0.20)
SIDE_DROP_CLEARANCE = (0.02, 0.06)
JOINT_NOISE_RAD = 0.20
WAIST_NOISE_RAD = 0.08


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def axis_quat(axis, angle):
    q = np.empty(4)
    mj.mju_axisAngle2Quat(
        q, np.asarray(axis, dtype=float), angle
    )
    return q


def quat_mul(a, b):
    q = np.empty(4)
    mj.mju_mulQuat(q, a, b)
    return q


def canonical_quat(q):
    q = q.copy()
    q /= np.linalg.norm(q)

    if q[np.argmax(np.abs(q))] < 0:
        q *= -1

    return q


def initial_quat(rng, posture):
    rotations = (
        ([0, 1, 0], -np.pi / 2),
        ([0, 1, 0], np.pi / 2),
        ([1, 0, 0], -np.pi / 2),
        ([1, 0, 0], np.pi / 2),
    )

    # Derive orientation directly from target gravity,
    # avoiding Euler-angle sign ambiguity.
    target = TARGET_GRAVITY[posture]
    world_down = np.array([0., 0., -1.])

    axis = np.cross(target, world_down)
    axis /= np.linalg.norm(axis)

    q = axis_quat(axis, np.pi / 2)

    tilt_axis = rng.normal(size=3)
    tilt_axis /= np.linalg.norm(tilt_axis)

    tilt = axis_quat(
        tilt_axis,
        rng.uniform(-0.25, 0.25),
    )

    yaw = axis_quat(
        [0, 0, 1],
        rng.uniform(-np.pi, np.pi),
    )

    return canonical_quat(
        quat_mul(yaw, quat_mul(q, tilt))
    )


class Collector:
    def __init__(self):
        self.model = m = mj.MjModel.from_xml_path(
            str(SCENE)
        )
        self.data = d = mj.MjData(m)

        assert (m.nq, m.nv, m.nu) == (36, 35, 29)
        assert abs(m.opt.timestep - DT) < 1e-12

        self.floor = mj.mj_name2id(
            m, mj.mjtObj.mjOBJ_GEOM, "floor"
        )

        self.pelvis = mj.mj_name2id(
            m, mj.mjtObj.mjOBJ_BODY, "pelvis"
        )

        assert self.floor >= 0
        assert self.pelvis >= 0

        root_jid = int(m.body_jntadr[self.pelvis])

        assert m.jnt_type[root_jid] == (
            mj.mjtJoint.mjJNT_FREE
        )
        assert m.jnt_qposadr[root_jid] == 0
        assert m.jnt_dofadr[root_jid] == 0

        self.jids = np.array([
            mj.mj_name2id(
                m, mj.mjtObj.mjOBJ_JOINT, name
            )
            for name in POLICY_JOINT_NAMES
        ])

        assert np.all(self.jids >= 0)
        assert len(set(self.jids)) == 29

        self.qadr = m.jnt_qposadr[self.jids]
        self.vadr = m.jnt_dofadr[self.jids]

        assert np.all(m.jnt_limited[self.jids])

        urdf_joints = {
            j.get("name"): j
            for j in ET.parse(URDF).findall("joint")
        }

        urdf_limits = np.array([
            [
                float(urdf_joints[name].find("limit").get("lower")),
                float(urdf_joints[name].find("limit").get("upper")),
            ]
            for name in POLICY_JOINT_NAMES
        ])

        mj_limits = m.jnt_range[self.jids]

        # Require validity in both simulators' hard limits.
        self.lower = np.maximum(
            urdf_limits[:, 0], mj_limits[:, 0]
        )

        self.upper = np.minimum(
            urdf_limits[:, 1], mj_limits[:, 1]
        )

        assert np.all(self.upper > self.lower)

        self.nominal = np.zeros(29)

        for i, name in enumerate(POLICY_JOINT_NAMES):
            if "_hip_pitch_" in name:
                self.nominal[i] = -0.1
            elif "_knee_" in name:
                self.nominal[i] = 0.3
            elif "_ankle_pitch_" in name:
                self.nominal[i] = -0.2
            elif "_shoulder_pitch_" in name:
                self.nominal[i] = 0.3
            elif "_shoulder_roll_" in name:
                self.nominal[i] = (
                    0.25 if name.startswith("left") else -0.25
                )
            elif "_elbow_" in name:
                self.nominal[i] = 0.97

        # No active motor torque or position holding.
        m.opt.disableflags |= int(
            mj.mjtDisableBit.mjDSBL_ACTUATION
        )

        # Passive joint damping only.
        m.dof_damping[self.vadr] = JOINT_DAMPING

        self.active_geoms = [
            gid for gid in range(m.ngeom)
            if m.geom_bodyid[gid] != 0
            and (
                (int(m.geom_contype[gid])
                 & int(m.geom_conaffinity[self.floor]))
                or
                (int(m.geom_conaffinity[gid])
                 & int(m.geom_contype[self.floor]))
            )
        ]

    def sample_joint_pos(self, rng, posture):
        center = self.nominal.copy()

        index = {
            name: i
            for i, name in enumerate(POLICY_JOINT_NAMES)
        }

        def put(name, value):
            center[index[name]] = value

        if posture in (2, 3):
            # Candidate flexed side-lying configuration.
            # It is only an initial proposal, not a
            # directly accepted dataset state.
            for side in ("left", "right"):
                put(f"{side}_hip_pitch_joint", -0.65)
                put(f"{side}_knee_joint", 1.10)
                put(f"{side}_ankle_pitch_joint", -0.35)
                put(f"{side}_shoulder_pitch_joint", 0.65)
                put(f"{side}_elbow_joint", 1.15)

            # Asymmetric leg configuration for support.
            put("right_hip_pitch_joint", -1.0)
            put("right_knee_joint", 1.45)
            put("left_shoulder_roll_joint", 0.35)
            put("right_shoulder_roll_joint", -0.20)

        noise = np.full(29, JOINT_NOISE_RAD)

        for i, name in enumerate(POLICY_JOINT_NAMES):
            if name.startswith("waist_"):
                noise[i] = WAIST_NOISE_RAD

        q = center + rng.uniform(-1., 1., 29) * noise

        if posture == 3:
            q = (
                q[np.asarray(POLICY_MIRROR_PERM)]
                * np.asarray(POLICY_MIRROR_SIGN)
            )

        span = self.upper - self.lower

        return np.clip(
            q,
            self.lower + 0.02 * span,
            self.upper - 0.02 * span,
        )

    def projected_gravity(self):
        rotation = self.data.xmat[
            self.pelvis
        ].reshape(3, 3)

        return rotation.T @ np.array([0., 0., -1.])

    def lowest_collision_z(self):
        m, d = self.model, self.data

        minimum = np.inf

        for gid in self.active_geoms:
            kind = m.geom_type[gid]
            pos = d.geom_xpos[gid]
            rot = d.geom_xmat[gid].reshape(3, 3)

            if kind == mj.mjtGeom.mjGEOM_MESH:
                mid = int(m.geom_dataid[gid])
                start = int(m.mesh_vertadr[mid])
                count = int(m.mesh_vertnum[mid])

                vertices = m.mesh_vert[
                    start:start + count
                ]

                low = float(
                    np.min(vertices @ rot[2, :])
                    + pos[2]
                )

            elif kind == mj.mjtGeom.mjGEOM_SPHERE:
                low = pos[2] - m.geom_size[gid, 0]

            elif kind == mj.mjtGeom.mjGEOM_CYLINDER:
                radius, half_length = (
                    m.geom_size[gid, :2]
                )

                axis_z = abs(rot[2, 2])

                low = pos[2] - (
                    half_length * axis_z
                    + radius * np.sqrt(
                        max(0., 1. - axis_z**2)
                    )
                )

            elif kind == mj.mjtGeom.mjGEOM_CAPSULE:
                radius, half_length = (
                    m.geom_size[gid, :2]
                )

                low = pos[2] - (
                    radius
                    + half_length * abs(rot[2, 2])
                )

            elif kind == mj.mjtGeom.mjGEOM_BOX:
                low = pos[2] - (
                    np.abs(rot[2, :])
                    @ m.geom_size[gid]
                )

            else:
                raise ValueError(
                    f"Unsupported collision geom: {kind}"
                )

            minimum = min(minimum, low)

        return float(minimum)

    def reset(self, rng, posture):
        m, d = self.model, self.data

        mj.mj_resetData(m, d)

        d.qpos[:3] = [0., 0., 2.]
        d.qpos[3:7] = initial_quat(rng, posture)

        d.qpos[self.qadr] = self.sample_joint_pos(
            rng, posture
        )

        d.qvel[:] = 0.
        d.ctrl[:] = 0.
        d.qfrc_applied[:] = 0.
        d.xfrc_applied[:] = 0.

        mj.mj_forward(m, d)

        # Check quaternion convention before falling.
        dot = float(
            self.projected_gravity()
            @ TARGET_GRAVITY[posture]
        )

        assert dot > 0.95, (
            "Initial orientation convention error",
            posture, dot,
        )

        floor_z = float(
            d.geom_xpos[self.floor, 2]
        )

        d.qpos[2] += (
            floor_z
            + rng.uniform(*(
                SIDE_DROP_CLEARANCE
                if posture in (2, 3)
                else DROP_CLEARANCE
            ))
            - self.lowest_collision_z()
        )

        mj.mj_forward(m, d)

    def contact_metrics(self):
        m, d = self.model, self.data

        penetration = 0.
        ground_contacts = 0
        support_bodies = set()

        for i in range(d.ncon):
            c = d.contact[i]

            penetration = max(
                penetration, -float(c.dist)
            )

            if self.floor in (c.geom1, c.geom2):
                if c.dist > 0:
                    continue

                other = (
                    c.geom2
                    if c.geom1 == self.floor
                    else c.geom1
                )

                ground_contacts += 1

                bid = int(m.geom_bodyid[other])

                support_bodies.add(
                    mj.mj_id2name(
                        m, mj.mjtObj.mjOBJ_BODY, bid
                    )
                )

        return (
            penetration,
            ground_contacts,
            sorted(support_bodies),
        )

    def attempt(self, rng, posture):
        m, d = self.model, self.data

        self.reset(rng, posture)

        # Reject initially interpenetrating configurations.
        if self.contact_metrics()[0] > PENETRATION_MAX:
            return None, "initial_penetration"

        quiet = 0

        for step in range(MAX_STEPS):
            mj.mj_step(m, d)

            if not (
                np.isfinite(d.qpos).all()
                and np.isfinite(d.qvel).all()
            ):
                return None, "nonfinite"

            lin = float(np.linalg.norm(d.qvel[:3]))
            ang = float(np.linalg.norm(d.qvel[3:6]))

            jvel = float(
                np.max(np.abs(d.qvel[self.vadr]))
            )

            if (
                lin <= LIN_VEL_MAX
                and ang <= ANG_VEL_MAX
                and jvel <= JOINT_VEL_MAX
            ):
                quiet += 1
            else:
                quiet = 0

            if quiet < SETTLE_STEPS:
                continue

            # Synchronize contacts and derived quantities
            # with the final integrated qpos.
            mj.mj_forward(m, d)

            gravity = self.projected_gravity()

            dot = float(
                gravity @ TARGET_GRAVITY[posture]
            )

            if dot < GRAVITY_DOT_MIN:
                return None, "wrong_posture"

            q = d.qpos[self.qadr].copy()

            if (
                np.any(q < self.lower)
                or np.any(q > self.upper)
            ):
                return None, "hard_limit"

            penetration, contacts, support = (
                self.contact_metrics()
            )

            if penetration > PENETRATION_MAX:
                return None, "settled_penetration"

            if contacts == 0:
                return None, "no_ground_contact"

            if d.qpos[2] <= 0:
                return None, "invalid_root_height"

            return {
                "root_pos": d.qpos[:3].copy(),
                "root_quat_wxyz": canonical_quat(
                    d.qpos[3:7]
                ),
                "joint_pos": q,
                "posture_id": posture,
                "projected_gravity": gravity.copy(),
                "gravity_dot": dot,
                "settle_time_s": (step + 1) * DT,
                "penetration_m": penetration,
                "root_lin_speed": lin,
                "root_ang_speed": ang,
                "max_joint_speed": jvel,
                "ground_contacts": contacts,
                "support_bodies": support,
            }, None

        return None, "settle_timeout"


def duplicate(candidate, accepted):
    for old in accepted:
        # Ignore global XY and yaw when comparing
        # physical fallen configurations.
        joint_error = np.max(np.abs(
            candidate["joint_pos"] - old["joint_pos"]
        ))

        gravity_error = np.linalg.norm(
            candidate["projected_gravity"]
            - old["projected_gravity"]
        )

        height_error = abs(
            candidate["root_pos"][2]
            - old["root_pos"][2]
        )

        if (
            joint_error < 0.02
            and gravity_error < 0.02
            and height_error < 0.005
        ):
            return True

    return False


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--per-posture", type=int, required=True)
    parser.add_argument("--max-attempts", type=int, default=300)
    parser.add_argument("--output", type=Path, required=True)

    args = parser.parse_args()

    assert args.per_posture > 0
    assert args.max_attempts >= args.per_posture

    verification = json.loads(
        (DATA / "collision_verification.json").read_text()
    )

    assert verification["status"] == "PASS"

    for relative, expected in (
        verification["asset_hashes"].items()
    ):
        assert digest(ROOT / relative) == expected

    rng = np.random.default_rng(args.seed)

    collector = Collector()

    accepted = []
    summaries = {}

    start = time.monotonic()

    for pid, name in enumerate(POSTURES):
        group = []
        rejected = Counter()
        limit_joints = Counter()
        limit_errors = []
        wrong_final_postures = Counter()
        wrong_gravity_dots = []
        attempts = 0

        while (
            len(group) < args.per_posture
            and attempts < args.max_attempts
        ):
            attempts += 1

            record, reason = collector.attempt(
                rng, pid
            )

            if record is None:
                rejected[reason] += 1

                if reason == "hard_limit":
                    q = collector.data.qpos[
                        collector.qadr
                    ]

                    violation = np.maximum(
                        collector.lower - q,
                        q - collector.upper,
                    )

                    limit_errors.append(
                        float(violation.max())
                    )

                    for i in np.flatnonzero(
                        violation > 0
                    ):
                        limit_joints[
                            POLICY_JOINT_NAMES[i]
                        ] += 1

                elif reason == "wrong_posture":
                    gravity = (
                        collector.projected_gravity()
                    )

                    dots = TARGET_GRAVITY @ gravity
                    best = int(np.argmax(dots))

                    final_name = (
                        POSTURES[best]
                        if dots[best] >= GRAVITY_DOT_MIN
                        else "oblique_or_other"
                    )

                    wrong_final_postures[
                        final_name
                    ] += 1

                    wrong_gravity_dots.append(
                        float(dots[pid])
                    )

                continue

            if duplicate(record, accepted):
                rejected["near_duplicate"] += 1
                continue

            group.append(record)
            accepted.append(record)

            print(
                f"{name}: "
                f"{len(group)}/{args.per_posture}, "
                f"attempt={attempts}, "
                f"settle={record['settle_time_s']:.2f}s, "
                f"z={record['root_pos'][2]:.3f}m, "
                f"dot={record['gravity_dot']:.3f}, "
                f"penetration="
                f"{record['penetration_m']*1000:.2f}mm",
                flush=True,
            )

        summary = {
            "accepted": len(group),
            "attempts": attempts,
            "acceptance_rate": len(group) / attempts,
            "rejected": dict(rejected),
            "hard_limit_joints": dict(limit_joints),
            "hard_limit_error_rad": {
                "min": float(min(limit_errors)),
                "median": float(np.median(limit_errors)),
                "max": float(max(limit_errors)),
            } if limit_errors else None,
            "wrong_final_postures": dict(
                wrong_final_postures
            ),
            "wrong_gravity_dot_mean": (
                float(np.mean(wrong_gravity_dots))
                if wrong_gravity_dots else None
            ),
        }

        if group:
            for field in (
                "settle_time_s",
                "gravity_dot",
                "penetration_m",
                "root_lin_speed",
                "root_ang_speed",
                "max_joint_speed",
            ):
                values = np.array([
                    x[field] for x in group
                ])

                summary[field] = {
                    "min": float(values.min()),
                    "mean": float(values.mean()),
                    "max": float(values.max()),
                }

            heights = [
                x["root_pos"][2] for x in group
            ]

            summary["pelvis_z_m"] = {
                "min": float(min(heights)),
                "mean": float(np.mean(heights)),
                "max": float(max(heights)),
            }

            summary["support_bodies"] = dict(
                Counter(
                    body
                    for x in group
                    for body in x["support_bodies"]
                )
            )

        summaries[name] = summary

        print(
            "SUMMARY", name,
            json.dumps(summary),
            flush=True,
        )

    complete = (
        len(accepted) == 4 * args.per_posture
    )

    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    report = {
        "schema_version": 1,
        "status": "PASS" if complete else "INCOMPLETE",
        "seed": args.seed,
        "requested_per_posture": args.per_posture,
        "total_accepted": len(accepted),
        "elapsed_wall_s": time.monotonic() - start,
        "mujoco_version": mj.__version__,
        "physics_dt": DT,
        "joint_damping": JOINT_DAMPING,
        "settle_window_s": SETTLE_STEPS * DT,
        "max_sim_time_s": MAX_STEPS * DT,
        "drop_clearance_m": DROP_CLEARANCE,
        "side_drop_clearance_m": SIDE_DROP_CLEARANCE,
        "joint_noise_rad": JOINT_NOISE_RAD,
        "waist_noise_rad": WAIST_NOISE_RAD,
        "sampling_strategy": "posture_conditioned_v2",
        "policy_joint_names": list(POLICY_JOINT_NAMES),
        "posture_names": list(POSTURES),
        "target_gravity": TARGET_GRAVITY.tolist(),
        "asset_hashes": verification["asset_hashes"],
        "collector_sha256": digest(Path(__file__)),
        "joint_lower": collector.lower.tolist(),
        "joint_upper": collector.upper.tolist(),
        "summaries": summaries,
    }

    # Never label a partial pool as a completed dataset.
    if complete:
        np.savez_compressed(
            output,
            root_pos=np.stack([
                x["root_pos"] for x in accepted
            ]),
            root_quat_wxyz=np.stack([
                x["root_quat_wxyz"] for x in accepted
            ]),
            joint_pos=np.stack([
                x["joint_pos"] for x in accepted
            ]),
            posture_id=np.array([
                x["posture_id"] for x in accepted
            ], dtype=np.int64),
            projected_gravity=np.stack([
                x["projected_gravity"] for x in accepted
            ]),
            settle_time_s=np.array([
                x["settle_time_s"] for x in accepted
            ]),
            penetration_m=np.array([
                x["penetration_m"] for x in accepted
            ]),
        )

        report["pool_sha256"] = digest(output)

    audit_path = output.with_suffix(".audit.json")

    audit_path.write_text(
        json.dumps(report, indent=2) + "\n"
    )

    print("\n=== FINAL COLLECTION RESULT ===")
    print(json.dumps(report, indent=2))
    print("Audit:", audit_path)

    if complete:
        print("Pool:", output)

    return 0 if complete else 2


if __name__ == "__main__":
    raise SystemExit(main())
