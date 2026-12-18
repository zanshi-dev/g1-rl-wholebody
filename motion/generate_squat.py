#!/usr/bin/env python3
"""Generate a constrained, synthetic G1 squat reference."""

import argparse
import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np
import yaml

from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from scipy.spatial import ConvexHull

ROOT = Path(__file__).resolve().parents[1]
FPS = 50
DT = 1.0 / FPS


def gradient(x):
    return np.gradient(x, DT, axis=0, edge_order=2)


def angular_velocity(quat):
    r = Rotation.from_quat(quat[:, [1, 2, 3, 0]])

    delta = (
        r[1:] * r[:-1].inv()
    ).as_rotvec() / DT

    return np.concatenate([
        delta[:1],
        (delta[:-1] + delta[1:]) / 2,
        delta[-1:],
    ])


def smoothstep(u):
    return 10*u**3 - 15*u**4 + 6*u**5


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--depth", type=float, default=0.20)
    args = parser.parse_args()

    if not 0.05 <= args.depth <= 0.30:
        parser.error("depth must be between 0.05 and 0.30 m")

    scene = ROOT / "assets/g1/scene_29dof.xml"
    urdf = ROOT / "assets/urdf_local/g1_29dof.urdf"

    m = mj.MjModel.from_xml_path(str(scene))
    d = mj.MjData(m)

    cfg = yaml.safe_load((
        ROOT / "policies/v2_baseline_v2_seed42"
        / "params/deploy.yaml"
    ).read_text())

    action = cfg["actions"]["JointPositionAction"]

    names = list(action["joint_names"])
    nominal = np.asarray(action["offset"], dtype=float)

    assert len(names) == len(set(names)) == 29
    assert nominal.shape == (29,)

    def obj_id(kind, name):
        i = mj.mj_name2id(m, kind, name)
        if i < 0:
            raise ValueError(f"Unknown model name: {name}")
        return i

    jids = np.array([
        obj_id(mj.mjtObj.mjOBJ_JOINT, n)
        for n in names
    ])

    qadr = m.jnt_qposadr[jids]

    assert np.all(
        m.jnt_type[jids] == mj.mjtJoint.mjJNT_HINGE
    )

    free = obj_id(
        mj.mjtObj.mjOBJ_JOINT,
        "floating_base_joint"
    )

    ra = int(m.jnt_qposadr[free])

    pelvis = obj_id(
        mj.mjtObj.mjOBJ_BODY, "pelvis"
    )

    floor = obj_id(
        mj.mjtObj.mjOBJ_GEOM, "floor"
    )

    # URDF/MJCF共同关节限位。
    limits = {}

    for j in ET.parse(urdf).getroot().findall("joint"):
        lim = j.find("limit")
        if lim is not None and "lower" in lim.attrib:
            limits[j.attrib["name"]] = (
                float(lim.attrib["lower"]),
                float(lim.attrib["upper"]),
            )

    ur = np.array([limits[n] for n in names])

    lower = np.maximum(
        ur[:, 0], m.jnt_range[jids, 0]
    )

    upper = np.minimum(
        ur[:, 1], m.jnt_range[jids, 1]
    )

    # 留出float32安全舍入余量。
    safe_lower = lower + 2e-6
    safe_upper = upper - 2e-6

    assert np.all(safe_lower < safe_upper)

    nominal = np.clip(
        nominal, safe_lower, safe_upper
    )

    leg_names = [
        f"{side}_{joint}_joint"
        for side in ("left", "right")
        for joint in (
            "hip_pitch", "hip_roll", "hip_yaw",
            "knee", "ankle_pitch", "ankle_roll",
        )
    ]

    leg = np.array([names.index(n) for n in leg_names])

    feet = np.array([
        obj_id(mj.mjtObj.mjOBJ_BODY,
               f"{side}_ankle_roll_link")
        for side in ("left", "right")
    ])

    pads = []

    for b in feet:
        ids = np.flatnonzero(
            (m.geom_bodyid == b)
            & (m.geom_type == mj.mjtGeom.mjGEOM_SPHERE)
            & (
                (m.geom_contype != 0)
                | (m.geom_conaffinity != 0)
            )
        )
        assert len(ids) == 4
        pads.append(ids)

    all_pads = np.concatenate(pads)

    # 初始运动学站姿。
    d.qpos[:] = m.qpos0
    d.qpos[ra:ra+3] = [0, 0, 0.8]
    d.qpos[ra+3:ra+7] = [1, 0, 0, 0]
    d.qpos[qadr] = nominal

    mj.mj_kinematics(m, d)

    sole_min = np.min(
        d.geom_xpos[all_pads, 2]
        - m.geom_size[all_pads, 0]
    )

    z0 = 0.8 - sole_min

    target_pos = d.xpos[feet].copy()
    target_rot = []

    # 保留初始双足XY与航向，要求足底水平。
    for k, b in enumerate(feet):
        r = d.xmat[b].reshape(3, 3)

        yaw = np.arctan2(r[1, 0], r[0, 0])

        R = Rotation.from_euler(
            "z", yaw
        ).as_matrix()

        target_rot.append(R)

        offsets = m.geom_pos[pads[k]] @ R.T

        target_pos[k, 2] = -np.min(
            offsets[:, 2]
            - m.geom_size[pads[k], 0]
        )

    target_rot = np.asarray(target_rot)

    support_center = np.mean(
        np.concatenate([
            target_pos[k, :2]
            + (
                m.geom_pos[pads[k]]
                @ target_rot[k].T
            )[:, :2]
            for k in range(2)
        ]),
        axis=0
    )

    def set_state(x, height):
        d.qpos[:] = m.qpos0
        d.qpos[ra:ra+3] = [
            x[0], x[1], height
        ]
        d.qpos[ra+3:ra+7] = [1, 0, 0, 0]

        q = nominal.copy()
        q[leg] = x[2:]
        d.qpos[qadr] = q

        mj.mj_kinematics(m, d)
        mj.mj_comPos(m, d)

    def residual(x, height):
        set_state(x, height)

        p_error = (
            d.xpos[feet] - target_pos
        ).ravel()

        rot_error = []

        for k, b in enumerate(feet):
            current = d.xmat[b].reshape(3, 3)

            r = target_rot[k] @ current.T

            rot_error.extend(
                Rotation.from_matrix(r).as_rotvec()
            )

        com_error = (
            d.subtree_com[pelvis, :2]
            - support_center
        )

        return np.concatenate([
            p_error / 0.0005,
            np.asarray(rot_error) / 0.005,
            com_error / 0.025,
            (x[2:] - nominal[leg]) / 0.5,
        ])

    lo = np.r_[
        -0.25, -0.20,
        safe_lower[leg]
    ]

    hi = np.r_[
        0.25, 0.20,
        safe_upper[leg]
    ]

    x = np.clip(
        np.r_[0.0, 0.0, nominal[leg]],
        lo, hi
    )

    down = []

    # 1.5 s下蹲，76个含首尾的采样帧。
    for i, u in enumerate(np.linspace(0, 1, 76)):
        height = z0 - args.depth * smoothstep(u)

        result = least_squares(
            residual,
            x,
            args=(height,),
            bounds=(lo, hi),
            max_nfev=150,
            ftol=1e-9,
            xtol=1e-9,
            gtol=1e-9,
        )

        if not result.success:
            raise RuntimeError(
                f"IK failed at frame {i}: {result.message}"
            )

        x = result.x
        set_state(x, height)

        down.append(d.qpos.copy())

        if i % 15 == 0:
            print(
                f"IK frame {i:02d}/75"
                f" height={height:.4f}"
                f" cost={result.cost:.6f}",
                flush=True
            )

    down = np.asarray(down)

    # 左右端点重复是有意的站立与低姿态保持。
    trajectory = np.concatenate([
        np.repeat(down[:1], 25, axis=0),
        down,
        np.repeat(down[-1:], 49, axis=0),
        down[::-1],
        np.repeat(down[:1], 25, axis=0)
    ], axis=0)

    assert len(trajectory) == 251

    # 最终导出精度确定后再重新计算所有FK。
    trajectory = trajectory.astype(
        np.float32
    ).astype(np.float64)

    body_ids = np.r_[
        pelvis, m.jnt_bodyid[jids]
    ].astype(int)

    assert len(set(body_ids.tolist())) == 30

    body_names = [
        mj.mj_id2name(
            m, mj.mjtObj.mjOBJ_BODY, int(b)
        )
        for b in body_ids
    ]

    joint_pos = trajectory[:, qadr]
    joint_vel = gradient(joint_pos)

    positions = []
    quaternions = []

    foot_error = []
    foot_rotation_error = []
    sole_heights = []
    com_margin = []

    nonfoot_penetration = 0.0
    self_penetration = 0.0

    for qt in trajectory:
        d.qpos[:] = qt
        d.qvel[:] = 0
        mj.mj_forward(m, d)

        positions.append(d.xpos[body_ids].copy())
        quaternions.append(d.xquat[body_ids].copy())

        foot_error.append(
            np.linalg.norm(
                d.xpos[feet] - target_pos, axis=1
            )
        )

        for k, b in enumerate(feet):
            r = (
                target_rot[k]
                @ d.xmat[b].reshape(3, 3).T
            )

            foot_rotation_error.append(
                Rotation.from_matrix(r).magnitude()
            )

        sole_heights.append(
            d.geom_xpos[all_pads, 2]
            - m.geom_size[all_pads, 0]
        )

        # 以足底球心投影构造保守支撑多边形。
        hull = ConvexHull(
            d.geom_xpos[all_pads, :2]
        )

        eq = hull.equations

        margin = -np.max(
            eq[:, :2] @ d.subtree_com[pelvis, :2]
            + eq[:, 2]
        )

        com_margin.append(margin)

        # 检查动态碰撞检测得到的几何穿透。
        for i in range(d.ncon):
            c = d.contact[i]
            a, b = int(c.geom1), int(c.geom2)

            penetration = max(0.0, -float(c.dist))

            if floor in (a, b):
                other = b if a == floor else a

                if other not in all_pads:
                    nonfoot_penetration = max(
                        nonfoot_penetration,
                        penetration
                    )

            elif (
                m.geom_bodyid[a] > 0
                and m.geom_bodyid[b] > 0
            ):
                self_penetration = max(
                    self_penetration,
                    penetration
                )

    body_pos = np.asarray(positions)
    body_quat = np.asarray(quaternions)

    # 消除四元数符号跳变。
    for i in range(1, len(body_quat)):
        flip = np.sum(
            body_quat[i] * body_quat[i-1],
            axis=-1
        ) < 0

        body_quat[i, flip] *= -1

    body_lin_vel = gradient(body_pos)

    body_ang_vel = np.stack([
        angular_velocity(body_quat[:, i])
        for i in range(30)
    ], axis=1)

    velocity_map = dict(zip(
        cfg["joint_names"],
        cfg["velocity_limit"]
    ))

    velocity_limits = np.array([
        velocity_map[n] for n in names
    ])

    excess = np.maximum(
        np.maximum(lower-joint_pos,
                   joint_pos-upper),
        0
    )

    metrics = {
        "frames": len(trajectory),
        "fps": FPS,
        "duration_s": (len(trajectory)-1) / FPS,
        "pelvis_drop_m": float(
            body_pos[:, 0, 2].max()
            - body_pos[:, 0, 2].min()
        ),
        "max_foot_position_error_m": float(
            np.max(foot_error)
        ),
        "max_foot_rotation_error_deg": float(
            np.rad2deg(np.max(foot_rotation_error))
        ),
        "max_sole_ground_error_m": float(
            np.max(np.abs(sole_heights))
        ),
        "min_com_support_margin_m": float(
            np.min(com_margin)
        ),
        "joint_limit_excess_rad": float(excess.max()),
        "max_joint_speed_rad_s": float(
            np.abs(joint_vel).max()
        ),
        "max_velocity_limit_ratio": float(
            np.max(
                np.abs(joint_vel) / velocity_limits
            )
        ),
        "max_nonfoot_ground_penetration_m":
            nonfoot_penetration,
        "max_self_penetration_m":
            self_penetration,
    }

    print("\n=== SQUAT VERIFICATION ===")
    print(json.dumps(metrics, indent=2))

    checks = {
        "foot_position":
            metrics["max_foot_position_error_m"]
            <= 0.002,
        "foot_rotation":
            metrics["max_foot_rotation_error_deg"]
            <= 0.5,
        "ground_alignment":
            metrics["max_sole_ground_error_m"]
            <= 0.003,
        "com_margin":
            metrics["min_com_support_margin_m"]
            >= 0.01,
        "joint_limits":
            metrics["joint_limit_excess_rad"] == 0,
        "joint_speed":
            metrics["max_velocity_limit_ratio"] <= 1.0,
        "body_ground_collision":
            nonfoot_penetration <= 0.001,
        "self_collision":
            self_penetration <= 0.001,
    }

    print("\n=== ACCEPTANCE ===")
    for key, ok in checks.items():
        print(key, "PASS" if ok else "FAIL")

    if not all(checks.values()):
        raise RuntimeError("Squat quality gate failed")

    out = ROOT / "motion/processed/squat_ik_v1.npz"

    if out.exists():
        raise FileExistsError(out)

    out.parent.mkdir(parents=True, exist_ok=True)

    arrays = {
        "joint_pos": joint_pos,
        "joint_vel": joint_vel,
        "body_pos_w": body_pos,
        "body_quat_w": body_quat,
        "body_lin_vel_w": body_lin_vel,
        "body_ang_vel_w": body_ang_vel,
    }

    assert all(
        np.isfinite(v).all() for v in arrays.values()
    )

    np.savez_compressed(
        out,
        **{
            k: v.astype(np.float32)
            for k, v in arrays.items()
        },
        fps=np.array([FPS], dtype=np.int32),
        joint_names=np.array(names),
        body_names=np.array(body_names),
    )

    metadata = {
        "source": "synthetic_constrained_ik",
        "quaternion_order": "wxyz",
        "depth_m": args.depth,
        "urdf_sha256": hashlib.sha256(
            urdf.read_bytes()
        ).hexdigest(),
        "scene_sha256": hashlib.sha256(
            scene.read_bytes()
        ).hexdigest(),
        "velocity_method": "finite_difference_50hz",
        "metrics": metrics,
        "checks": checks,
    }

    out.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2)
    )

    print("\nGenerated:", out)


if __name__ == "__main__":
    main()
