#!/usr/bin/env python3
"""Find squat candidates in a locally retargeted G1 motion."""

import argparse
import hashlib
import json
import pickle
import time
from pathlib import Path

import mujoco as mj
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]


def runs(mask):
    edges = np.flatnonzero(
        np.diff(np.r_[False, mask, False])
    )
    return list(zip(edges[::2], edges[1::2]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("--preview", type=int)
    args = parser.parse_args()

    # 仅加载本地可信的 GMR 产物。
    with args.source.open("rb") as f:
        raw = pickle.load(f)

    fps = float(raw["fps"])
    q = np.asarray(raw["dof_pos"], dtype=np.float64)
    pos = np.asarray(raw["root_pos"], dtype=np.float64)
    rot = np.asarray(raw["root_rot"], dtype=np.float64)
    names = list(raw["joint_names"])
    n = len(q)

    assert fps == 30
    assert q.shape == (n, 29)
    assert pos.shape == (n, 3)
    assert rot.shape == (n, 4)
    assert len(set(names)) == 29
    assert all(np.isfinite(x).all() for x in (q, pos, rot))

    order = raw["quaternion_order"]

    if order == "xyzw":
        rot = rot[:, [3, 0, 1, 2]]
    elif order != "wxyz":
        raise ValueError(f"Unknown quaternion order: {order}")

    norms = np.linalg.norm(rot, axis=1)
    assert np.all(norms > 1e-8)
    rot = rot / norms[:, None]

    m = mj.MjModel.from_xml_path(
        str(ROOT / "assets/g1/scene_29dof.xml")
    )
    d = mj.MjData(m)

    jids = np.array([
        mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, x)
        for x in names
    ])

    assert min(jids) >= 0
    assert np.all(
        m.jnt_type[jids] == mj.mjtJoint.mjJNT_HINGE
    )

    qadr = m.jnt_qposadr[jids]

    free = mj.mj_name2id(
        m, mj.mjtObj.mjOBJ_JOINT,
        "floating_base_joint"
    )
    assert free >= 0
    ra = int(m.jnt_qposadr[free])

    pelvis = mj.mj_name2id(
        m, mj.mjtObj.mjOBJ_BODY, "pelvis"
    )
    assert pelvis > 0

    # 从已编译模型获取实际足底球体。
    pads = []

    for side in ("left", "right"):
        b = mj.mj_name2id(
            m, mj.mjtObj.mjOBJ_BODY,
            f"{side}_ankle_roll_link"
        )
        assert b > 0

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

    def set_pose(t, ground=0.0):
        d.qpos[:] = m.qpos0
        d.qpos[ra:ra + 3] = pos[t]
        d.qpos[ra + 2] -= ground
        d.qpos[ra + 3:ra + 7] = rot[t]
        d.qpos[qadr] = q[t]

    sole = np.empty((n, 2))
    foot_xy = np.empty((n, 2, 2))
    tilt = np.empty(n)

    for t in range(n):
        set_pose(t)
        mj.mj_kinematics(m, d)

        for k, ids in enumerate(pads):
            # 球体最低点 = 球心高度 - 半径。
            sole[t, k] = np.min(
                d.geom_xpos[ids, 2]
                - m.geom_size[ids, 0]
            )
            foot_xy[t, k] = (
                d.geom_xpos[ids, :2].mean(axis=0)
            )

        r = d.xmat[pelvis].reshape(3, 3)
        tilt[t] = np.rad2deg(
            np.arccos(np.clip(r[2, 2], -1, 1))
        )

    knees = q[:, [
        names.index("left_knee_joint"),
        names.index("right_knee_joint"),
    ]]

    depth = knees.min(axis=1)
    relative_h = pos[:, 2] - sole.min(axis=1)

    lower = m.jnt_range[jids, 0]
    upper = m.jnt_range[jids, 1]

    excess = np.maximum(
        np.maximum(lower - q, q - upper), 0
    )

    cfg_path = (
        ROOT / "policies/v2_baseline_v2_seed42"
        / "params/deploy.yaml"
    )

    cfg = yaml.safe_load(cfg_path.read_text())
    velocity_map = dict(zip(
        cfg["joint_names"], cfg["velocity_limit"]
    ))
    velocity_limit = np.array([
        velocity_map[name] for name in names
    ])

    assert np.all(velocity_limit > 0)

    ready = (
        (knees.max(axis=1) <= 0.60)
        & (tilt <= 25)
        & (relative_h >= 0.60)
        & (np.abs(sole[:, 0] - sole[:, 1]) <= 0.05)
    )

    deep = depth >= 0.85
    search = int(4 * fps)
    candidates = []
    incomplete = []

    for a, b in runs(deep):
        if b - a < 5:
            continue

        peak = int(a + np.argmax(depth[a:b]))

        before = np.flatnonzero(
            ready[max(0, a-search):a]
        ) + max(0, a-search)

        after = np.flatnonzero(
            ready[b:min(n, b+search)]
        ) + b

        if not len(before) or not len(after):
            incomplete.append({
                "peak_s": peak / fps,
                "peak_knee_rad": float(depth[peak]),
                "has_start": bool(len(before)),
                "has_end": bool(len(after)),
            })
            continue

        start = int(before[-1])
        end = int(after[0])

        # 按候选片段首尾的足底高度估计局部地面。
        ground = float(np.median(
            sole[[start, end]]
        ))

        z = sole[start:end+1] - ground
        h = pos[start:end+1, 2] - ground

        speed = np.abs(
            np.diff(q[start:end+1], axis=0)
        ) * fps

        drop = float(min(h[0], h[-1]) - h.min())

        support = float(
            np.all(np.abs(z) <= 0.035, axis=1).mean()
        )

        penetration = float(max(0, -z.min()))

        drift = float(np.linalg.norm(
            foot_xy[start:end+1] - foot_xy[start],
            axis=-1
        ).max())

        limit_excess = float(
            excess[start:end+1].max()
        )

        speed_ratio = float(
            (speed / velocity_limit).max()
        )

        duration = (end - start) / fps

        checks = {
            "duration": 1.0 <= duration <= 8.0,
            "depth": drop >= 0.15,
            "support": support >= 0.80,
            "penetration": penetration <= 0.015,
            "foot_displacement": drift <= 0.10,
            "joint_limits": limit_excess <= 0.02,
            "joint_speed": speed_ratio <= 1.0,
        }

        failed = [
            k for k, v in checks.items() if not v
        ]

        candidates.append(dict(
            start_frame=start,
            end_frame=end,
            start_s=start / fps,
            end_s=end / fps,
            duration_s=duration,
            peak_s=peak / fps,
            peak_bilateral_knee_rad=float(depth[peak]),
            pelvis_drop_m=drop,
            ground_offset_m=ground,
            near_ground_ratio=support,
            penetration_m=penetration,
            foot_displacement_m=drift,
            max_tilt_deg=float(
                tilt[start:end+1].max()
            ),
            max_joint_speed=float(speed.max()),
            max_velocity_limit_ratio=speed_ratio,
            max_joint_limit_excess_rad=limit_excess,
            failed=failed,
            status="PASS" if not failed else "REVIEW",
        ))

    # 同一完整动作只保留双膝屈曲最深的记录。
    unique = {}

    for c in candidates:
        key = (c["start_frame"], c["end_frame"])
        prev = unique.get(key)

        if prev is None or (
            c["peak_bilateral_knee_rad"]
            > prev["peak_bilateral_knee_rad"]
        ):
            unique[key] = c

    candidates = list(unique.values())

    candidates.sort(key=lambda c: (
        len(c["failed"]),
        -c["near_ground_ratio"],
        c["foot_displacement_m"],
        -c["pelvis_drop_m"],
    ))

    for i, c in enumerate(candidates):
        c["id"] = i

    report = {
        "source": str(args.source),
        "source_sha256": hashlib.sha256(
            args.source.read_bytes()
        ).hexdigest(),
        "fps": fps,
        "candidates": candidates,
        "incomplete": incomplete,
    }

    out = (
        ROOT / "artifacts/phase0"
        / f"{args.source.stem}_squat_candidates.json"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))

    print("=== SQUAT CANDIDATES ===")
    print("Source frames:", n)
    print("Complete candidates:", len(candidates))
    print("Incomplete deep segments:", len(incomplete))

    for c in candidates[:20]:
        print(
            f"\nID={c['id']} {c['status']}"
            f" | {c['start_s']:.2f}"
            f" -> {c['end_s']:.2f} s"
            f" | duration={c['duration_s']:.2f}s"
        )
        print(
            f"  frames={c['start_frame']}"
            f" -> {c['end_frame']}"
            f" | peak_knee={c['peak_bilateral_knee_rad']:.3f}"
        )
        print(
            f"  pelvis_drop={c['pelvis_drop_m']:.3f}m"
            f" | support={c['near_ground_ratio']:.1%}"
            f" | penetration={c['penetration_m']:.3f}m"
        )
        print(
            f"  foot_displacement={c['foot_displacement_m']:.3f}m"
            f" | max_tilt={c['max_tilt_deg']:.1f}deg"
        )
        print(
            f"  speed={c['max_joint_speed']:.3f}rad/s"
            f" | speed_ratio={c['max_velocity_limit_ratio']:.3f}"
            f" | limit_excess={c['max_joint_limit_excess_rad']:.6f}"
        )
        print("  failed:", c["failed"])

    if not candidates:
        print("\nIncomplete segments:")
        for c in incomplete[:20]:
            print(c)

    print("\nReport:", out)

    if args.preview is not None:
        import mujoco.viewer

        c = candidates[args.preview]
        print("Preview:", c, flush=True)

        with mujoco.viewer.launch_passive(m, d) as viewer:
            while viewer.is_running():
                for t in range(
                    c["start_frame"],
                    c["end_frame"] + 1
                ):
                    if not viewer.is_running():
                        break

                    begin = time.perf_counter()

                    # 运动学回放，不执行动力学或 PD。
                    set_pose(t, c["ground_offset_m"])
                    mj.mj_forward(m, d)
                    viewer.sync()

                    time.sleep(max(
                        0, 1/fps
                        - (time.perf_counter()-begin)
                    ))


if __name__ == "__main__":
    main()
