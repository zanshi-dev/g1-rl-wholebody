#!/usr/bin/env python3
"""Compare reference NPZ, URDF FK and MJCF FK."""

import argparse
from pathlib import Path

import mujoco as mj
import numpy as np
import pinocchio as pin

ROOT = Path(__file__).resolve().parents[1]


def max_norm(x):
    return float(np.linalg.norm(x, axis=-1).max())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("motion", type=Path)
    parser.add_argument("--samples", type=int, default=128)
    args = parser.parse_args()

    # 两套冻结模型独立计算 FK，不使用缓存刚体位置。
    pm = pin.buildModelFromUrdf(
        str(ROOT / "assets/urdf_local/g1_29dof.urdf"),
        pin.JointModelFreeFlyer(),
    )
    pd = pm.createData()

    mm = mj.MjModel.from_xml_path(
        str(ROOT / "assets/g1/scene_29dof.xml")
    )
    md = mj.MjData(mm)

    with np.load(args.motion, allow_pickle=False) as f:
        q = f["joint_pos"].astype(np.float64)
        bp = f["body_pos_w"].astype(np.float64)
        bq = f["body_quat_w"].astype(np.float64)
        jnames = f["joint_names"].tolist()
        bnames = f["body_names"].tolist()
        fps = float(f["fps"].item())

    assert fps == 50
    assert q.shape == (len(q), 29)
    assert bp.shape == (len(q), 30, 3)
    assert bq.shape == (len(q), 30, 4)
    assert len(set(jnames)) == 29
    assert len(set(bnames)) == 30
    assert all(np.isfinite(x).all() for x in (q, bp, bq))
    assert np.allclose(
        np.linalg.norm(bq, axis=-1), 1, atol=1e-5
    )

    root = bnames.index("pelvis")

    pjs = [pm.getJointId(n) for n in jnames]
    pfs = [
        pm.getFrameId(n, pin.FrameType.BODY)
        for n in bnames
    ]

    mjs = np.array([
        mj.mj_name2id(mm, mj.mjtObj.mjOBJ_JOINT, n)
        for n in jnames
    ])
    mbs = np.array([
        mj.mj_name2id(mm, mj.mjtObj.mjOBJ_BODY, n)
        for n in bnames
    ])

    assert all(0 < j < pm.njoints for j in pjs)
    assert all(0 <= f < pm.nframes for f in pfs)
    assert min(mjs) >= 0 and min(mbs) > 0
    assert all(pm.joints[j].nq == 1 for j in pjs)
    assert np.all(
        mm.jnt_type[mjs] == mj.mjtJoint.mjJNT_HINGE
    )

    pqa = [pm.joints[j].idx_q for j in pjs]
    mqa = mm.jnt_qposadr[mjs]

    free = mj.mj_name2id(
        mm, mj.mjtObj.mjOBJ_JOINT,
        "floating_base_joint"
    )
    assert free >= 0
    ra = int(mm.jnt_qposadr[free])

    # 全量检查关节限位，不只检查 FK 抽样帧。
    lower = mm.jnt_range[mjs, 0]
    upper = mm.jnt_range[mjs, 1]
    excess = np.maximum(
        np.maximum(lower - q, q - upper), 0
    )

    frames = np.unique(np.linspace(
        0, len(q) - 1,
        min(len(q), args.samples),
        dtype=int
    ))

    ref_pos = []
    pin_pos = []
    mj_pos = []
    local_delta = []

    # 使用实际 MJCF 父子拓扑建立刚体名称映射。
    columns = {int(b): i for i, b in enumerate(mbs)}
    edges = [
        (columns[int(mm.body_parentid[b])], i)
        for i, b in enumerate(mbs)
        if int(mm.body_parentid[b]) in columns
    ]

    for t in frames:
        quat = bq[t, root].copy()
        quat /= np.linalg.norm(quat)

        # Pinocchio 使用 xyzw，MuJoCo 使用 wxyz。
        pq = pin.neutral(pm)
        pq[:3] = bp[t, root]
        pq[3:7] = quat[[1, 2, 3, 0]]
        pq[pqa] = q[t]

        pin.forwardKinematics(pm, pd, pq)
        pin.updateFramePlacements(pm, pd)

        pp = np.stack([
            pd.oMf[i].translation.copy() for i in pfs
        ])
        pr = np.stack([
            pd.oMf[i].rotation.copy() for i in pfs
        ])

        md.qpos[:] = mm.qpos0
        md.qpos[ra:ra + 3] = bp[t, root]
        md.qpos[ra + 3:ra + 7] = quat
        md.qpos[mqa] = q[t]

        mj.mj_kinematics(mm, md)

        mp = md.xpos[mbs].copy()
        mr = md.xmat[mbs].reshape(-1, 3, 3).copy()

        ref_pos.append(bp[t])
        pin_pos.append(pp)
        mj_pos.append(mp)

        # 转回父刚体局部系，分离误差传播与源头偏差。
        delta = []

        for parent, child in edges:
            pl = pr[parent].T @ (
                pp[child] - pp[parent]
            )
            ml = mr[parent].T @ (
                mp[child] - mp[parent]
            )
            delta.append(ml - pl)

        local_delta.append(delta)

    ref_pos = np.asarray(ref_pos)
    pin_pos = np.asarray(pin_pos)
    mj_pos = np.asarray(mj_pos)
    local_delta = np.asarray(local_delta)

    print("\n=== MOTION ===")
    print("File:", args.motion)
    print("Frames:", len(q))
    print("FPS:", fps)
    print("FK samples:", len(frames))

    print("\n=== JOINT LIMITS ===")
    print("Max excess rad:", excess.max())
    print("Violation ratio:", (excess > 1e-6).mean())

    print("\n=== THREE-WAY FK COMPARISON ===")

    for label, delta in (
        ("NPZ vs Pinocchio", ref_pos - pin_pos),
        ("NPZ vs MuJoCo", ref_pos - mj_pos),
        ("Pinocchio vs MuJoCo", pin_pos - mj_pos),
    ):
        err = np.linalg.norm(delta, axis=-1) * 1000
        print(
            f"{label:24s}"
            f" mean={err.mean():.6f} mm"
            f" max={err.max():.6f} mm"
        )

    print("\n=== LOCAL TRANSLATION DIFFERENCES ===")
    print("MuJoCo - Pinocchio, parent-frame coordinates")

    mean = local_delta.mean(axis=0)

    for i, (parent, child) in enumerate(edges):
        maximum = max_norm(local_delta[:, i]) * 1000
        variation = max_norm(
            local_delta[:, i] - mean[i]
        ) * 1000

        if maximum > 0.1:
            print(
                f"{bnames[parent]} -> {bnames[child]}"
            )
            print(
                f"  mean delta mm={mean[i] * 1000}"
                f" max={maximum:.6f}"
                f" variation={variation:.6f}"
            )

    print("\n=== PER-BODY WORLD POSITION ERROR ===")
    err = np.linalg.norm(
        pin_pos - mj_pos, axis=-1
    ) * 1000

    for i in np.argsort(err.max(axis=0))[::-1]:
        print(
            f"{bnames[i]:30s}"
            f" mean={err[:, i].mean():.6f}"
            f" max={err[:, i].max():.6f} mm"
        )


if __name__ == "__main__":
    main()
