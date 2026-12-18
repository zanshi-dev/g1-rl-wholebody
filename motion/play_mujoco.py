#!/usr/bin/env python3
"""Kinematic visualization of a whole-body reference."""

import argparse
import time
from pathlib import Path

import mujoco as mj
import mujoco.viewer
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("motion", type=Path)
    parser.add_argument("--speed", type=float, default=1.0)
    args = parser.parse_args()

    assert args.speed > 0

    m = mj.MjModel.from_xml_path(
        str(ROOT / "assets/g1/scene_29dof.xml")
    )

    d = mj.MjData(m)

    with np.load(args.motion, allow_pickle=False) as f:
        q = f["joint_pos"]
        bp = f["body_pos_w"]
        bq = f["body_quat_w"]
        joints = f["joint_names"].tolist()
        bodies = f["body_names"].tolist()
        fps = float(f["fps"].item())

    root = bodies.index("pelvis")

    ids = np.asarray([
        mj.mj_name2id(
            m, mj.mjtObj.mjOBJ_JOINT, n
        )
        for n in joints
    ])

    assert np.all(ids >= 0)

    qadr = m.jnt_qposadr[ids]

    free = mj.mj_name2id(
        m, mj.mjtObj.mjOBJ_JOINT,
        "floating_base_joint"
    )

    assert free >= 0

    ra = int(m.jnt_qposadr[free])

    print("Motion:", args.motion)
    print("Frames:", len(q))
    print("FPS:", fps)
    print("Playback speed:", args.speed)
    print("Mode: kinematic playback, no dynamics")

    with mujoco.viewer.launch_passive(m, d) as viewer:
        viewer.cam.lookat[:] = [0, 0, 0.65]
        viewer.cam.distance = 2.5
        viewer.cam.azimuth = 135
        viewer.cam.elevation = -12

        dt = 1 / (fps * args.speed)

        while viewer.is_running():
            for t in range(len(q)):
                if not viewer.is_running():
                    return

                start = time.perf_counter()

                with viewer.lock():
                    d.qpos[:] = m.qpos0

                    d.qpos[ra:ra+3] = bp[t, root]

                    d.qpos[ra+3:ra+7] = (
                        bq[t, root]
                        / np.linalg.norm(bq[t, root])
                    )

                    d.qpos[qadr] = q[t]
                    d.qvel[:] = 0

                    mj.mj_forward(m, d)

                viewer.sync()

                time.sleep(max(
                    0, dt - (time.perf_counter()-start)
                ))


if __name__ == "__main__":
    main()
