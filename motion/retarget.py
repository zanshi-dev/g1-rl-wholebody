#!/usr/bin/env python3
"""Batch-retarget the LAFAN1 locomotion takes to raw GMR G1 pickles at 30 Hz."""

import argparse
from pathlib import Path
import pickle
import re
import sys
from tempfile import NamedTemporaryFile

TAKES = ("walk1", "walk2", "walk3", "walk4", "run1", "run2", "sprint1")
AIMING_TAKES = ("aiming1", "aiming2")


def retarget(bvh, target):
    import mujoco
    import numpy as np
    from general_motion_retargeting import GeneralMotionRetargeting
    from general_motion_retargeting.utils.lafan1 import load_bvh_file

    with bvh.open() as stream:
        frame_time = next((float(line.partition(":")[2]) for line in stream
                           if line.lstrip().startswith("Frame Time:")), 0.0)
    if not np.isclose(frame_time, 1 / 30, atol=1e-5, rtol=0):
        raise ValueError(f"expected a 30 Hz BVH, got frame time {frame_time}")
    frames, height = load_bvh_file(str(bvh))
    if len(frames) < 2:
        raise ValueError("expected at least two BVH frames")
    # 每条轨迹新建 IK 状态，避免上一条轨迹的收尾姿态影响下一条的首帧。
    solver = GeneralMotionRetargeting(src_human="bvh_lafan1", tgt_robot="unitree_g1",
                                      actual_human_height=height, verbose=False)
    model = solver.model
    if model.nq != 36 or model.nv != 35 or model.njnt != 30:
        raise ValueError("GMR unitree_g1 model must have a free base and 29 hinge joints")
    free, = [int(model.jnt_qposadr[j]) for j in range(model.njnt)
             if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
    joints = sorted((int(model.jnt_qposadr[j]), model.joint(j).name)
                    for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE)
    if len(joints) != 29 or not all(name for _, name in joints):
        raise ValueError("unexpected GMR freejoint or hinge qpos layout")
    qpos = np.stack([np.asarray(solver.retarget(frame), dtype=np.float64).copy() for frame in frames])
    if qpos.shape != (len(frames), model.nq) or not np.isfinite(qpos).all():
        raise ValueError("GMR returned invalid qpos samples")
    # MuJoCo 的 freejoint 使用 wxyz；GMR 原始 pickle 的 root_rot 使用 xyzw。
    local_body_pos = np.empty((len(qpos), model.nbody - 1, 3), dtype=np.float32)
    local_data = mujoco.MjData(model)
    for t, frame in enumerate(qpos):
        local_data.qpos[:] = frame
        local_data.qpos[free:free + 7] = (0, 0, 0, 1, 0, 0, 0)
        mujoco.mj_kinematics(model, local_data)
        local_body_pos[t] = local_data.xpos[1:]  # 跳过 MuJoCo 的 world body。
    raw = dict(fps=30, root_pos=qpos[:, free:free + 3],
               root_rot=qpos[:, [free + 4, free + 5, free + 6, free + 3]],
               dof_pos=qpos[:, [address for address, _ in joints]],
               local_body_pos=local_body_pos, link_body_list=[model.body(i).name for i in range(1, model.nbody)],
               joint_names=[name for _, name in joints], quaternion_order="xyzw", source=bvh.name)
    with NamedTemporaryFile(dir=target.parent, suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            pickle.dump(raw, stream, protocol=4)
            stream.close()
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lafan1-dir", type=Path, required=True, help="directory with extracted LAFAN1 BVH files")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--takes", nargs="+", choices=TAKES + AIMING_TAKES)
    parser.add_argument("--include-aiming", action="store_true")
    parser.add_argument("--subjects", nargs="+", type=int, choices=range(1, 6), default=range(1, 6))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if not args.include_aiming and args.takes and any(take in AIMING_TAKES for take in args.takes):
        parser.error("aiming takes require --include-aiming")
    takes = args.takes or (TAKES + AIMING_TAKES if args.include_aiming else TAKES)
    sources = []
    for path in sorted(args.lafan1_dir.rglob("*.bvh")):
        match = re.fullmatch(r"([a-z]+[0-9]+)_subject([1-5])", path.stem)
        if match and match[1] in takes and int(match[2]) in args.subjects:
            sources.append(path)
    if not sources:
        parser.error("no matching LAFAN1 BVH files")
    if len({path.stem for path in sources}) != len(sources):
        parser.error("duplicate selected clip names")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if any(not (args.output_dir / f"{source.stem}.pkl").exists() or args.overwrite for source in sources):
        try:
            import general_motion_retargeting  # noqa: F401
        except ImportError as error:
            parser.error(f"install GMR and its dependencies in this Python environment: {error}")
    failed = 0
    for source in sources:
        target = args.output_dir / f"{source.stem}.pkl"
        if target.exists() and not args.overwrite:
            print(f"SKIP {target}")
            continue
        try:
            retarget(source, target)
        except (OSError, ValueError, RuntimeError) as error:
            print(f"ERROR {source.name}: {error}", file=sys.stderr)
            failed += 1
        else:
            print(f"OK {target}")
    return int(failed > 0)


if __name__ == "__main__":
    raise SystemExit(main())
