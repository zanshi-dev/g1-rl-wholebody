#!/usr/bin/env python3
"""Kinematic reference validation in Isaac Lab 2.3."""

import argparse
import hashlib
import json
import os
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from isaaclab.app import AppLauncher


ROOT = Path(__file__).resolve().parents[1]

URDF = ROOT / "assets/urdf_local/g1_29dof.urdf"

URDF_SHA256 = (
    "e1dc89366bf96aa33ba4ef211884f6d813"
    "20ddd2ac6f8b1ad82986e64008be31"
)

sys.path.insert(0, str(ROOT / "training"))

os.environ["G1_URDF_PATH"] = str(URDF)

parser = argparse.ArgumentParser()

parser.add_argument(
    "motion", type=Path
)

parser.add_argument(
    "--preview", action="store_true"
)

parser.add_argument(
    "--speed", type=float, default=1.0
)

parser.add_argument(
    "--report", type=Path,
    default=ROOT / "artifacts/phase0/isaac_squat_report.json"
)

AppLauncher.add_app_launcher_args(parser)

args = parser.parse_args()

if args.preview and args.headless:
    parser.error("--preview requires GUI mode")

if args.speed <= 0:
    parser.error("--speed must be positive")

launcher = AppLauncher(args)
simulation_app = launcher.app

# Isaac / Torch imports must follow AppLauncher.
import torch
import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation

from g1_locomotion import contracts
from g1_locomotion.assets import g1_explicit


def sha256(path):
    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def name_indices(reference, actual):
    require(
        len(actual) == len(set(actual)),
        "duplicate simulator names"
    )

    index = {
        name: i for i, name in enumerate(actual)
    }

    missing = [
        name for name in reference
        if name not in index
    ]

    require(
        not missing,
        f"missing simulator names: {missing}"
    )

    return [index[name] for name in reference]


def rotation_error_deg(a, b):
    a = a.astype(np.float64)
    b = b.astype(np.float64)

    a /= np.linalg.norm(
        a, axis=-1, keepdims=True
    )

    b /= np.linalg.norm(
        b, axis=-1, keepdims=True
    )

    dot = np.abs(
        np.sum(a * b, axis=-1)
    )

    return np.rad2deg(
        2 * np.arccos(
            np.clip(dot, 0, 1)
        )
    )


def rotate_vector(q, v):
    # Unit quaternion in wxyz order.
    q = np.asarray(q, dtype=np.float64)
    q /= np.linalg.norm(q)

    w, xyz = q[0], q[1:]

    return (
        v
        + 2 * w * np.cross(xyz, v)
        + 2 * np.cross(
            xyz, np.cross(xyz, v)
        )
    )


def load_urdf_limits_and_pads(joint_names):
    urdf = ET.parse(URDF).getroot()

    limits = {}

    for joint in urdf.findall("joint"):
        lim = joint.find("limit")

        if lim is not None and "lower" in lim.attrib:
            limits[joint.attrib["name"]] = [
                float(lim.attrib["lower"]),
                float(lim.attrib["upper"]),
            ]

    pads = {}

    for side in ("left", "right"):
        name = f"{side}_ankle_roll_link"
        link = urdf.find(f"./link[@name='{name}']")

        require(link is not None, name)

        rows = []

        for collision in link.findall("collision"):
            sphere = collision.find("geometry/sphere")

            if sphere is None:
                continue

            origin = collision.find("origin")

            xyz = (
                origin.get("xyz", "0 0 0")
                if origin is not None
                else "0 0 0"
            )

            rows.append((
                np.fromstring(xyz, sep=" "),
                float(sphere.attrib["radius"])
            ))

        require(
            len(rows) == 4,
            f"expected four sole pads: {name}"
        )

        pads[name] = rows

    return (
        np.array([limits[n] for n in joint_names]),
        pads
    )


def main():
    require(
        sha256(URDF) == URDF_SHA256,
        "URDF hash mismatch"
    )

    # Prevent accidental import from the old project.
    for module in (contracts, g1_explicit):
        require(
            Path(module.__file__).resolve().is_relative_to(ROOT),
            f"nonlocal import: {module.__file__}"
        )

    motion_path = args.motion.resolve()

    with np.load(motion_path, allow_pickle=False) as f:
        q = f["joint_pos"].astype(np.float32)
        qd = f["joint_vel"].astype(np.float32)

        bp = f["body_pos_w"].astype(np.float32)
        bq = f["body_quat_w"].astype(np.float32)

        names = f["joint_names"].tolist()
        bodies = f["body_names"].tolist()

        fps = int(f["fps"].item())

    require(fps == 50, "reference must be 50 Hz")
    require(q.shape == (len(q), 29), "joint shape")
    require(qd.shape == q.shape, "velocity shape")
    require(bp.shape == (len(q), 30, 3), "body position shape")
    require(bq.shape == (len(q), 30, 4), "body rotation shape")

    require(len(set(names)) == 29, "joint names")
    require(len(set(bodies)) == 30, "body names")

    require(
        all(np.isfinite(x).all() for x in (q, qd, bp, bq)),
        "non-finite reference"
    )

    require(
        np.allclose(
            np.linalg.norm(bq, axis=-1), 1.0,
            atol=1e-5, rtol=0
        ),
        "invalid reference quaternion norm"
    )

    root_col = bodies.index("pelvis")

    urdf_limits, pads = load_urdf_limits_and_pads(names)

    # This dt is for replay initialization only.
    # The final PPO training dt is a separate decision.
    sim_cfg = sim_utils.SimulationCfg(
        dt=0.002,
        device=args.device
    )

    sim = sim_utils.SimulationContext(sim_cfg)

    ground = sim_utils.GroundPlaneCfg()
    ground.func("/World/GroundPlane", ground)

    light = sim_utils.DomeLightCfg(
        intensity=1500.0
    )
    light.func("/World/Light", light)

    robot_cfg = g1_explicit.G1_EXPLICIT_V2_CFG.replace(
        prim_path="/World/G1"
    )

    require(
        Path(robot_cfg.spawn.asset_path).resolve()
        == URDF.resolve(),
        "incorrect Isaac robot URDF"
    )

    robot = Articulation(robot_cfg)

    if not args.headless:
        sim.set_camera_view(
            eye=[2.5, 2.0, 1.5],
            target=[0.0, 0.0, 0.65]
        )

    # Initialize simulation and PhysX handles.
    sim.reset()

    print("\n=== ISAAC ARTICULATION ===")
    print("URDF:", robot_cfg.spawn.asset_path)
    print("URDF SHA256:", sha256(URDF))
    print("NPZ SHA256:", sha256(motion_path))
    print("Joint names:", robot.joint_names)
    print("Body names:", robot.body_names)

    require(
        len(robot.joint_names) == 29,
        "unexpected articulation joint count"
    )

    joint_ids = torch.tensor(
        name_indices(names, robot.joint_names),
        dtype=torch.long,
        device=sim.device
    )

    body_ids = torch.tensor(
        name_indices(bodies, robot.body_names),
        dtype=torch.long,
        device=sim.device
    )

    hard_limits = (
        robot.data.joint_pos_limits[0, joint_ids]
        .cpu().numpy()
    )

    soft_limits = (
        robot.data.soft_joint_pos_limits[0, joint_ids]
        .cpu().numpy()
    )

    hard_excess = np.maximum(
        np.maximum(
            hard_limits[:, 0] - q,
            q - hard_limits[:, 1]
        ),
        0.0
    )

    soft_excess = np.maximum(
        np.maximum(
            soft_limits[:, 0] - q,
            q - soft_limits[:, 1]
        ),
        0.0
    )

    q_tensor = torch.as_tensor(
        q, device=sim.device
    )

    root_pose = torch.as_tensor(
        np.concatenate(
            [bp[:, root_col], bq[:, root_col]],
            axis=-1
        ),
        device=sim.device
    )

    full_q = torch.zeros_like(
        robot.data.default_joint_pos
    )

    zero_qd = torch.zeros_like(full_q)

    zero_root_vel = torch.zeros(
        (1, 6), device=sim.device
    )

    def write_frame(t):
        full_q[:, joint_ids] = q_tensor[t:t+1]

        robot.write_root_link_pose_to_sim(
            root_pose[t:t+1]
        )

        robot.write_root_velocity_to_sim(
            zero_root_vel
        )

        # Kinematic playback: set velocities to zero.
        robot.write_joint_state_to_sim(
            full_q, zero_qd
        )

        # No sim.step() and no PD control.
        sim.forward()

        # Refresh articulation data buffers.
        robot.update(1.0 / fps)

        return (
            robot.data.body_link_pose_w[0, body_ids]
            .cpu().numpy().copy()
        )

    actual_positions = []
    actual_quaternions = []
    actual_joint_positions = []

    for t in range(len(q)):
        require(
            simulation_app.is_running(),
            "simulation stopped before validation completed"
        )

        pose = write_frame(t)

        actual_positions.append(pose[:, :3])
        actual_quaternions.append(pose[:, 3:7])

        actual_joint_positions.append(
            robot.data.joint_pos[0, joint_ids]
            .cpu().numpy().copy()
        )

        if t % 50 == 0:
            print(
                f"Validated frame {t}/{len(q)-1}",
                flush=True
            )

    actual_p = np.asarray(actual_positions)
    actual_q = np.asarray(actual_quaternions)
    actual_joints = np.asarray(actual_joint_positions)

    require(
        all(
            np.isfinite(x).all()
            for x in (actual_p, actual_q, actual_joints)
        ),
        "non-finite Isaac state"
    )

    pos_err = np.linalg.norm(
        actual_p - bp, axis=-1
    )

    rot_err = rotation_error_deg(
        actual_q, bq
    )

    # Ground alignment proxy based on the audited
    # URDF foot spheres and actual Isaac link poses.
    sole_z = []

    for t in range(len(q)):
        for name, rows in pads.items():
            col = bodies.index(name)

            for center, radius in rows:
                world = (
                    actual_p[t, col]
                    + rotate_vector(
                        actual_q[t, col], center
                    )
                )

                sole_z.append(
                    float(world[2] - radius)
                )

    metrics = {
        "mode": "kinematic",
        "frames": len(q),
        "fps": fps,
        "articulation_joints": len(robot.joint_names),
        "articulation_bodies": len(robot.body_names),
        "mapped_reference_bodies": len(body_ids),
        "mean_body_position_error_mm":
            float(pos_err.mean() * 1000),
        "max_body_position_error_mm":
            float(pos_err.max() * 1000),
        "mean_body_rotation_error_deg":
            float(rot_err.mean()),
        "max_body_rotation_error_deg":
            float(rot_err.max()),
        "max_joint_position_error_rad":
            float(np.abs(actual_joints - q).max()),
        "max_hard_limit_excess_rad":
            float(hard_excess.max()),
        "max_soft_limit_excess_rad":
            float(soft_excess.max()),
        "max_urdf_limit_difference_rad":
            float(np.abs(
                hard_limits - urdf_limits
            ).max()),
        "max_sole_ground_error_mm":
            float(np.max(np.abs(sole_z)) * 1000),
    }

    checks = {
        "position_fk":
            metrics["max_body_position_error_mm"] <= 1.0,
        "rotation_fk":
            metrics["max_body_rotation_error_deg"] <= 0.1,
        "joint_mapping":
            metrics["max_joint_position_error_rad"] <= 1e-5,
        "hard_limits":
            metrics["max_hard_limit_excess_rad"] <= 1e-5,
        "joint_limit_consistency":
            metrics["max_urdf_limit_difference_rad"] <= 1e-4,
        "ground_alignment":
            metrics["max_sole_ground_error_mm"] <= 3.0,
    }

    report = {
        "urdf_sha256": sha256(URDF),
        "motion_sha256": sha256(motion_path),
        "metrics": metrics,
        "checks": checks,
        "per_body": {
            name: {
                "max_position_error_mm":
                    float(pos_err[:, i].max() * 1000),
                "max_rotation_error_deg":
                    float(rot_err[:, i].max()),
            }
            for i, name in enumerate(bodies)
        },
        "passed": all(checks.values())
    }

    args.report.parent.mkdir(
        parents=True, exist_ok=True
    )

    args.report.write_text(
        json.dumps(report, indent=2)
    )

    print("\n=== ISAAC REFERENCE VERIFICATION ===")
    print(json.dumps(metrics, indent=2))

    print("\n=== ACCEPTANCE ===")

    for name, passed in checks.items():
        print(name, "PASS" if passed else "FAIL")

    print("\nWorst body position errors:")

    for i in np.argsort(
        pos_err.max(axis=0)
    )[-5:][::-1]:
        print(
            bodies[i],
            float(pos_err[:, i].max() * 1000),
            "mm"
        )

    print("Report:", args.report)

    require(
        report["passed"],
        "Isaac reference quality gate failed"
    )

    print("ISAAC REFERENCE VERIFICATION: PASS", flush=True)

    if args.preview:
        dt = 1.0 / (fps * args.speed)

        while simulation_app.is_running():
            for t in range(len(q)):
                if not simulation_app.is_running():
                    break

                begin = time.perf_counter()

                write_frame(t)
                sim.render()

                time.sleep(
                    max(
                        0.0,
                        dt - (time.perf_counter() - begin)
                    )
                )


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
