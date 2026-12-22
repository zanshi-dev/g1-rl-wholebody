#!/usr/bin/env python3
"""Independent PhysX recovery collision qualification."""

import argparse
import json
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training"))

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()

parser.add_argument(
    "--case",
    choices=("nominal", "left", "right"),
    required=True,
)

parser.add_argument("--json-out", type=Path, required=True)

# Only used if the importer renames a palm collision.
# The exact path must first be verified from the USD inventory.
parser.add_argument("--palm-path", default=None)

AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(headless=True)

from g1_wholebody.fall_recovery.isaac_process import (
    isaac_session,
    parse_args,
    run_supervised,
)


def verify(on_close):
    import torch

    import omni.usd

    from pxr import Usd, UsdPhysics

    import isaaclab.sim as sim_utils

    from isaaclab.assets import Articulation
    from isaaclab.sensors import ContactSensor, ContactSensorCfg

    from g1_wholebody.fall_recovery.asset_contract import (
        ASSET_HASHES,
        verify_recovery_assets,
    )

    from g1_wholebody.fall_recovery.env_cfg import (
        PHYSICS_DT,
        make_recovery_robot_cfg,
    )

    verify_recovery_assets(ROOT)

    report["asset_hashes"] = ASSET_HASHES
    report["physics_dt"] = PHYSICS_DT

    sim = sim_utils.SimulationContext(
        sim_utils.SimulationCfg(
            dt=PHYSICS_DT,
            device=args.device,
        )
    )

    def cleanup_simulation():
        """Release simulation resources before closing Kit."""

        import gc
        import omni.physx

        print("CLEANUP: collect scene entities", flush=True)

        gc.collect()

        # Match the installed DirectRLEnv.close() lifecycle.
        if sim.cfg.create_stage_in_memory:

            print("CLEANUP: detach PhysX stage", flush=True)

            omni.physx.get_physx_simulation_interface().detach_stage()

            print("CLEANUP: stop simulation", flush=True)
            sim.stop()

            print("CLEANUP: clear simulation", flush=True)
            sim.clear()

        print("CLEANUP: clear callbacks", flush=True)
        sim.clear_all_callbacks()

        print("CLEANUP: clear SimulationContext instance", flush=True)
        sim.clear_instance()

        print("CLEANUP: simulation completed", flush=True)

    on_close(cleanup_simulation)

    ground = sim_utils.GroundPlaneCfg()

    ground.physics_material = sim_utils.RigidBodyMaterialCfg(
        static_friction=1.0,
        dynamic_friction=1.0,
        friction_combine_mode="multiply",
    )

    ground.func("/World/ground", ground)

    robot_cfg = make_recovery_robot_cfg().replace(
        prim_path="/World/Robot"
    )

    robot = Articulation(robot_cfg)

    stage = omni.usd.get_context().get_stage()

    root = stage.GetPrimAtPath("/World/Robot")

    if not root.IsValid():
        raise RuntimeError("Robot USD prim missing")

    def collision_prims():
        return [
            prim
            for prim in Usd.PrimRange(root)
            if prim.HasAPI(UsdPhysics.CollisionAPI)
        ]

    def rigid_owner(prim):
        current = prim

        while current.IsValid():

            if current.HasAPI(UsdPhysics.RigidBodyAPI):
                return str(current.GetPath())

            current = current.GetParent()

        return None

    # Diagnostic-only USD overrides.
    # Do not save or modify the imported asset.
    with Usd.EditContext(stage, stage.GetSessionLayer()):

        # Expand instanceable geometry for individual collision
        # overrides, without editing the source USD.
        for _ in range(16):

            instances = [
                p for p in Usd.PrimRange(root)
                if p.IsInstance()
            ]

            if not instances:
                break

            for prim in instances:
                prim.SetInstanceable(False)

        colliders = collision_prims()

        if not colliders:
            raise RuntimeError("No robot collision prims found")

        inventory = []

        for prim in colliders:

            enabled = UsdPhysics.CollisionAPI(
                prim
            ).GetCollisionEnabledAttr().Get()

            inventory.append({
                "path": str(prim.GetPath()),
                "type": prim.GetTypeName(),
                "rigid_body": rigid_owner(prim),
                "enabled": bool(enabled),
            })

        report["colliders"] = inventory

        print("=== IMPORTED COLLIDERS ===", flush=True)

        for item in inventory:
            print(item, flush=True)

        if args.case == "nominal":

            sensor_path = "/World/Robot/.*"

        else:

            marker = f"{args.case}_rubber_hand"

            if args.palm_path is not None:

                candidates = [
                    p for p in colliders
                    if str(p.GetPath()) == args.palm_path
                ]

            else:

                candidates = [
                    p for p in colliders
                    if marker in str(p.GetPath()).lower()
                ]

            if len(candidates) != 1:
                raise RuntimeError(
                    f"Expected exactly one {marker} collider; "
                    f"found {len(candidates)}. "
                    "Inspect USD inventory before selecting a path."
                )

            palm = candidates[0]
            owner = rigid_owner(palm)

            if owner is None:
                raise RuntimeError("Palm rigid body missing")

            if args.case not in owner.lower():
                raise RuntimeError("Palm body side mismatch")

            if not any(
                key in owner.lower()
                for key in ("wrist_yaw", "rubber_hand", "palm")
            ):
                raise RuntimeError(
                    f"Unexpected palm owner: {owner}"
                )

            original_enabled = UsdPhysics.CollisionAPI(
                palm
            ).GetCollisionEnabledAttr().Get()

            if not original_enabled:
                raise RuntimeError(
                    "Palm collision disabled in imported asset"
                )

            report["palm_collision_path"] = str(palm.GetPath())
            report["palm_body_path"] = owner

            for prim in colliders:

                UsdPhysics.CollisionAPI(
                    prim
                ).GetCollisionEnabledAttr().Set(
                    prim.GetPath() == palm.GetPath()
                )

            active = [
                str(p.GetPath())
                for p in colliders
                if UsdPhysics.CollisionAPI(
                    p
                ).GetCollisionEnabledAttr().Get()
            ]

            report["active_robot_colliders"] = active

            if active != [str(palm.GetPath())]:
                raise RuntimeError("Palm isolation failed")

            sensor_path = owner

    sensor = ContactSensor(
        ContactSensorCfg(
            prim_path=sensor_path,
            update_period=0.0,
            history_length=0,
            track_air_time=False,
        )
    )

    sim.reset()

    report["joint_names"] = list(robot.joint_names)
    report["body_names"] = list(robot.body_names)
    report["sensor_body_names"] = list(sensor.body_names)

    if len(robot.joint_names) != 29:
        raise RuntimeError("Unexpected articulation DOF count")

    q = robot.data.default_joint_pos.clone()
    qdot = torch.zeros_like(q)

    pose = robot.data.default_root_state[:, :7].clone()

    root_velocity = torch.zeros(
        (1, 6), device=robot.device
    )

    report["nominal_joint_pos"] = (
        q[0].detach().cpu().tolist()
    )

    def place(height):

        pose[:, 2] = height

        robot.write_root_link_pose_to_sim(pose)

        robot.write_root_link_velocity_to_sim(
            root_velocity
        )

        robot.write_joint_state_to_sim(q, qdot)

        robot.reset()
        sensor.reset()

        robot.set_joint_position_target(q)

    def step():

        robot.write_data_to_sim()

        sim.step(render=False)

        robot.update(PHYSICS_DT)
        sensor.update(PHYSICS_DT)

        forces = sensor.data.net_forces_w.clone()

        if not torch.isfinite(forces).all():
            raise FloatingPointError(
                "Nonfinite PhysX contact force"
            )

        if not torch.isfinite(
            robot.data.root_link_pose_w
        ).all():
            raise FloatingPointError(
                "Nonfinite root pose"
            )

        return forces

    if args.case == "nominal":

        # Robot remains far above the ground.
        # Any detected force comes from self-contact.
        place(2.0)

        peak = 0.0

        for _ in range(10):

            forces = step()

            value = torch.linalg.vector_norm(
                forces, dim=-1
            ).max().item()

            peak = max(peak, value)

        report["peak_body_net_contact_force_n"] = peak
        report["threshold_n"] = 0.1

        if peak > 0.1:
            raise RuntimeError(
                f"Unexpected nominal contact force: {peak} N"
            )

    else:

        if len(sensor.body_names) != 1:
            raise RuntimeError(
                "Expected exactly one sensed rigid body"
            )

        # Deterministic 5 mm vertical approach.
        # Reset velocities and pose before each physics step.
        # Only the selected palm can contact the ground.

        hit = None
        peak_z = 0.0

        for i in range(301):

            height = 1.2 - i * 0.005

            place(height)

            forces = step()

            force = forces[0, 0]

            force_z = float(force[2].item())

            peak_z = max(peak_z, force_z)

            if force_z > 1.0:

                hit = {
                    "root_height_m": height,
                    "force_w_n": (
                        force.detach().cpu().tolist()
                    ),
                    "vertical_force_n": force_z,
                    "approach_steps": i + 1,
                }

                break

        report["contact"] = hit
        report["peak_vertical_force_n"] = peak_z

        if hit is None:
            raise RuntimeError(
                "No positive palm support force detected"
            )

    report["status"] = "PASS"


def main():

    global args, report

    args = parse_args(parser)

    if args is None:
        return

    report = {
        "schema_version": 1,
        "case": args.case,
        "status": "BLOCKED",
    }

    with isaac_session(args) as on_close:

        try:
            verify(on_close)

        except BaseException as error:

            report["status"] = "BLOCKED"
            report["error"] = (
                f"{type(error).__name__}: {error}"
            )

            raise

        finally:

            import faulthandler

            faulthandler.dump_traceback_later(
                30, repeat=False
            )

            args.json_out.parent.mkdir(
                parents=True, exist_ok=True
            )

            args.json_out.write_text(
                json.dumps(
                    report, indent=2, allow_nan=False
                ) + "\n",
                encoding="utf-8",
            )

            print(
                "STATUS:", report["status"],
                flush=True,
            )

            print(
                "REPORT:", args.json_out,
                flush=True,
            )


if __name__ == "__main__":
    raise SystemExit(run_supervised(main))
