#!/usr/bin/env python3
"""Evaluate a motion tracking ONNX actor in the repository's 500 Hz MuJoCo scene."""

import sys
from pathlib import Path

import mujoco as mj
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))

from g1_locomotion.assets.dc_motor_math import dc_motor_effort_bounds
from g1_wholebody.evaluation import (
    CONTROL_DT,
    DeploymentConfig,
    OnnxActor,
    evaluate,
    evaluation_parser,
    parse_evaluation_args,
    write_report,
)
from g1_wholebody.motion_reference import MotionReference, POLICY_JOINT_NAMES
from g1_wholebody.rewards import BodyState, TRACK_BODY_NAMES, quat_conjugate, quat_rotate


PHYSICS_DT = 0.002
DECIMATION = 10
SCENE = ROOT / "assets/g1/scene_29dof.xml"
SOFT_LIMIT_FACTOR = 0.9
SUPPORT_FORCE_N = 20.0


def motor_torques(raw, joint_vel, effort_limit, saturation_effort, velocity_limit):
    lower, upper = dc_motor_effort_bounds(joint_vel, effort_limit, saturation_effort, velocity_limit)
    saturated = ((raw > 0) & (raw >= upper)) | ((raw < 0) & (raw <= lower))
    return raw.clamp(min=lower, max=upper), saturated


class HardwareMetrics:
    def __init__(self):
        self.previous_torque = None
        self.rate_sum_sq = 0.0
        self.rate_samples = 0
        self.peak_util = 0.0
        self.saturated_samples = 0
        self.joint_samples = 0
        self.power_sum = 0.0
        self.physics_steps = 0
        self.grf_sum = np.zeros(2)
        self.slip_sum = 0.0
        self.slip_samples = 0

    def sample_motors(self, torque, joint_vel, limits, saturated):
        if self.previous_torque is not None:
            rate = (torque - self.previous_torque) / PHYSICS_DT
            self.rate_sum_sq += rate.square().sum().item()
            self.rate_samples += torque.numel()
        self.previous_torque = torque
        self.peak_util = max(self.peak_util, (torque.abs() / limits).max().item())
        self.saturated_samples += saturated.sum().item()
        self.joint_samples += torque.numel()
        self.power_sum += (torque * joint_vel).abs().sum().item()
        self.physics_steps += 1

    def summarize(self):
        left, right = self.grf_sum
        return {
            "torque_rate_rms_nms": float(np.sqrt(self.rate_sum_sq / max(1, self.rate_samples))),
            "peak_torque_util": self.peak_util,
            "all_torque_sat_ratio": self.saturated_samples / max(1, self.joint_samples),
            "mech_power_w": self.power_sum / max(1, self.physics_steps),
            "foot_slip_mps": self.slip_sum / max(1, self.slip_samples),
            "left_right_grf_si_pct": float(200.0 * abs(left - right) / (left + right)) if left + right else 0.0,
        }


class MujocoMotion:
    def __init__(self, config):
        self.model = model = mj.MjModel.from_xml_path(str(SCENE))
        self.data = mj.MjData(model)
        model.opt.timestep = PHYSICS_DT

        self.body_ids = np.array([model.body(name).id for name in TRACK_BODY_NAMES])
        root_joint = model.body("pelvis").jntadr[0]
        if model.jnt_type[root_joint] != mj.mjtJoint.mjJNT_FREE:
            raise ValueError("pelvis must have a free joint")
        self.root_qpos = model.jnt_qposadr[root_joint]
        self.root_dof = model.jnt_dofadr[root_joint]

        joint_ids = np.array([model.joint(name).id for name in POLICY_JOINT_NAMES])
        self.qpos_ids = model.jnt_qposadr[joint_ids]
        self.dof_ids = model.jnt_dofadr[joint_ids]
        motor_ids = []
        for joint_id in joint_ids:
            matches = np.flatnonzero((model.actuator_trnid[:, 0] == joint_id)
                                     & (model.actuator_trntype == mj.mjtTrn.mjTRN_JOINT))
            if len(matches) != 1:
                raise ValueError(f"expected one torque motor for joint {model.joint(joint_id).name}")
            motor_ids.append(matches[0])
        self.motor_ids = motors = np.asarray(motor_ids)

        ctrl_bounds = model.actuator_ctrlrange[motors]
        force_bounds = model.actuator_forcerange[motors]
        joint_bounds = model.jnt_actfrcrange[joint_ids]
        limit = np.minimum.reduce([
            np.where(model.actuator_ctrllimited[motors], np.minimum(-ctrl_bounds[:, 0], ctrl_bounds[:, 1]), np.inf),
            np.where(model.actuator_forcelimited[motors], np.minimum(-force_bounds[:, 0], force_bounds[:, 1]), np.inf),
            np.where(model.jnt_actfrclimited[joint_ids], np.minimum(-joint_bounds[:, 0], joint_bounds[:, 1]), np.inf),
        ])
        if not np.isfinite(limit).all() or (limit <= 0).any():
            raise ValueError("the scene must define finite positive motor torque limits")
        self.effort_limit = torch.from_numpy(limit)
        self.stiffness = torch.from_numpy(config.stiffness)
        self.damping = torch.from_numpy(config.damping)
        self.saturation_effort = torch.from_numpy(config.saturation_effort)
        self.velocity_limit = torch.from_numpy(config.velocity_limit)

        hard_limits = model.jnt_range[joint_ids]
        center = hard_limits.mean(axis=1, keepdims=True)
        limits = center + SOFT_LIMIT_FACTOR * (hard_limits - center)
        self.soft_joint_limits = torch.tensor(limits[None], dtype=torch.float32)

        self.floor = model.geom("floor").id
        self.feet = [model.body(f"{side}_ankle_roll_link").id for side in ("left", "right")]
        self.foot_geoms = {}
        for geom, body in enumerate(model.geom_bodyid):
            while body > 0 and body not in self.feet:
                body = model.body_parentid[body]
            if body in self.feet:
                self.foot_geoms[geom] = self.feet.index(body)
        self.hardware = HardwareMetrics()

    def reset(self, root_pose, root_velocity, q, qdot):
        mj.mj_resetData(self.model, self.data)
        self.data.qpos[self.root_qpos:self.root_qpos + 7] = root_pose[0].numpy()
        self.data.qvel[self.root_dof:self.root_dof + 3] = root_velocity[0, :3].numpy()
        # A MuJoCo free joint stores translation velocity in world coordinates
        # and angular velocity in the rotating body frame.
        angular_body = quat_rotate(quat_conjugate(root_pose[:, 3:]), root_velocity[:, 3:])
        self.data.qvel[self.root_dof + 3:self.root_dof + 6] = angular_body[0].numpy()
        self.data.qpos[self.qpos_ids] = q[0].numpy()
        self.data.qvel[self.dof_ids] = qdot[0].numpy()
        mj.mj_forward(self.model, self.data)
        self.hardware.previous_torque = None

    def sample(self):
        velocities = np.empty((len(self.body_ids), 6))
        for body, velocity in zip(self.body_ids, velocities):
            # XBODY measures at the link frame instead of the inertial COM frame.
            mj.mj_objectVelocity(self.model, self.data, mj.mjtObj.mjOBJ_XBODY, body, velocity, 0)
        actual = BodyState(
            pos=torch.tensor(self.data.xpos[self.body_ids][None], dtype=torch.float32),
            quat=torch.tensor(self.data.xquat[self.body_ids][None], dtype=torch.float32),
            lin_vel=torch.tensor(velocities[None, :, 3:], dtype=torch.float32),
            ang_vel=torch.tensor(velocities[None, :, :3], dtype=torch.float32),
        )
        q = torch.tensor(self.data.qpos[self.qpos_ids][None], dtype=torch.float32)
        qdot = torch.tensor(self.data.qvel[self.dof_ids][None], dtype=torch.float32)
        return actual, q, qdot

    def sample_feet(self):
        normal = np.zeros(2)
        wrench = np.empty(6)
        for i, contact in enumerate(self.data.contact):
            if contact.geom1 == self.floor:
                foot = self.foot_geoms.get(contact.geom2)
            elif contact.geom2 == self.floor:
                foot = self.foot_geoms.get(contact.geom1)
            else:
                continue
            if foot is not None:
                mj.mj_contactForce(self.model, self.data, i, wrench)
                normal[foot] += max(0.0, wrench[0])

        self.hardware.grf_sum += normal
        velocity = np.empty(6)
        for foot in np.flatnonzero(normal >= SUPPORT_FORCE_N):
            mj.mj_objectVelocity(self.model, self.data, mj.mjtObj.mjOBJ_XBODY, self.feet[foot], velocity, 0)
            self.hardware.slip_sum += float(np.hypot(*velocity[3:5]))
            self.hardware.slip_samples += 1

    def advance(self, position_target):
        target = position_target[0].to(dtype=torch.float64)
        for _ in range(DECIMATION):
            q = torch.from_numpy(self.data.qpos[self.qpos_ids])
            qdot = torch.from_numpy(self.data.qvel[self.dof_ids])
            raw = self.stiffness * (target - q) - self.damping * qdot
            torque, saturated = motor_torques(
                raw, qdot, self.effort_limit, self.saturation_effort, self.velocity_limit,
            )
            self.data.ctrl[self.motor_ids] = torque.numpy()
            expected_time = self.data.time + PHYSICS_DT
            mj.mj_step(self.model, self.data)
            if (abs(self.data.time - expected_time) > 1e-10
                    or not np.isfinite(self.data.qpos).all() or not np.isfinite(self.data.qvel).all()):
                # MuJoCo can automatically reset its clock after an invalid physics step.
                return False
            mj.mj_forward(self.model, self.data)
            self.hardware.sample_motors(torque, qdot, self.effort_limit, saturated)
            self.sample_feet()
        return True


def main(argv=None):
    args = parse_evaluation_args(evaluation_parser(__doc__), argv)
    config = DeploymentConfig.load(args.config)
    motion = MotionReference(args.motion)
    if DECIMATION * PHYSICS_DT != CONTROL_DT:
        raise RuntimeError("MuJoCo must run at 500 Hz with 50 Hz policy control")
    engine = MujocoMotion(config)
    report = evaluate(engine, config, motion, OnnxActor(args.policy), args)
    report.update(engine.hardware.summarize())
    write_report(report, args.json_out)


if __name__ == "__main__":
    main()
