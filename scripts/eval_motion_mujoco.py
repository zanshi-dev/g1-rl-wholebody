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
    batch_report,
    evaluate,
    evaluation_parser,
    parse_evaluation_args,
    write_report,
)
from g1_wholebody.motion_reference import POLICY_JOINT_NAMES, load_motion_clips
from g1_wholebody.rewards import BodyState, TRACK_BODY_NAMES, quat_conjugate, quat_rotate


PHYSICS_DT = 0.002
DECIMATION = 10
SCENE = ROOT / "assets/g1/scene_29dof.xml"
SOFT_LIMIT_FACTOR = 0.9
SUPPORT_FORCE_N = 20.0
RELEASE_FORCE_N = 5.0
CONTACT_DWELL_STEPS = round(0.060 / PHYSICS_DT)


def motor_torques(raw, joint_vel, effort_limit, saturation_effort, velocity_limit):
    lower, upper = dc_motor_effort_bounds(joint_vel, effort_limit, saturation_effort, velocity_limit)
    saturated = ((raw > 0) & (raw >= upper)) | ((raw < 0) & (raw <= lower))
    return raw.clamp(min=lower, max=upper), saturated


def _runs(values):
    edges = np.r_[0, np.flatnonzero(values[1:] != values[:-1]) + 1, len(values)]
    return zip(edges[:-1], edges[1:])


def _verified_contacts(raw):
    """Accept changes that last 60 ms and date them to their original onset."""
    verified = np.empty_like(raw)
    for foot in range(2):
        state = False
        for start, end in _runs(raw[:, foot]):
            if end - start >= CONTACT_DWELL_STEPS:
                state = raw[start, foot]
            verified[start:end, foot] = state
    return verified


class ContactAudit:
    def __init__(self):
        self.samples = []
        self.reference = []
        self.state = np.zeros(2, dtype=bool)
        self.steps = self.flight = self.switches = self.hops = 0
        self.reference_steps = self.matches = 0

    def sample(self, normal, reference=None):
        self.state = np.where(self.state, normal > RELEASE_FORCE_N, normal >= SUPPORT_FORCE_N)
        self.samples.append(self.state)
        if reference is not None:
            self.reference.append(reference)

    def finish_trial(self):
        if self.samples:
            stance = _verified_contacts(np.stack(self.samples))
            mode = stance @ [1, 2]  # 0 flight, 1 left, 2 right, 3 double support
            self.steps += len(mode)
            self.flight += int((mode == 0).sum())
            phases = []
            for start, end in _runs(mode):
                if end - start >= CONTACT_DWELL_STEPS and (not phases or phases[-1] != mode[start]):
                    phases.append(mode[start])
            single = [state for state in phases if state in (1, 2)]
            self.switches += sum(int(a != b) for a, b in zip(single, single[1:]))
            self.hops += sum(int((a, b, c) == (3, 0, 3)) for a, b, c in zip(phases, phases[1:], phases[2:]))
            if self.reference:
                expected = _verified_contacts(np.stack(self.reference))
                self.reference_steps += len(expected)
                self.matches += int((expected == stance[:len(expected)]).all(axis=1).sum())
        self.samples.clear()
        self.reference.clear()
        self.state.fill(False)

    def summarize(self):
        self.finish_trial()
        return {
            "verified_alternating_switches": self.switches,
            "synchronous_complete_hops": self.hops,
            "double_flight_ratio": self.flight / max(1, self.steps),
            "contact_physics_steps": self.steps,
            "reference_contact_agreement": self.matches / max(1, self.reference_steps),
            "reference_contact_samples": self.reference_steps,
        }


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
        self.audit = ContactAudit()
        self.reference_support = None
        self.contact_step = 0

    def set_reference(self, motion):
        """Project reference sole heights and vertical velocities onto the physics clock."""
        feet = [motion.body_names.index(f"{side}_ankle_roll_link") for side in ("left", "right")]
        pads = [np.flatnonzero((self.model.geom_bodyid == foot)
                               & (self.model.geom_type == mj.mjtGeom.mjGEOM_SPHERE)) for foot in self.feet]
        centers = torch.as_tensor(np.stack([self.model.geom_pos[ids] for ids in pads]), dtype=torch.float32)
        radii = torch.as_tensor(np.stack([self.model.geom_size[ids, 0] for ids in pads]), dtype=torch.float32)
        offsets = quat_rotate(motion.body_quat_w[:, feet, None], centers[None])
        offsets[..., 2] -= radii
        lowest = offsets[..., 2].argmin(dim=-1, keepdim=True)
        sole_offset = offsets.gather(2, lowest[..., None].expand(-1, -1, -1, 3)).squeeze(2)
        sole_height = motion.body_pos_w[:, feet, 2] + sole_offset[..., 2]
        sole_vel_z = motion.body_lin_vel_w[:, feet, 2] + torch.linalg.cross(
            motion.body_ang_vel_w[:, feet], sole_offset, dim=-1
        )[..., 2]
        frame_times = np.arange(motion.num_frames) * CONTROL_DT
        physics_times = np.arange(1, (motion.num_frames - 1) * DECIMATION + 1) * PHYSICS_DT
        height = np.stack([np.interp(physics_times, frame_times, foot) for foot in sole_height.numpy().T], axis=1)
        vertical = np.stack([np.interp(physics_times, frame_times, foot) for foot in sole_vel_z.numpy().T], axis=1)
        # Same geometric stance thresholds as the frozen suite's cleaner.
        self.reference_support = (height <= 0.015) & (np.abs(vertical) <= 0.15)
        self.hardware = HardwareMetrics()
        self.audit = ContactAudit()

    def reset(self, root_pose, root_velocity, q, qdot):
        self.audit.finish_trial()
        self.contact_step = 0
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
        reference = None if self.reference_support is None else self.reference_support[self.contact_step]
        self.audit.sample(normal, reference)
        self.contact_step += 1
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
    motions = load_motion_clips(args.manifest or args.motion)
    if DECIMATION * PHYSICS_DT != CONTROL_DT:
        raise RuntimeError("MuJoCo must run at 500 Hz with 50 Hz policy control")
    engine = MujocoMotion(config)
    actor = OnnxActor(args.policy)
    results = {}
    for name, motion in motions.items():
        engine.set_reference(motion)
        result = evaluate(engine, config, motion, actor, args)
        result.update(engine.hardware.summarize())
        result.update(engine.audit.summarize())
        results[name] = result
    report = batch_report(results) if args.manifest is not None else next(iter(results.values()))
    write_report(report, args.json_out)


if __name__ == "__main__":
    main()
