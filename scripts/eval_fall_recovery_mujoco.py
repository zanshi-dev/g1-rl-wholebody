#!/usr/bin/env python3
"""Deterministic zero-assistance recovery evaluation at 500 Hz."""

import argparse
import json
import math
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
import onnxruntime as ort
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "training"))

from g1_locomotion.contracts import POLICY_JOINT_NAMES

from g1_wholebody.fall_recovery.asset_contract import (
    verify_recovery_assets,
    sha256_file,
    POOL_HASHES,
)

from g1_wholebody.fall_recovery.pose_pool import (
    POSTURES,
    gravity_from_quat,
    load_pose_pool,
    parse_postures,
)

from g1_wholebody.fall_recovery.export import (
    build_deployment_config,
)

from g1_wholebody.fall_recovery.observations import (
    ActorHistory,
    build_actor_frame,
    reset_action_from_pose,
    action_to_joint_target,
)


PHYSICS_DT = 0.002
POLICY_DT = 0.02
DECIMATION = 10
DURATION = 8.0
BETA = 0.6


def wilson_interval(success, count, z=1.95996398454):

    if not 0 <= success <= count:
        raise ValueError("Invalid success/count")

    if count == 0:
        return None

    p = success / count

    denominator = 1.0 + z * z / count

    center = (
        p + z * z / (2.0 * count)
    ) / denominator

    radius = (
        z * math.sqrt(
            p * (1.0 - p) / count
            + z * z / (4.0 * count * count)
        )
        / denominator
    )

    return [
        max(0.0, center - radius),
        min(1.0, center + radius),
    ]


def motor_bounds(qdot, effort, saturation, velocity):

    speed = qdot / velocity

    upper = np.minimum(
        np.maximum(saturation * (1.0 - speed), 0.0),
        effort,
    )

    lower = np.maximum(
        np.minimum(saturation * (-1.0 - speed), 0.0),
        -effort,
    )

    return lower, upper


def motor_torque(q, qdot, q_des, config):

    requested = (
        config["stiffness"] * (q_des - q)
        - config["damping"] * qdot
    )

    lower, upper = motor_bounds(
        qdot,
        config["effort_limit"],
        config["saturation_effort"],
        config["velocity_limit"],
    )

    return np.clip(requested, lower, upper)


def load_deploy_config(path, policy):

    config = yaml.safe_load(
        Path(path).read_text()
    )

    expected = build_deployment_config(ROOT)

    for key, value in expected.items():

        if config.get(key) != value:
            raise ValueError(
                f"Recovery deployment mismatch: {key}"
            )

    digest = sha256_file(policy)

    if config.get("policy_sha256") != digest:
        raise ValueError("Recovery ONNX hash mismatch")

    for name in (
        "default_joint_pos",
        "stiffness",
        "damping",
        "effort_limit",
        "saturation_effort",
        "velocity_limit",
    ):

        config[name] = np.asarray(
            config[name], dtype=np.float64
        )

    return config


def load_actor(path):

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1

    session = ort.InferenceSession(
        str(path),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )

    if (
        len(session.get_inputs()) != 1
        or session.get_inputs()[0].shape != [1, 466]
        or len(session.get_outputs()) != 1
        or session.get_outputs()[0].shape != [1, 29]
    ):
        raise ValueError("Invalid recovery ONNX dimensions")

    return session


def named_id(model, object_type, name):

    index = mj.mj_name2id(
        model, object_type, name
    )

    if index < 0:
        raise RuntimeError(f"Missing MuJoCo object: {name}")

    return index


class RecoverySimulation:

    def __init__(self, scene, actor, config):

        self.model = mj.MjModel.from_xml_path(
            str(scene)
        )

        self.data = mj.MjData(self.model)

        model = self.model

        if abs(model.opt.timestep - PHYSICS_DT) > 1e-12:
            raise RuntimeError("Expected frozen 500 Hz scene")

        if (model.nq, model.nv, model.nu) != (36, 35, 29):
            raise RuntimeError("Unexpected G1 model dimensions")

        self.actor = actor
        self.config = config

        self.pelvis = named_id(
            model, mj.mjtObj.mjOBJ_BODY, "pelvis"
        )

        free = np.flatnonzero(
            model.jnt_type == mj.mjtJoint.mjJNT_FREE
        )

        if (
            len(free) != 1
            or model.jnt_bodyid[free[0]] != self.pelvis
        ):
            raise RuntimeError("Unexpected floating base")

        root = int(free[0])

        self.root_q = int(model.jnt_qposadr[root])
        self.root_v = int(model.jnt_dofadr[root])

        self.joint_ids = np.asarray([
            named_id(
                model,
                mj.mjtObj.mjOBJ_JOINT,
                name,
            )
            for name in POLICY_JOINT_NAMES
        ])

        if not np.all(
            model.jnt_type[self.joint_ids]
            == mj.mjtJoint.mjJNT_HINGE
        ):
            raise RuntimeError("Non-hinge policy joint")

        self.q_ids = model.jnt_qposadr[self.joint_ids]
        self.v_ids = model.jnt_dofadr[self.joint_ids]

        actuator_ids = []

        for j in self.joint_ids:

            matches = np.flatnonzero(
                (
                    model.actuator_trntype
                    == mj.mjtTrn.mjTRN_JOINT
                )
                & (model.actuator_trnid[:, 0] == j)
            )

            if len(matches) != 1:
                raise RuntimeError("Invalid actuator mapping")

            actuator_ids.append(int(matches[0]))

        self.actuator_ids = np.asarray(actuator_ids)

        a = self.actuator_ids

        if (
            not np.all(
                model.actuator_dyntype[a]
                == mj.mjtDyn.mjDYN_NONE
            )
            or not np.all(
                model.actuator_gaintype[a]
                == mj.mjtGain.mjGAIN_FIXED
            )
            or not np.all(
                model.actuator_biastype[a]
                == mj.mjtBias.mjBIAS_NONE
            )
        ):
            raise RuntimeError("Expected direct torque actuators")

        self.gear = model.actuator_gear[a, 0]

        self.gain = model.actuator_gainprm[a, 0]

        self.transmission = self.gear * self.gain

        if np.any(np.abs(self.transmission) < 1e-12):
            raise RuntimeError("Invalid torque transmission")

        # Verify that native actuator limits cannot
        # silently invalidate the selected DC envelope.
        required_ctrl = (
            config["effort_limit"]
            / np.abs(self.transmission)
        )

        ctrl_limited = model.actuator_ctrllimited[a].astype(bool)

        ctrl_range = model.actuator_ctrlrange[a]

        if np.any(
            ctrl_limited
            & (
                (ctrl_range[:, 0] > -required_ctrl + 1e-6)
                | (ctrl_range[:, 1] < required_ctrl - 1e-6)
            )
        ):
            raise RuntimeError("Native control range too narrow")

        required_force = (
            config["effort_limit"] / np.abs(self.gear)
        )

        force_limited = (
            model.actuator_forcelimited[a].astype(bool)
        )

        force_range = model.actuator_forcerange[a]

        if np.any(
            force_limited
            & (
                (force_range[:, 0] > -required_force + 1e-6)
                | (force_range[:, 1] < required_force - 1e-6)
            )
        ):
            raise RuntimeError("Native actuator force range too narrow")

        self.history = ActorHistory(1)

        self.beta = torch.tensor(
            [[BETA]], dtype=torch.float32
        )

        self.default = torch.as_tensor(
            config["default_joint_pos"],
            dtype=torch.float32,
        ).reshape(1, 29)

        self.last_action = torch.zeros(1, 29)

        self.history_ids = torch.tensor([0])

        self.bad_warning_ids = [
            int(mj.mjtWarning.mjWARN_BADQPOS),
            int(mj.mjtWarning.mjWARN_BADQVEL),
            int(mj.mjtWarning.mjWARN_BADQACC),
            int(mj.mjtWarning.mjWARN_BADCTRL),
        ]

    def root_quaternion(self):

        return self.data.qpos[
            self.root_q + 3:self.root_q + 7
        ]

    def frame(self):

        data = self.data

        q = data.qpos[self.q_ids]
        qdot = data.qvel[self.v_ids]

        gravity = gravity_from_quat(
            self.root_quaternion()
        )

        # MuJoCo free-joint angular velocity uses
        # the local floating-base frame.
        angular = data.qvel[
            self.root_v + 3:self.root_v + 6
        ]

        def tensor(value):
            return torch.as_tensor(
                value.copy(), dtype=torch.float32
            ).reshape(1, -1)

        return build_actor_frame(
            tensor(angular),
            tensor(gravity),
            tensor(q),
            tensor(qdot),
            self.last_action,
            self.default,
        )

    def reset(self, sample):

        mj.mj_resetData(self.model, self.data)

        d = self.data

        d.qpos[self.root_q:self.root_q + 3] = (
            sample["root_pos"]
        )

        d.qpos[self.root_q + 3:self.root_q + 7] = (
            sample["root_quat_wxyz"]
        )

        d.qpos[self.q_ids] = sample["joint_pos"]

        d.qvel[:] = 0.0
        d.ctrl[:] = 0.0

        # Explicitly prohibit external assistance.
        d.xfrc_applied[:] = 0.0
        d.qfrc_applied[:] = 0.0

        mj.mj_forward(self.model, d)

        q = torch.as_tensor(
            sample["joint_pos"],
            dtype=torch.float32,
        ).reshape(1, 29)

        action, residual = reset_action_from_pose(
            q, self.default, self.beta
        )

        if residual.abs().max().item() > 1e-5:
            raise RuntimeError("Reset action reconstruction failed")

        self.last_action.copy_(action)

        self.history.reset(
            self.history_ids,
            self.frame(),
        )

    def infer_target(self):

        obs = self.history.observation(
            self.beta
        ).numpy()

        output = self.actor.run(
            None,
            {self.actor.get_inputs()[0].name: obs},
        )[0]

        if not np.isfinite(output).all():
            raise FloatingPointError("Nonfinite ONNX action")

        raw = torch.from_numpy(output)

        target, action = action_to_joint_target(
            raw,
            self.default,
            self.beta,
        )

        self.last_action.copy_(action)

        clip_count = int(
            (raw.abs() > 10.0).sum().item()
        )

        return target.numpy()[0], clip_count

    def contact_metrics(self):
        """Net body normal force, plus total per-contact force."""

        body_force = np.zeros(
            (self.model.nbody, 3),
            dtype=np.float64,
        )

        peak_point = 0.0

        wrench = np.zeros(6, dtype=np.float64)

        for i in range(self.data.ncon):

            contact = self.data.contact[i]

            if contact.efc_address < 0:
                continue

            mj.mj_contactForce(
                self.model, self.data, i, wrench
            )

            normal = contact.frame[:3] * wrench[0]

            body1 = self.model.geom_bodyid[contact.geom1]
            body2 = self.model.geom_bodyid[contact.geom2]

            body_force[body1] -= normal
            body_force[body2] += normal

            peak_point = max(
                peak_point,
                float(np.linalg.norm(wrench[:3])),
            )

        peak_body = float(
            np.linalg.norm(
                body_force[1:], axis=-1
            ).max()
        )

        return peak_body, peak_point

    def standing_state(self):

        d = self.data

        height = float(d.qpos[self.root_q + 2])

        gravity = gravity_from_quat(
            self.root_quaternion()
        )

        tilt = float(np.arccos(
            np.clip(-gravity[2], -1.0, 1.0)
        ))

        angular = np.linalg.norm(
            d.qvel[self.root_v + 3:self.root_v + 6]
        )

        horizontal = np.linalg.norm(
            d.qvel[self.root_v:self.root_v + 2]
        )

        stood = height >= 0.68 and tilt <= 0.25

        stable = (
            height >= 0.70
            and tilt <= 0.18
            and angular <= 0.35
            and horizontal <= 0.20
        )

        return stood, stable, height, tilt

    def run(self, sample):

        self.reset(sample)

        previous_torque = np.zeros(29)
        torque_rate_sq = 0.0

        peak_util = 0.0
        peak_contact = 0.0
        peak_contact_point = 0.0

        rise_time = None
        stable_ticks = 0

        ticks = 0
        clipped_actions = 0
        action_elements = 0

        maximum_height = float(
            self.data.qpos[self.root_q + 2]
        )

        failure = None

        warning_initial = {
            i: self.data.warning[i].number
            for i in self.bad_warning_ids
        }

        for _ in range(round(DURATION / POLICY_DT)):

            if ticks:
                self.history.append(self.frame())

            try:
                target, clipped = self.infer_target()
            except FloatingPointError:
                failure = "nonfinite_actor"
                break

            clipped_actions += clipped
            action_elements += 29

            for _ in range(DECIMATION):

                q = self.data.qpos[self.q_ids]
                qdot = self.data.qvel[self.v_ids]

                target_torque = motor_torque(
                    q, qdot, target, self.config
                )

                self.data.ctrl[self.actuator_ids] = (
                    target_torque / self.transmission
                )

                mj.mj_step(self.model, self.data)

                ticks += 1

                bad_warning = any(
                    self.data.warning[i].number
                    != warning_initial[i]
                    for i in self.bad_warning_ids
                )

                if (
                    bad_warning
                    or not np.isfinite(self.data.qpos).all()
                    or not np.isfinite(self.data.qvel).all()
                    or abs(
                        self.data.time - ticks * PHYSICS_DT
                    ) > 1e-6
                ):
                    failure = "invalid_physics"
                    break

                # Actual joint torque, not command torque.
                torque = self.data.qfrc_actuator[
                    self.v_ids
                ].copy()

                if not np.isfinite(torque).all():
                    failure = "nonfinite_torque"
                    break

                torque_rate_sq += np.square(
                    (torque - previous_torque)
                    / PHYSICS_DT
                ).sum()

                previous_torque = torque

                peak_util = max(
                    peak_util,
                    float(np.max(
                        np.abs(torque)
                        / self.config["effort_limit"]
                    )),
                )

                normal, point = self.contact_metrics()

                peak_contact = max(peak_contact, normal)

                peak_contact_point = max(
                    peak_contact_point, point
                )

                stood, stable, height, tilt = (
                    self.standing_state()
                )

                maximum_height = max(
                    maximum_height, height
                )

                if stood and rise_time is None:
                    rise_time = ticks * PHYSICS_DT

                stable_ticks = (
                    stable_ticks + 1 if stable else 0
                )

            if failure is not None:
                break

        full_duration = (
            failure is None
            and ticks == round(DURATION / PHYSICS_DT)
        )

        stand_success = (
            full_duration and rise_time is not None
        )

        stable_success = (
            full_duration
            and stable_ticks >= round(0.8 / PHYSICS_DT)
        )

        joint_error = np.abs(
            self.data.qpos[self.q_ids]
            - self.config["default_joint_pos"]
        )

        _, _, final_height, final_tilt = (
            self.standing_state()
        )

        def finite_or_none(value):
            value = float(value)
            return value if math.isfinite(value) else None

        return {
            "completed_8s": full_duration,
            "failure": failure,
            "stand_up_success": stand_success,
            "stable_standing": stable_success,
            "rise_time_s": rise_time,
            "sim_time_s": ticks * PHYSICS_DT,
            "max_pelvis_height_m": maximum_height,
            "final_pelvis_height_m": finite_or_none(final_height),
            "final_tilt_rad": finite_or_none(final_tilt),
            "final_stable_duration_s": stable_ticks * PHYSICS_DT,
            "peak_contact_force_n": peak_contact,
            "peak_contact_point_force_n": peak_contact_point,
            "torque_rate_rms_nms": float(np.sqrt(
                torque_rate_sq / max(ticks * 29, 1)
            )),
            "peak_torque_util": peak_util,
            "action_clip_ratio": (
                clipped_actions / max(action_elements, 1)
            ),
            "final_joint_err_to_loco_def_rad": finite_or_none(
                np.sqrt(np.mean(joint_error ** 2))
            ),
            "final_joint_max_err_rad": finite_or_none(
                joint_error.max()
            ),
        }


def summarize(rows):

    n = len(rows)

    stand = sum(row["stand_up_success"] for row in rows)
    stable = sum(row["stable_standing"] for row in rows)

    result = {
        "trials": n,
        "stand_success_count": stand,
        "stable_success_count": stable,
        "stand_success_rate": stand / n,
        "stable_success_rate": stable / n,
        "stand_wilson_95": wilson_interval(stand, n),
        "stable_wilson_95": wilson_interval(stable, n),
        "completed_8s_count": sum(
            row["completed_8s"] for row in rows
        ),
    }

    for key in (
        "rise_time_s",
        "peak_contact_force_n",
        "peak_contact_point_force_n",
        "torque_rate_rms_nms",
        "peak_torque_util",
        "final_joint_err_to_loco_def_rad",
    ):

        values = [
            row[key] for row in rows
            if row[key] is not None
            and (
                key != "rise_time_s"
                or row["stand_up_success"]
            )
        ]

        result[key + "_mean"] = (
            float(np.mean(values))
            if values else None
        )

        result[key + "_max"] = (
            float(np.max(values))
            if values else None
        )

    return result


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--policy", required=True, type=Path
    )

    parser.add_argument(
        "--config", required=True, type=Path
    )

    parser.add_argument(
        "--postures", default="all"
    )

    parser.add_argument(
        "--max-per-posture", type=int
    )

    parser.add_argument(
        "--json-out", required=True, type=Path
    )

    args = parser.parse_args()

    if (
        args.max_per_posture is not None
        and not 1 <= args.max_per_posture <= 100
    ):
        parser.error("--max-per-posture must be in [1,100]")

    torch.set_num_threads(1)

    postures = parse_postures(args.postures)

    assets = verify_recovery_assets(ROOT)

    pool = load_pose_pool("test", ROOT)

    config = load_deploy_config(
        args.config, args.policy
    )

    actor = load_actor(args.policy)

    sim = RecoverySimulation(
        assets["scene"], actor, config
    )

    rows = []

    for name in postures:

        posture_id = POSTURES.index(name)

        indices = np.flatnonzero(
            pool["posture_id"] == posture_id
        )

        if args.max_per_posture is not None:
            indices = indices[:args.max_per_posture]

        for index in indices:

            sample = {
                key: value[index]
                for key, value in pool.items()
            }

            result = sim.run(sample)

            result["sample_id"] = int(index)
            result["posture"] = name

            rows.append(result)

            print(
                f"{name} | sample={index} | "
                f"stand={result['stand_up_success']} | "
                f"stable={result['stable_standing']} | "
                f"height={result['final_pelvis_height_m']} | "
                f"failure={result['failure']}",
                flush=True,
            )

    report = {
        "schema_version": 1,
        "engine": "mujoco",
        "mujoco_version": mj.__version__,
        "policy_sha256": sha256_file(args.policy),
        "deploy_sha256": sha256_file(args.config),
        "test_pool_sha256": POOL_HASHES["test"],
        "test_pool_seed": 9001,
        "physics_dt": PHYSICS_DT,
        "policy_dt": POLICY_DT,
        "duration_s": DURATION,
        "beta": BETA,
        "assist_force_n": 0.0,
        "postures": list(postures),
        "max_per_posture": args.max_per_posture,
        "contact_force_definition": "peak_net_body_normal",
        "torque_util_definition": "absolute_torque_over_rated_effort",
        "summary": summarize(rows),
        "per_posture": {
            name: summarize([
                row for row in rows
                if row["posture"] == name
            ])
            for name in postures
        },
        "trials": rows,
    }

    args.json_out.parent.mkdir(
        parents=True, exist_ok=True
    )

    args.json_out.write_text(
        json.dumps(report, indent=2, allow_nan=False)
        + "\n"
    )

    print(json.dumps(
        report["per_posture"], indent=2
    ))

    print("REPORT:", args.json_out)


if __name__ == "__main__":
    main()
