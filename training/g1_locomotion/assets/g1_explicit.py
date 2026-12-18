"""29-DoF URDF and four explicit, delayed PD motor groups."""

import os
from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators import DelayedPDActuatorCfg
from isaaclab.assets import ArticulationCfg

from g1_locomotion.contracts import SDK_JOINT_NAMES

from .delayed_dc_motor import DelayedDCMotorActuatorCfg

UNITREE_ROS_DIR = Path(os.environ.get("UNITREE_ROS_DIR", "/root/sj-tmp/work/unitree_ros")).expanduser()
G1_URDF = UNITREE_ROS_DIR / "robots/g1_description/g1_29dof_rev_1_0.urdf"


def motor(joints, effort, speed, stiffness, damping, *, armature=0.01):
    # effort_limit 限制显式 PD 输出，effort_limit_sim 同时设置 PhysX 硬限幅。
    return DelayedPDActuatorCfg(
        joint_names_expr=joints, effort_limit=effort, effort_limit_sim=effort,
        velocity_limit_sim=speed, stiffness=stiffness, damping=damping,
        armature=armature, min_delay=0, max_delay=2,
    )


_hip_and_yaw = [name for name in SDK_JOINT_NAMES if "_hip_pitch_" in name or "_hip_yaw_" in name or name == "waist_yaw_joint"]
_hip_roll_and_knee = [name for name in SDK_JOINT_NAMES if "_hip_roll_" in name or "_knee_" in name]
_wrist = [name for name in SDK_JOINT_NAMES if "_wrist_pitch_" in name or "_wrist_yaw_" in name]
_other = [name for name in SDK_JOINT_NAMES if name not in _hip_and_yaw + _hip_roll_and_knee + _wrist]
_parallel = [name for name in _other if "_ankle_" in name or name in ("waist_roll_joint", "waist_pitch_joint")]

# 以 armature 保守下界计，在 5 ms 物理步和最大 Kd 缩放 1.15 下保持 Kd*dt/I_eff < 2。
_waist_armature = 0.02
_knee_armature = 0.015

G1_EXPLICIT_CFG = ArticulationCfg(
    spawn=sim_utils.UrdfFileCfg(
        asset_path=str(G1_URDF),
        fix_base=False,
        activate_contact_sensors=True,
        replace_cylinders_with_capsules=True,
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0, damping=0),
        ),
        # 与 Unitree 29-DoF URDF 使用的 UnitreeUrdfFileCfg 对齐。
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=4,
        ),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False, retain_accelerations=False,
            linear_damping=0.0, angular_damping=0.0, max_linear_velocity=1000.0,
            max_angular_velocity=1000.0, max_depenetration_velocity=1.0,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.8),
        joint_pos={
            ".*_hip_pitch_joint": -0.1, ".*_knee_joint": 0.3, ".*_ankle_pitch_joint": -0.2,
            ".*_shoulder_pitch_joint": 0.3, "left_shoulder_roll_joint": 0.25, "right_shoulder_roll_joint": -0.25,
            ".*_elbow_joint": 0.97, "left_wrist_roll_joint": 0.15, "right_wrist_roll_joint": -0.15,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        "N7520-14.3": motor(
            _hip_and_yaw, 88.0, 32.0,
            {name: 200.0 if name == "waist_yaw_joint" else 100.0 for name in _hip_and_yaw},
            {name: 5.0 if name == "waist_yaw_joint" else 2.0 for name in _hip_and_yaw},
            armature={name: _waist_armature if name == "waist_yaw_joint" else 0.01 for name in _hip_and_yaw},
        ),
        "N7520-22.5": motor(
            _hip_roll_and_knee, {name: 139.0 if "_knee_" in name else 88.0 for name in _hip_roll_and_knee},
            20.0, {name: 150.0 if "_knee_" in name else 100.0 for name in _hip_roll_and_knee},
            {name: 4.0 if "_knee_" in name else 2.0 for name in _hip_roll_and_knee},
            armature={name: _knee_armature if "_knee_" in name else 0.01 for name in _hip_roll_and_knee},
        ),
        "N5020-16": motor(
            _other, {name: 50.0 if name in _parallel else 25.0 for name in _other}, 37.0, 40.0,
            {name: 5.0 if name.startswith("waist_") else 2.0 if "_ankle_" in name else 1.0 for name in _other},
            armature={name: _waist_armature if name.startswith("waist_") else 0.01 for name in _other},
        ),
        "W4010-25": motor(_wrist, 5.0, 22.0, 40.0, 1.0),
    },
)

G1_URDF_V2 = Path(os.environ.get("G1_URDF_PATH") or
                  UNITREE_ROS_DIR / "robots/g1_description/g1_29dof.urdf").expanduser()

# 从 v1 解析每个关节的名义增益与转子惯量，v2 仅重新划分硬件组。
_v1_motor_by_joint = {
    name: group for group in G1_EXPLICIT_CFG.actuators.values() for name in group.joint_names_expr
}


def _v2_motor(joints, effort, speed, coulomb, viscous):
    gains = {}
    for field in ("stiffness", "damping", "armature"):
        gains[field] = {}
        for name in joints:
            nominal = getattr(_v1_motor_by_joint[name], field)
            gains[field][name] = nominal[name] if isinstance(nominal, dict) else nominal
    return DelayedDCMotorActuatorCfg(
        joint_names_expr=joints, effort_limit=effort, effort_limit_sim=effort, velocity_limit=speed,
        velocity_limit_sim=speed, saturation_effort=1.2 * effort,
        coulomb_friction_range=coulomb, viscous_friction_range=viscous,
        # 摩擦由显式执行器计算，PhysX 不重复施加同类关节摩擦。
        friction=0.0, dynamic_friction=0.0, viscous_friction=0.0,
        **gains,
    )


_hip_roll = [name for name in _hip_roll_and_knee if "_hip_roll_" in name]
_knees = [name for name in _hip_roll_and_knee if "_knee_" in name]
_arms = [name for name in _other if name not in _parallel]

G1_EXPLICIT_V2_CFG = G1_EXPLICIT_CFG.replace(
    spawn=G1_EXPLICIT_CFG.spawn.replace(asset_path=str(G1_URDF_V2)),
    actuators={
        "N7520-14.3": _v2_motor(_hip_and_yaw + _hip_roll, 88.0, 32.0, (0.05, 0.35), (0.01, 0.08)),
        "N7520-22.5": _v2_motor(_knees, 139.0, 20.0, (0.05, 0.40), (0.01, 0.08)),
        "N5020-16-parallel": _v2_motor(_parallel, 50.0, 37.0, (0.03, 0.25), (0.01, 0.06)),
        "N5020-16-arm": _v2_motor(_arms, 25.0, 37.0, (0.03, 0.20), (0.01, 0.05)),
        "W4010-25": _v2_motor(_wrist, 5.0, 22.0, (0.01, 0.08), (0.005, 0.03)),
    },
)
