"""Framework-independent observation layout, ordering and deployment constants."""

SDK_JOINT_NAMES = (
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
)
# p -> s，来自 Day 1 导出配置。显式指定 Policy 序，不依赖 PhysX 的内部排列。
JOINT_IDS_MAP = (0, 6, 12, 1, 7, 13, 2, 8, 14, 3, 9, 15, 22, 4, 10, 16, 23, 5, 11,
                 17, 24, 18, 25, 19, 26, 20, 27, 21, 28)
POLICY_JOINT_NAMES = tuple(SDK_JOINT_NAMES[s] for s in JOINT_IDS_MAP)
JOINT_DIM = len(POLICY_JOINT_NAMES)
POLICY_TERMS = (
    ("base_ang_vel", 3, 0.2),
    ("projected_gravity", 3, 1.0),
    ("velocity_commands", 3, 1.0),
    ("joint_pos_rel", JOINT_DIM, 1.0),
    ("joint_vel_rel", JOINT_DIM, 0.05),
    ("last_action", JOINT_DIM, 1.0),
)
HISTORY = 5
LATEST_DIM = sum(dim for _, dim, _ in POLICY_TERMS)
POLICY_DIM = HISTORY * LATEST_DIM
HEIGHT_SHAPE = (11, 9)
HEIGHT_DIM = HEIGHT_SHAPE[0] * HEIGHT_SHAPE[1]
HEIGHT_CENTER = HEIGHT_DIM // 2
DR_NAMES = ("mass_delta", "com_dx", "com_dy", "com_dz", "friction", "kp_scale", "kd_scale",
            "push_dvx", "push_dvy", "push_dvz")
DR_NOMINAL = (0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0)
CRITIC_DIM = LATEST_DIM + 3 + 2 + HEIGHT_DIM + len(DR_NAMES)
ESTIMATOR_GT_DIM = 3
ACTION_SCALE = 0.25
COMMAND_START = ((-0.3, 0.5), (-0.2, 0.2), (-0.5, 0.5))
COMMAND_MAX = ((-0.8, 1.2), (-0.5, 0.5), (-1.0, 1.0))
COMMAND_AXES = ("lin_vel_x", "lin_vel_y", "ang_vel_z")

COMMAND_MAX_V2 = ((-0.8, 1.5), (-0.5, 0.5), (-1.2, 1.2))
AMP_KEY_BODIES = ("left_ankle_roll_link", "right_ankle_roll_link",
                  "left_wrist_yaw_link", "right_wrist_yaw_link")
AMP_STATE_DIM = JOINT_DIM * 2 + len(AMP_KEY_BODIES) * 3 + 3 + 3 + 1  # 77
DR_NAMES_V2 = DR_NAMES + ("joint_coulomb", "joint_viscous", "armature_scale")
DR_NOMINAL_V2 = DR_NOMINAL + (0.0, 0.0, 1.0)
CRITIC_DIM_V2 = LATEST_DIM + 3 + 2 + HEIGHT_DIM + len(DR_NAMES_V2)
VERIFIED_G1_URDF_SHA256 = "e1dc89366bf96aa33ba4ef211884f6d81320ddd2ac6f8b1ad82986e64008be31"


def joint_mirror_map(joint_names) -> tuple[tuple[int, ...], tuple[float, ...]]:
    names = tuple(joint_names)
    index = {name: i for i, name in enumerate(names)}
    if len(index) != len(names):
        raise ValueError("joint names must be distinct")
    opposite = tuple("right_" + name[5:] if name.startswith("left_")
                     else "left_" + name[6:] if name.startswith("right_") else name for name in names)
    # XZ 反射下旋转轴为轴向量，绕 X/Z 的角度反号，绕 Y 的角度保持。
    signs = tuple(-1.0 if "_roll_" in name or "_yaw_" in name else 1.0 for name in names)
    return tuple(index[name] for name in opposite), signs


POLICY_MIRROR_PERM, POLICY_MIRROR_SIGN = joint_mirror_map(POLICY_JOINT_NAMES)
SDK_MIRROR_PERM, SDK_MIRROR_SIGN = joint_mirror_map(SDK_JOINT_NAMES)
LIN_VEL_MIRROR_SIGN = (1.0, -1.0, 1.0)
ANG_VEL_MIRROR_SIGN = (-1.0, 1.0, -1.0)
GRAVITY_MIRROR_SIGN = (1.0, -1.0, 1.0)
CMD_MIRROR_SIGN = (1.0, -1.0, -1.0)
AMP_KEY_MIRROR_PERM = (1, 0, 3, 2)
KEY_POS_MIRROR_SIGN = (1.0, -1.0, 1.0)
DR_MIRROR_NEGATE_INDICES = (2, 8)  # com_dy, push_dvy
