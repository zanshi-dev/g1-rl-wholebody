"""Independent Phase 2 fall recovery environment configuration."""

from hashlib import sha256
from pathlib import Path

import isaaclab.sim as sim_utils

from isaaclab.assets import ArticulationCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass

from g1_locomotion.assets.g1_explicit import (
    G1_EXPLICIT_V2_CFG,
)

from .observations import (
    ACTION_DIM,
    ACTOR_OBS_DIM,
    ACTION_SCALE,
    ACTION_CLIP,
    BETA_MIN,
    BETA_MAX,
    STEP_DT,
)

ROOT = Path(__file__).resolve().parents[3]

RECOVERY_URDF = (
    ROOT / "assets/urdf_local/g1_29dof_recovery.urdf"
)

RECOVERY_URDF_SHA256 = (
    "53cc00afd0dda9123264f8d3a953044fc18"
    "e69c37b27535c6bf4c23d9b043113"
)

TRAIN_POOL = ROOT / "data/fall_poses/train_pool_v1.npz"

BASELINE_DEPLOY = (
    ROOT / "policies/v2_baseline_v2_seed42/params/deploy.yaml"
)

PHYSICS_DT = 0.005
DECIMATION = 4

CRITIC_OBS_DIM = 481

assert abs(PHYSICS_DT * DECIMATION - STEP_DT) < 1e-12


def make_recovery_robot_cfg():
    if not RECOVERY_URDF.is_file():
        raise FileNotFoundError(
            f"{RECOVERY_URDF}; run scripts/build_recovery_assets.py"
        )

    actual = sha256(RECOVERY_URDF.read_bytes()).hexdigest()

    if actual != RECOVERY_URDF_SHA256:
        raise ValueError(
            f"Recovery URDF SHA-256 mismatch: {actual}"
        )

    # Independent copy; do not mutate the Phase 1 config.
    return G1_EXPLICIT_V2_CFG.replace(
        prim_path="/World/envs/env_.*/Robot",
        spawn=G1_EXPLICIT_V2_CFG.spawn.replace(
            asset_path=str(RECOVERY_URDF),
            replace_cylinders_with_capsules=False,
            activate_contact_sensors=True,
        ),
    )


@configclass
class FallRecoveryEnvCfg(DirectRLEnvCfg):

    decimation = DECIMATION
    episode_length_s = 8.0
    is_finite_horizon = False

    action_space = ACTION_DIM
    observation_space = ACTOR_OBS_DIM
    state_space = CRITIC_OBS_DIM

    sim: sim_utils.SimulationCfg = sim_utils.SimulationCfg(
        dt=PHYSICS_DT,
        render_interval=DECIMATION,
    )

    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=4096,
        env_spacing=4.0,
        replicate_physics=True,
    )

    robot_cfg: ArticulationCfg = make_recovery_robot_cfg()

    contact_sensor: ContactSensorCfg = ContactSensorCfg(
        prim_path="/World/envs/env_.*/Robot/.*",
        update_period=0.0,
        history_length=DECIMATION,
        track_air_time=False,
    )

    train_pool_file: str = str(TRAIN_POOL)
    baseline_deploy_file: str = str(BASELINE_DEPLOY)

    postures: str = "supine"
    critic_mode: str = "multi"

    action_scale: float = ACTION_SCALE
    action_clip: float = ACTION_CLIP

    beta_min: float = BETA_MIN
    beta_max: float = BETA_MAX

    # Episode-constant vertical assistance curriculum.
    initial_pull_force_n: float = 200.0
    pull_force_decrement_n: float = 20.0
    pull_force_fade_height: float = 0.55
    pull_force_zero_height: float = 0.70

    curriculum_success_threshold: float = 0.70
    curriculum_window_size: int = 256

    # Sim2Sim domain randomization.
    enable_dr: bool = True

    ground_friction_range: tuple[float, float] = (
        0.6, 1.2
    )

    torso_mass_delta_range: tuple[float, float] = (
        -1.0, 2.0
    )

    # Noise in physical units before observation scaling.
    actor_ang_vel_noise: float = 0.10
    actor_gravity_noise: float = 0.03
    actor_joint_pos_noise: float = 0.01
    actor_joint_vel_noise: float = 0.20

    # No observation noise on beta or last_action.
    # Critic uses a separate clean history.

    # Recovery success thresholds.
    stand_height: float = 0.68
    stand_tilt: float = 0.25

    stable_height: float = 0.70
    stable_tilt: float = 0.18
    stable_ang_vel: float = 0.35
    stable_xy_vel: float = 0.20
    stable_duration_s: float = 0.80
