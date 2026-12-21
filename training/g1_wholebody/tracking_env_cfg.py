"""Single- and multi-motion tracking environment configuration."""

import os
from pathlib import Path

import isaaclab.sim as sim_utils

from isaaclab.assets import ArticulationCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass

from .observations import ACTOR_DIM, ACTION_DIM
from .critic_observations import CRITIC_DIM
from .domain_randomization import Sim2SimDRCfg


ROOT = Path(__file__).resolve().parents[2]

URDF = ROOT / "assets/urdf_local/g1_29dof.urdf"

if not URDF.is_file():
    raise FileNotFoundError(URDF)

# Force the frozen model rather than an external URDF.
os.environ["G1_URDF_PATH"] = str(URDF)

from g1_locomotion.assets.g1_explicit import (
    G1_EXPLICIT_V2_CFG,
)


@configclass
class MotionTrackingEnvCfg(DirectRLEnvCfg):

    decimation = 4

    # Slightly longer than the reference clip.
    # Reference completion is handled explicitly.
    episode_length_s = 5.2

    is_finite_horizon = False

    action_space = ACTION_DIM
    observation_space = ACTOR_DIM
    state_space = CRITIC_DIM

    sim: sim_utils.SimulationCfg = (
        sim_utils.SimulationCfg(
            dt=0.005,
            render_interval=4,
        )
    )

    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=4096,
        env_spacing=3.0,
        replicate_physics=True,
    )

    robot_cfg: ArticulationCfg = (
        G1_EXPLICIT_V2_CFG.replace(
            prim_path="/World/envs/env_.*/Robot"
        )
    )

    motion_file: str = str(
        ROOT / "motion/processed/squat_ik_v1.npz"
    )
    manifest_file: str | None = None
    sampler_mode: str | None = None
    sim2sim_dr: Sim2SimDRCfg | None = None

    action_scale: float = 0.25
    action_clip: float = 10.0

    uniform_rsi: bool = True
    randomize_heading: bool = True

    # Initial observation scales.
    base_ang_vel_scale: float = 0.2
    joint_vel_scale: float = 0.05
    reference_joint_vel_scale: float = 0.05
