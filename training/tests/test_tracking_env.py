import sys
from importlib.util import find_spec, module_from_spec
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch


MOTION = Path(__file__).resolve().parents[2] / "motion/processed/squat_ik_v1.npz"


@pytest.fixture
def env_class(monkeypatch):
    class DirectRLEnvStub:
        def __init__(self, cfg, render_mode=None, **kwargs):
            self.cfg = cfg
            self.device = "cpu"
            self.num_envs = len(cfg.scene.env_origins)
            self.scene = cfg.scene
            self.robot = cfg.robot
            self.step_dt = 0.02
            self.max_episode_length = 260
            self.episode_length_buf = torch.zeros(self.num_envs, dtype=torch.long)

        def _reset_idx(self, env_ids):
            self.episode_length_buf[env_ids] = 0

        def close(self):
            pass

    for name, attrs in {
        "isaaclab": {"__path__": []},
        "isaaclab.sim": {},
        "isaaclab.assets": {"Articulation": object},
        "isaaclab.envs": {"DirectRLEnv": DirectRLEnvStub},
        "g1_wholebody.tracking_env_cfg": {"MotionTrackingEnvCfg": object},
    }.items():
        stub = ModuleType(name)
        vars(stub).update(attrs)
        monkeypatch.setitem(sys.modules, name, stub)

    spec = find_spec("g1_wholebody.tracking_env")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.MotionTrackingEnv


@pytest.fixture
def cfg():
    with np.load(MOTION, allow_pickle=False) as motion:
        joint_names = tuple(motion["joint_names"])
        body_names = tuple(motion["body_names"])

    return SimpleNamespace(
        motion_file=MOTION,
        scene=SimpleNamespace(env_origins=torch.tensor([
            [0., 0., 0.], [3., 0., 0.], [0., -3., 0.], [3., -3., 0.],
        ])),
        robot=SimpleNamespace(
            joint_names=joint_names,
            body_names=body_names,
            data=SimpleNamespace(
                default_joint_pos=torch.zeros(4, 29),
                joint_pos=torch.zeros(4, 29),
                joint_vel=torch.zeros(4, 29),
                soft_joint_pos_limits=torch.tensor([-2., 2.]).expand(4, 29, 2),
            ),
            write_root_link_pose_to_sim=Mock(),
            write_root_link_velocity_to_sim=Mock(),
            write_joint_state_to_sim=Mock(),
            set_joint_position_target=Mock(),
        ),
        action_scale=0.25,
        action_clip=10.0,
        uniform_rsi=True,
        randomize_heading=True,
        base_ang_vel_scale=0.2,
        joint_vel_scale=0.05,
        reference_joint_vel_scale=0.05,
    )


def test_completed_and_timed_out_episodes_truncate(env_class, cfg):
    env = env_class(cfg)
    final_frame = env.motion.num_frames - 1
    env.frame_ids[:] = torch.tensor([final_frame, final_frame, 0, 0])
    env.episode_length_buf[[1, 2]] = env.max_episode_length - 1
    env.robot.data.joint_vel[1, 0] = torch.nan
    env._actual_state = env._target_state

    terminated, truncated = env._get_dones()

    assert terminated.tolist() == [False, True, False, False]
    assert truncated.tolist() == [True, False, True, False]
    assert env.last_failed.tolist() == [False, True, False, False]
    assert env.last_completed.tolist() == [True, False, False, False]


def test_rewards_scale_total_and_nonfinite_penalty_only(env_class, cfg):
    env = env_class(cfg)
    env._actual_state = env._target_state
    env.last_action[1] = 1.0
    env.robot.data.joint_pos[2, 0] = torch.nan

    reward = env._get_rewards()

    penalty = -0.03 * 29
    torch.testing.assert_close(
        reward, torch.tensor([5.5, 5.5 + penalty, -5.5, 5.5]) * env.step_dt
    )
    torch.testing.assert_close(
        env.last_reward_terms["action_rate"], torch.tensor([0., penalty, 0., 0.])
    )
    torch.testing.assert_close(
        env.last_reward_terms["anchor_position"], torch.ones(env.num_envs)
    )
    assert env.nonfinite_reward.tolist() == [False, False, True, False]


def test_rsi_centers_offset_reference_at_reset(env_class, cfg):
    env = env_class(cfg)
    env_ids = torch.tensor([1, 3])
    frames = torch.tensor([62, 125])
    env.motion.sample_start_frames = Mock(return_value=frames)
    env.motion.body_pos_w[..., :2] += torch.tensor([4., -3.])
    env.motion.body_pos_w[frames, env.motion.anchor_id, :2] = torch.tensor([4., -3.])

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        env._reset_idx(env_ids)

    pose = env.robot.write_root_link_pose_to_sim.call_args.args[0]
    torch.testing.assert_close(env.start_frame_ids[env_ids], frames)
    assert (env.alignment[env_ids, 3].abs() > 0.1).all()
    torch.testing.assert_close(
        pose[:, :2], cfg.scene.env_origins[env_ids, :2], atol=0, rtol=0
    )
    torch.testing.assert_close(
        env._target_state().pos[env_ids, 0], pose[:, :3], atol=1e-5, rtol=0
    )


@pytest.mark.parametrize("required", [9.0, 10.0, 11.0])
def test_reference_action_range_at_initialization(env_class, cfg, tmp_path, caplog, required):
    with np.load(MOTION, allow_pickle=False) as motion:
        data = dict(motion)

    # The final frame and the second environment's default set the peak.
    data["joint_pos"][:] = 0.0
    cfg.robot.data.default_joint_pos[1, 0] = 0.25
    data["joint_pos"][-1, 0] = 0.25 - required * cfg.action_scale
    cfg.motion_file = tmp_path / "action_range.npz"
    np.savez(cfg.motion_file, **data)

    if required > cfg.action_clip:
        with pytest.raises(ValueError, match=r"11.*exceeding action_clip=10"):
            env_class(cfg)
    else:
        env = env_class(cfg)
        assert env.reference_max_required_action == required
        assert "above 85% of action_clip=10" in caplog.text
