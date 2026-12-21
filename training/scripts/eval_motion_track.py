#!/usr/bin/env python3
"""Evaluate a motion tracking ONNX actor in Isaac Lab with no exploration noise."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training"))

from g1_wholebody.evaluation import (
    CONTROL_DT,
    SEED,
    DeploymentConfig,
    OnnxActor,
    evaluate,
    evaluation_parser,
    parse_evaluation_args,
    write_report,
)
from g1_wholebody.motion_reference import MotionReference
from g1_wholebody.rewards import BodyState


class IsaacMotion:
    def __init__(self, env):
        self.env = env
        if abs(env.step_dt - CONTROL_DT) > 1e-9:
            raise ValueError("Isaac Lab motion evaluation requires 50 Hz policy control")
        self.soft_joint_limits = env.robot.data.soft_joint_pos_limits[:, env.policy_ids].cpu()

    def reset(self, root_pose, root_velocity, q, qdot):
        env = self.env
        # Keep the actuator randomization reproducible across trials. Initial
        # perturbations are drawn independently by the common rollout.
        env.reset(seed=SEED)
        device = env.device
        order = env.native_from_policy
        env.robot.write_root_link_pose_to_sim(root_pose.to(device))
        env.robot.write_root_link_velocity_to_sim(root_velocity.to(device))
        env.robot.write_joint_state_to_sim(q.to(device)[:, order], qdot.to(device)[:, order])
        env.scene.write_data_to_sim()
        env.sim.forward()
        env.scene.update(dt=env.physics_dt)

    def sample(self):
        actual = self.env._actual_state()
        data = self.env.robot.data
        ids = self.env.policy_ids
        return (
            BodyState(actual.pos.cpu(), actual.quat.cpu(), actual.lin_vel.cpu(), actual.ang_vel.cpu()),
            data.joint_pos[:, ids].cpu(),
            data.joint_vel[:, ids].cpu(),
        )

    def advance(self, position_target):
        env = self.env
        env.position_targets.copy_(position_target.to(env.device))
        # Step the normal physics hooks without DirectRLEnv's automatic episode
        # reset, so the evaluator can measure the actual last frame.
        for _ in range(env.cfg.decimation):
            env._apply_action()
            env.scene.write_data_to_sim()
            env.sim.step(render=False)
            env.scene.update(dt=env.physics_dt)
        return True


def main(argv=None):
    from isaaclab.app import AppLauncher

    parser = evaluation_parser(__doc__)
    AppLauncher.add_app_launcher_args(parser)
    parser.set_defaults(headless=True)
    args = parse_evaluation_args(parser, argv)
    config = DeploymentConfig.load(args.config)
    motion = MotionReference(args.motion)
    actor = OnnxActor(args.policy)
    launcher = AppLauncher(args)
    try:
        from g1_wholebody.tracking_env import MotionTrackingEnv
        from g1_wholebody.tracking_env_cfg import MotionTrackingEnvCfg

        cfg = MotionTrackingEnvCfg()
        cfg.scene.num_envs = 1
        cfg.sim.device = args.device
        cfg.seed = SEED
        cfg.motion_file = str(args.motion)
        cfg.uniform_rsi = False
        cfg.randomize_heading = False
        env = MotionTrackingEnv(cfg)
        try:
            report = evaluate(IsaacMotion(env), config, motion, actor, args)
            write_report(report, args.json_out)
        finally:
            env.close()
    finally:
        launcher.app.close()


if __name__ == "__main__":
    main()
