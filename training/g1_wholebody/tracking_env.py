"""Direct RL environment for G1 whole-body motion tracking."""

import torch

import isaaclab.sim as sim_utils

from isaaclab.assets import Articulation
from isaaclab.envs import DirectRLEnv

from .motion_reference import (
    MotionReference,
    POLICY_JOINT_NAMES,
    ReferenceActionRangeError,
)

from .observations import (
    build_actor_terms,
    pack_actor_terms,
    yaw_quat,
    quat_conjugate,
    quat_mul,
)

from .rewards import (
    BodyState,
    body_indices,
    select_body_state,
    align_reference,
    tracking_reward,
    failure_mask,
    quat_rotate,
)

from .critic_observations import build_critic_obs
from .tracking_env_cfg import MotionTrackingEnvCfg


class MotionTrackingEnv(DirectRLEnv):

    cfg: MotionTrackingEnvCfg

    def __init__(
        self,
        cfg,
        render_mode=None,
        **kwargs,
    ):
        super().__init__(cfg, render_mode, **kwargs)

        self.motion = MotionReference(
            cfg.motion_file, device=self.device
        )

        names = tuple(self.robot.joint_names)

        if (
            len(names) != 29
            or set(names) != set(POLICY_JOINT_NAMES)
        ):
            raise RuntimeError("Robot joint contract mismatch")

        self.policy_ids = torch.tensor(
            [names.index(n) for n in POLICY_JOINT_NAMES],
            device=self.device,
            dtype=torch.long,
        )

        self.native_from_policy = torch.argsort(
            self.policy_ids
        )

        self.robot_body_ids = body_indices(
            self.robot.body_names, self.device
        )

        self.reference_body_ids = body_indices(
            self.motion.body_names, self.device
        )

        self.default_joint_pos = (
            self.robot.data.default_joint_pos[
                :, self.policy_ids
            ].clone()
        )

        try:
            self.reference_max_required_action = self.motion.validate_action_range(
                self.default_joint_pos, cfg.action_scale, cfg.action_clip
            )
        except ReferenceActionRangeError:
            self.close()
            raise

        N = self.num_envs

        self.frame_ids = torch.zeros(
            N, dtype=torch.long, device=self.device
        )

        self.start_frame_ids = self.frame_ids.clone()

        self.alignment = yaw_quat(
            torch.zeros(N, device=self.device)
        )

        self.translation = self.scene.env_origins.clone()

        self.last_action = torch.zeros(
            N, 29, device=self.device
        )

        self.previous_action = self.last_action.clone()

        self.position_targets = (
            self.default_joint_pos.clone()
        )

        self.last_failed = torch.zeros(
            N, device=self.device, dtype=torch.bool
        )

        self.last_completed = self.last_failed.clone()

        self.nonfinite_reward = self.last_failed.clone()

        self.gravity_w = torch.zeros(
            N, 3, device=self.device
        )

        self.gravity_w[:, 2] = -1.0

        self.obs_scales = {
            "base_ang_vel": cfg.base_ang_vel_scale,
            "joint_vel_rel": cfg.joint_vel_scale,
            "qdot_ref_preview": cfg.reference_joint_vel_scale,
        }

        self.last_reward_terms = {}

    def _setup_scene(self):
        self.robot = Articulation(self.cfg.robot_cfg)

        ground = sim_utils.GroundPlaneCfg()

        ground.func("/World/ground", ground)

        self.scene.clone_environments(
            copy_from_source=False
        )

        if self.device == "cpu":
            self.scene.filter_collisions(
                global_prim_paths=["/World/ground"]
            )

        self.scene.articulations["robot"] = self.robot

        light = sim_utils.DomeLightCfg(
            intensity=2000.0,
            color=(0.75, 0.75, 0.75),
        )

        light.func("/World/Light", light)

    def _pre_physics_step(self, actions):
        self.previous_action.copy_(self.last_action)

        self.last_action.copy_(
            actions.clamp(
                -self.cfg.action_clip,
                self.cfg.action_clip,
            )
        )

        self.position_targets = (
            self.default_joint_pos
            + self.cfg.action_scale * self.last_action
        )

        # A single reference advance per RL action.
        self.frame_ids.add_(1)

        self.frame_ids.clamp_(
            max=self.motion.num_frames - 1
        )

    def _apply_action(self):
        self.robot.set_joint_position_target(
            self.position_targets[:, self.native_from_policy]
        )

    def _actual_state(self):
        pose = self.robot.data.body_link_pose_w[
            :, self.robot_body_ids
        ]

        velocity = self.robot.data.body_link_vel_w[
            :, self.robot_body_ids
        ]

        return BodyState(
            pos=pose[..., :3],
            quat=pose[..., 3:7],
            lin_vel=velocity[..., :3],
            ang_vel=velocity[..., 3:6],
        )

    def _target_state(self):
        frame = self.motion.frame(self.frame_ids)

        state = select_body_state(
            frame, self.reference_body_ids
        )

        return align_reference(
            state,
            self.alignment,
            self.translation,
        )

    def _get_observations(self):
        data = self.robot.data

        # Ideal inertial-sensor proxy in simulation.
        # Not a real torso IMU hardware adapter.
        pelvis_quat = data.root_link_quat_w

        pelvis_inv = quat_conjugate(pelvis_quat)

        gravity_b = quat_rotate(
            pelvis_inv,
            self.gravity_w,
        )

        q_ref, qdot_ref = self.motion.preview(
            self.frame_ids
        )

        terms = build_actor_terms(
            base_ang_vel=data.root_link_ang_vel_b,

            projected_gravity=gravity_b,

            joint_pos=data.joint_pos[
                :, self.policy_ids
            ],

            joint_vel=data.joint_vel[
                :, self.policy_ids
            ],

            default_joint_pos=self.default_joint_pos,

            last_action=self.last_action,

            q_ref_preview=q_ref,
            qdot_ref_preview=qdot_ref,

            pelvis_quat=pelvis_quat,

            reference_quat=self.motion.anchor_quat(
                self.frame_ids
            ),

            alignment=self.alignment,
        )

        actor = pack_actor_terms(
            terms, scales=self.obs_scales
        )

        # Simulator ground truth is isolated to Critic.
        critic = build_critic_obs(
            actor,
            self._actual_state(),
            self._target_state(),
            ground_z=self.scene.env_origins[:, 2],
        )

        return {
            "policy": actor,
            "critic": critic,
        }

    def _get_rewards(self):
        data = self.robot.data

        reward, terms = tracking_reward(
            actual=self._actual_state(),
            target=self._target_state(),

            joint_pos=data.joint_pos[
                :, self.policy_ids
            ],

            soft_joint_limits=data.soft_joint_pos_limits[
                :, self.policy_ids
            ],

            action=self.last_action,
            previous_action=self.previous_action,
        )

        self.last_reward_terms = terms

        # Preserve evidence of non-finite rewards.
        self.nonfinite_reward = ~torch.isfinite(reward)

        return torch.where(
            self.nonfinite_reward,
            torch.full_like(reward, -5.5),
            reward,
        ) * self.step_dt

    def _get_dones(self):
        failed = failure_mask(
            self._actual_state(),
            self._target_state(),
            ground_z=self.scene.env_origins[:, 2],
        )

        data = self.robot.data

        failed |= ~torch.isfinite(
            data.joint_pos
        ).all(dim=-1)

        failed |= ~torch.isfinite(
            data.joint_vel
        ).all(dim=-1)

        completed = (
            self.frame_ids >= self.motion.num_frames - 1
        ) & (~failed)

        terminated = failed

        truncated = completed | (
            (self.episode_length_buf >= self.max_episode_length - 1)
            & (~failed)
        )

        self.last_failed = failed
        self.last_completed = completed

        return terminated, truncated

    def _reset_idx(self, env_ids):
        if env_ids is None:
            env_ids = torch.arange(
                self.num_envs, device=self.device
            )

        super()._reset_idx(env_ids)

        N = len(env_ids)

        if self.cfg.uniform_rsi:
            frames = self.motion.sample_start_frames(N)
        else:
            frames = torch.zeros(
                N, device=self.device, dtype=torch.long
            )

        self.frame_ids[env_ids] = frames
        self.start_frame_ids[env_ids] = frames

        reference = self.motion.frame(frames)

        if self.cfg.randomize_heading:
            yaw = (
                2.0 * torch.pi
                * torch.rand(N, device=self.device)
                - torch.pi
            )
        else:
            yaw = torch.zeros(N, device=self.device)

        rotation = yaw_quat(yaw)

        anchor_id = self.motion.anchor_id

        ref_root_pos = reference["body_pos_w"][
            :, anchor_id
        ]

        ref_root_quat = reference["body_quat_w"][
            :, anchor_id
        ]

        ref_xy0 = ref_root_pos.clone()
        ref_xy0[:, 2] = 0.0
        aligned_xy0 = quat_rotate(rotation, ref_xy0)
        env_origins = self.scene.env_origins[env_ids]

        root_pos = (
            quat_rotate(rotation, ref_root_pos)
            - aligned_xy0
            + env_origins
        )

        root_quat = quat_mul(
            rotation, ref_root_quat
        )

        root_lin_vel = quat_rotate(
            rotation,
            reference["body_lin_vel_w"][:, anchor_id],
        )

        root_ang_vel = quat_rotate(
            rotation,
            reference["body_ang_vel_w"][:, anchor_id],
        )

        self.alignment[env_ids] = rotation
        self.translation[env_ids] = env_origins - aligned_xy0

        self.robot.write_root_link_pose_to_sim(
            torch.cat((root_pos, root_quat), dim=-1),
            env_ids=env_ids,
        )

        self.robot.write_root_link_velocity_to_sim(
            torch.cat(
                (root_lin_vel, root_ang_vel), dim=-1
            ),
            env_ids=env_ids,
        )

        q = reference["joint_pos"]
        qdot = reference["joint_vel"]

        self.robot.write_joint_state_to_sim(
            q[:, self.native_from_policy],
            qdot[:, self.native_from_policy],
            env_ids=env_ids,
        )

        # Initialize action history near the reference
        # rather than jumping to the nominal standing pose.
        initial_action = (
            q - self.default_joint_pos[env_ids]
        ) / self.cfg.action_scale

        initial_action = initial_action.clamp(
            -self.cfg.action_clip,
            self.cfg.action_clip,
        )

        self.last_action[env_ids] = initial_action

        self.previous_action[env_ids] = initial_action

        self.position_targets[env_ids] = (
            self.default_joint_pos[env_ids]
            + initial_action * self.cfg.action_scale
        )

        self.robot.set_joint_position_target(
            self.position_targets[
                env_ids
            ][:, self.native_from_policy],
            env_ids=env_ids,
        )
