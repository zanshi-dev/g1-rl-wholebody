"""HoST-style recovery environment with explicit successor states."""

import xml.etree.ElementTree as ET
from pathlib import Path

import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.envs import DirectRLEnv
from isaaclab.sensors import ContactSensor

from g1_locomotion.contracts import POLICY_JOINT_NAMES
from g1_locomotion.assets.dc_motor_math import (
    dc_motor_effort_bounds,
)

from .asset_contract import (
    ROOT,
    verify_recovery_assets,
)
from .env_cfg import FallRecoveryEnvCfg
from .pose_pool import RecoveryPosePool
from .deploy_contract import (
    load_frozen_baseline_deploy,
    joint_permutation,
)
from .observations import (
    ActorHistory,
    ACTION_SCALE,
    ACTION_CLIP,
    BETA_MIN,
    BETA_MAX,
    build_actor_frame,
    sample_beta,
    action_to_joint_target,
    reset_action_from_pose,
)
from .critic_observations import build_critic_obs
from .rewards import (
    RecoveryRewardState,
    RewardConfig,
    compute_recovery_rewards,
    tilt_from_gravity,
)
from .curriculum import PullForceConfig, PullForceCurriculum
from .episode import (
    LockedAssistance,
    episode_done_masks,
    successor_snapshot,
)


FEET = ("left_ankle_roll_link", "right_ankle_roll_link")


def quat_conjugate(q):
    return torch.cat((q[..., :1], -q[..., 1:]), dim=-1)


def quat_rotate(q, v):
    xyz = q[..., 1:]
    t = 2.0 * torch.cross(xyz, v, dim=-1)
    return v + q[..., :1] * t + torch.cross(xyz, t, dim=-1)


def head_center_in_torso(urdf):
    """Head COM expressed in the torso frame.

    The frozen URDF has a fixed, zero-rotation head joint.
    This survives fixed-joint merging by the URDF importer.
    """
    tree = ET.parse(urdf).getroot()

    joint = tree.find("joint[@name='head_joint']")
    head = tree.find("link[@name='head_link']")

    if joint is None or head is None:
        raise RuntimeError("Head geometry contract missing")

    if (
        joint.attrib["type"] != "fixed"
        or joint.find("parent").attrib["link"] != "torso_link"
    ):
        raise RuntimeError("Unexpected head joint")

    origin = joint.find("origin")

    xyz = [
        float(v)
        for v in origin.get("xyz", "0 0 0").split()
    ]

    rpy = [
        float(v)
        for v in origin.get("rpy", "0 0 0").split()
    ]

    if any(abs(v) > 1e-9 for v in rpy):
        raise RuntimeError("Unexpected head joint rotation")

    inertial = head.find("inertial/origin")

    if inertial is None:
        raise RuntimeError("Head inertial center missing")

    com = [
        float(v)
        for v in inertial.get("xyz", "0 0 0").split()
    ]

    return [a + b for a, b in zip(xyz, com)]


class FallRecoveryEnv(DirectRLEnv):

    cfg: FallRecoveryEnvCfg

    def __init__(self, cfg, render_mode=None, **kwargs):

        assets = verify_recovery_assets(ROOT)

        if Path(cfg.train_pool_file).resolve() != (
            ROOT / "data/fall_poses/train_pool_v1.npz"
        ):
            raise ValueError("Training requires frozen train pool")

        if cfg.critic_mode not in ("single", "multi"):
            raise ValueError("Invalid critic mode")

        if (
            cfg.action_scale != ACTION_SCALE
            or cfg.action_clip != ACTION_CLIP
            or cfg.beta_min != BETA_MIN
            or cfg.beta_max != BETA_MAX
        ):
            raise ValueError("Recovery action contract mismatch")

        if (
            cfg.action_noise_model is not None
            or cfg.observation_noise_model is not None
        ):
            raise ValueError("Use explicit recovery observation noise")

        super().__init__(cfg, render_mode, **kwargs)

        if abs(self.step_dt - 0.02) > 1e-9:
            raise RuntimeError("Expected 50 Hz policy control")

        if self.max_episode_length != 400:
            raise RuntimeError("Expected 400-step episodes")

        n = self.num_envs
        device = self.device

        self.pool = RecoveryPosePool(
            split="train",
            postures=cfg.postures,
            device=device,
        )

        self.deploy = load_frozen_baseline_deploy(ROOT)

        if Path(cfg.baseline_deploy_file).resolve() != (
            self.deploy.source_path
        ):
            raise ValueError("Unexpected Baseline deploy path")

        self.policy_ids = list(joint_permutation(
            self.robot.joint_names, POLICY_JOINT_NAMES
        ))

        self.native_from_policy = list(joint_permutation(
            POLICY_JOINT_NAMES, self.robot.joint_names
        ))

        self.torso_id = self.robot.body_names.index("torso_link")

        self.feet_ids = [
            self.robot.body_names.index(name)
            for name in FEET
        ]

        # Name-based mapping, never assume sensor order.
        self.sensor_body_names = tuple(
            self.contact_sensor.body_names
        )

        for name in ("pelvis", "torso_link", *FEET):
            if name not in self.sensor_body_names:
                raise RuntimeError(
                    f"Contact sensor missing {name}"
                )

        self.head_offset = torch.tensor(
            head_center_in_torso(assets["urdf"]),
            device=device,
            dtype=torch.float32,
        ).expand(n, 3)

        params = self.deploy.tensors(device=device)

        self.default_joint_pos = (
            params["default_joint_pos"].expand(n, 29).clone()
        )

        self.kp = params["stiffness"]
        self.kd = params["damping"]

        self._init_motor_limits()

        seed = int(cfg.seed if cfg.seed is not None else 42)

        self.generator = torch.Generator(device=device)
        self.generator.manual_seed(seed + 101)

        self._randomize_physics(seed + 102)

        self.reward_cfg = RewardConfig(
            step_dt=self.step_dt
        )

        self.curriculum = PullForceCurriculum(
            PullForceConfig(
                initial_force_n=cfg.initial_pull_force_n,
                decrement_n=cfg.pull_force_decrement_n,
                fade_start_height=cfg.pull_force_fade_height,
                zero_force_height=cfg.pull_force_zero_height,
                success_threshold=cfg.curriculum_success_threshold,
                window_size=cfg.curriculum_window_size,
            )
        )

        self.assistance = LockedAssistance(
            n, self.curriculum, device
        )

        self.actor_history = ActorHistory(n, device)
        self.clean_history = ActorHistory(n, device)

        def zeros(*shape):
            return torch.zeros(*shape, device=device)

        self.beta = zeros(n, 1)

        self.last_action = zeros(n, 29)
        self.previous_action = zeros(n, 29)
        self.position_targets = zeros(n, 29)

        self.torque = zeros(n, 29)
        self.previous_torque = zeros(n, 29)
        self.requested_torque = zeros(n, 29)

        self.torque_lower = zeros(n, 29)
        self.torque_upper = zeros(n, 29)

        self.motor_input_velocity = zeros(n, 29)

        self.foot_force = zeros(n, 2, 3)
        self.peak_contact_force = zeros(n)
        self.applied_pull_force = zeros(n)

        self.gravity_w = zeros(n, 3)
        self.gravity_w[:, 2] = -1.0

        self.ever_stood = torch.zeros(
            n, dtype=torch.bool, device=device
        )

        self.stable_steps = torch.zeros(
            n, dtype=torch.long, device=device
        )

        self.posture_ids = torch.zeros(
            n, dtype=torch.long, device=device
        )

        self._finite = torch.ones(
            n, dtype=torch.bool, device=device
        )

        self._policy_cache = zeros(n, 466)
        self._critic_cache = zeros(n, 481)

        self._substeps = 0
        self.nonfinite_events = 0

    def _setup_scene(self):

        import omni.usd
        from pxr import UsdPhysics

        self.robot = Articulation(self.cfg.robot_cfg)

        ground = sim_utils.GroundPlaneCfg()

        ground.physics_material = sim_utils.RigidBodyMaterialCfg(
            static_friction=1.0,
            dynamic_friction=1.0,
            friction_combine_mode="multiply",
        )

        ground.func("/World/ground", ground)

        self.scene.clone_environments(
            copy_from_source=False
        )

        if self.device == "cpu":
            self.scene.filter_collisions(
                global_prim_paths=["/World/ground"]
            )

        self.scene.articulations["robot"] = self.robot

        # Full-body normal contact sensing.
        self.contact_sensor = ContactSensor(
            self.cfg.contact_sensor
        )

        self.scene.sensors["contact"] = self.contact_sensor

        # Determine actual collider paths instead of assuming
        # a particular ground-plane USD child prim name.
        stage = omni.usd.get_context().get_stage()

        ground_colliders = [
            str(prim.GetPath())
            for prim in stage.Traverse()
            if str(prim.GetPath()).startswith("/World/ground")
            and prim.HasAPI(UsdPhysics.CollisionAPI)
        ]

        if not ground_colliders:
            raise RuntimeError("Ground collider not found")

        # Separate sensors ensure that foot support rewards
        # measure ground contact rather than self-contact.
        self.foot_sensors = []

        for index, name in enumerate(FEET):

            config = self.cfg.contact_sensor.replace(
                prim_path=f"/World/envs/env_.*/Robot/{name}",
                history_length=0,
                filter_prim_paths_expr=ground_colliders,
            )

            sensor = ContactSensor(config)

            self.foot_sensors.append(sensor)
            self.scene.sensors[f"foot_{index}"] = sensor

        light = sim_utils.DomeLightCfg(
            intensity=2000.0,
            color=(0.75, 0.75, 0.75),
        )

        light.func("/World/Light", light)

    def _init_motor_limits(self):
        """Use the same per-joint motor parameters as V2."""

        fields = (
            "effort_limit",
            "saturation_effort",
            "velocity_limit",
            "stiffness",
            "damping",
        )

        values = {field: {} for field in fields}

        for group in self.cfg.robot_cfg.actuators.values():

            for name in group.joint_names_expr:

                if name not in POLICY_JOINT_NAMES:
                    raise RuntimeError(f"Unknown motor joint: {name}")

                for field in fields:

                    source = getattr(group, field)

                    value = (
                        source[name]
                        if isinstance(source, dict)
                        else source
                    )

                    if name in values[field]:
                        raise RuntimeError(
                            f"Duplicate motor joint: {name}"
                        )

                    values[field][name] = float(value)

        def vector(field):
            return torch.tensor(
                [values[field][name] for name in POLICY_JOINT_NAMES],
                device=self.device,
                dtype=torch.float32,
            )

        self.effort_limit = vector("effort_limit")
        self.saturation_effort = vector("saturation_effort")
        self.velocity_limit = vector("velocity_limit")

        torch.testing.assert_close(
            vector("stiffness"), self.kp
        )

        torch.testing.assert_close(
            vector("damping"), self.kd
        )

    def _randomize_physics(self, seed):
        """Startup DR; same material mechanism as Phase 1B."""

        view = self.robot.root_physx_view

        ids = torch.arange(self.num_envs, device="cpu")

        generator = torch.Generator(device="cpu")
        generator.manual_seed(seed)

        masses = view.get_masses()

        if self.cfg.enable_dr:

            palette = torch.linspace(
                *self.cfg.ground_friction_range,
                64, device="cpu",
            )

            friction = palette[torch.randint(
                len(palette),
                (self.num_envs,),
                generator=generator,
            )]

            delta = torch.empty(
                self.num_envs
            ).uniform_(
                *self.cfg.torso_mass_delta_range,
                generator=generator,
            )

        else:
            friction = torch.ones(self.num_envs)
            delta = torch.zeros(self.num_envs)

        materials = view.get_material_properties()

        materials[ids, :, :2] = friction[:, None, None]
        view.set_material_properties(materials, ids)

        nominal = masses[ids, self.torso_id].clone()

        new_mass = nominal + delta

        if not torch.all(new_mass > 0):
            raise RuntimeError("Invalid randomized torso mass")

        masses[ids, self.torso_id] = new_mass

        view.set_masses(masses, ids)

        inertia = view.get_inertias()

        inertia[ids, self.torso_id] *= (
            new_mass / nominal
        )[:, None]

        view.set_inertias(inertia, ids)

        self.static_friction = friction.to(self.device)
        self.dynamic_friction = friction.to(self.device)
        self.torso_mass_delta = delta.to(self.device)

        self.robot_mass = masses.sum(dim=1).to(self.device)

    def _height(self):
        return (
            self.robot.data.root_link_pose_w[:, 2]
            - self.scene.env_origins[:, 2]
        )

    def _pre_physics_step(self, actions):

        if not torch.isfinite(actions).all():
            raise RuntimeError("Nonfinite sampled PPO action")

        self.previous_action.copy_(self.last_action)
        self.previous_torque.copy_(self.torque)

        targets, clipped = action_to_joint_target(
            actions,
            self.default_joint_pos,
            self.beta,
        )

        self.last_action.copy_(clipped)
        self.position_targets.copy_(targets)

        self.peak_contact_force.zero_()
        self._substeps = 0

    def _apply_action(self):

        # At this point the preceding substep has
        # already completed and scene.update() has run.
        if self._substeps > 0:
            self._sample_substep()

        self.motor_input_velocity.copy_(
            self.robot.data.joint_vel[:, self.policy_ids]
        )

        force_z = self.assistance.force(
            self._height()
        )

        self.applied_pull_force.copy_(force_z)

        forces = torch.zeros(
            self.num_envs, 1, 3,
            device=self.device,
        )

        forces[:, 0, 2] = force_z

        self.robot.set_external_force_and_torque(
            forces,
            torch.zeros_like(forces),
            body_ids=[self.torso_id],
            is_global=True,
        )

        self.robot.set_joint_position_target(
            self.position_targets[:, self.native_from_policy]
        )

        self._substeps += 1

    def _sample_substep(self):
        """Read completed physics step, before consuming the next."""

        normal_forces = self.contact_sensor.data.net_forces_w

        peak = torch.linalg.vector_norm(
            normal_forces, dim=-1
        ).amax(dim=-1)

        self.peak_contact_force.copy_(
            torch.maximum(self.peak_contact_force, peak)
        )

        for i, sensor in enumerate(self.foot_sensors):

            force_matrix = sensor.data.force_matrix_w

            if (
                force_matrix is None
                or force_matrix.shape[1] != 1
                or force_matrix.shape[2] == 0
            ):
                raise RuntimeError("Foot-ground contact filter failed")

            self.foot_force[:, i] = (
                force_matrix[:, 0].sum(dim=1)
            )

        data = self.robot.data

        self.torque.copy_(
            data.applied_torque[:, self.policy_ids]
        )

        self.requested_torque.copy_(
            data.computed_torque[:, self.policy_ids]
        )

        lower, upper = dc_motor_effort_bounds(
            self.motor_input_velocity,
            self.effort_limit,
            self.saturation_effort,
            self.velocity_limit,
        )

        self.torque_lower.copy_(lower)
        self.torque_upper.copy_(upper)

    def _state(self):

        data = self.robot.data
        body_pose = data.body_link_pose_w

        pelvis = data.root_link_pose_w

        root_quat = pelvis[:, 3:7]
        inv = quat_conjugate(root_quat)

        velocity = data.root_link_vel_w

        gravity = quat_rotate(inv, self.gravity_w)

        base_lin_vel = quat_rotate(inv, velocity[:, :3])
        base_ang_vel = quat_rotate(inv, velocity[:, 3:6])

        torso = body_pose[:, self.torso_id]

        head = torso[:, :3] + quat_rotate(
            torso[:, 3:7], self.head_offset
        )

        limits = data.soft_joint_pos_limits[
            :, self.policy_ids
        ]

        return RecoveryRewardState(
            pelvis_height=self._height(),
            pelvis_pos=pelvis[:, :3],
            head_pos=head,
            feet_pos=body_pose[:, self.feet_ids, :3],
            projected_gravity=gravity,
            base_lin_vel=base_lin_vel,
            base_ang_vel=base_ang_vel,
            joint_pos=data.joint_pos[:, self.policy_ids],
            joint_vel=data.joint_vel[:, self.policy_ids],
            default_joint_pos=self.default_joint_pos,
            soft_joint_lower=limits[:, :, 0],
            soft_joint_upper=limits[:, :, 1],
            action=self.last_action,
            previous_action=self.previous_action,
            torque=self.torque,
            previous_torque=self.previous_torque,
            requested_torque=self.requested_torque,
            torque_lower=self.torque_lower,
            torque_upper=self.torque_upper,
            foot_vertical_force=self.foot_force[:, :, 2],
            peak_contact_force=self.peak_contact_force,
            robot_mass=self.robot_mass,
        )

    def _frames(self, angular, gravity, q, qdot, action, default):

        clean = build_actor_frame(
            angular, gravity, q, qdot, action, default
        )

        if not self.cfg.enable_dr:
            return clean, clean.clone()

        def perturb(value, radius):
            noise = torch.empty_like(value).uniform_(
                -radius, radius, generator=self.generator
            )
            return value + noise

        noisy = build_actor_frame(
            perturb(angular, self.cfg.actor_ang_vel_noise),
            perturb(gravity, self.cfg.actor_gravity_noise),
            perturb(q, self.cfg.actor_joint_pos_noise),
            perturb(qdot, self.cfg.actor_joint_vel_noise),
            action,
            default,
        )

        return clean, noisy

    def _pack_observations(
        self, ids, base_lin_vel, height, remaining
    ):

        from .observations import pack_actor_observation

        actor = pack_actor_observation(
            self.actor_history.buffer[ids],
            self.beta[ids],
        )

        clean = pack_actor_observation(
            self.clean_history.buffer[ids],
            self.beta[ids],
        )

        critic = build_critic_obs(
            clean,
            base_lin_vel_b=base_lin_vel,
            pelvis_height=height,
            left_foot_force_w=self.foot_force[ids, 0],
            right_foot_force_w=self.foot_force[ids, 1],
            static_friction=self.static_friction[ids],
            dynamic_friction=self.dynamic_friction[ids],
            torso_mass_delta=self.torso_mass_delta[ids],
            applied_pull_force=self.applied_pull_force[ids],
            remaining_time_ratio=remaining,
        )

        # Invalid simulation rows are terminal and excluded
        # from L2C2; never feed NaN/Inf into PPO.
        self._policy_cache[ids] = torch.nan_to_num(
            actor, nan=0.0, posinf=0.0, neginf=0.0
        )

        self._critic_cache[ids] = torch.nan_to_num(
            critic, nan=0.0, posinf=0.0, neginf=0.0
        )

    def _get_dones(self):

        if self._substeps != self.cfg.decimation:
            raise RuntimeError("Unexpected physics step count")

        # Includes the last substep, which has no subsequent
        # _apply_action call within the present policy step.
        self._sample_substep()

        state = self._state()

        finite = torch.ones(
            self.num_envs,
            dtype=torch.bool,
            device=self.device,
        )

        for value in vars(state).values():
            finite &= torch.isfinite(value).reshape(
                self.num_envs, -1
            ).all(dim=-1)

        finite &= torch.isfinite(
            self.robot.data.body_link_pose_w
        ).reshape(
            self.num_envs, -1
        ).all(dim=-1)

        self._finite.copy_(finite)

        return episode_done_masks(
            finite,
            self.episode_length_buf,
            self.max_episode_length,
        )

    def _get_rewards(self):
        """Called after _get_dones but before automatic reset."""

        state = self._state()

        rewards, rates, terms = compute_recovery_rewards(
            state, self.reward_cfg
        )

        rewards = torch.nan_to_num(
            rewards, nan=0.0, posinf=0.0, neginf=0.0
        )

        invalid = ~self._finite

        rewards[invalid] = 0.0
        rewards[invalid, 2] = -5.5 * self.step_dt

        self.nonfinite_events += int(invalid.sum().item())

        tilt = tilt_from_gravity(state.projected_gravity)

        stood = (
            (state.pelvis_height >= self.cfg.stand_height)
            & (tilt <= self.cfg.stand_tilt)
            & self._finite
        )

        self.ever_stood |= stood

        # Horizontal speed is defined in world axes.
        velocity_w = self.robot.data.root_link_vel_w[:, :3]

        stable = (
            (state.pelvis_height >= self.cfg.stable_height)
            & (tilt <= self.cfg.stable_tilt)
            & (
                torch.linalg.vector_norm(
                    state.base_ang_vel, dim=-1
                ) <= self.cfg.stable_ang_vel
            )
            & (
                torch.linalg.vector_norm(
                    velocity_w[:, :2], dim=-1
                ) <= self.cfg.stable_xy_vel
            )
            & self._finite
        )

        self.stable_steps.copy_(
            torch.where(
                stable,
                self.stable_steps + 1,
                torch.zeros_like(self.stable_steps),
            )
        )

        clean, noisy = self._frames(
            state.base_ang_vel,
            state.projected_gravity,
            state.joint_pos,
            state.joint_vel,
            self.last_action,
            self.default_joint_pos,
        )

        # Exactly one history advance per policy step.
        self.clean_history.append(clean)
        self.actor_history.append(noisy)

        ids = torch.arange(
            self.num_envs, device=self.device
        )

        remaining = (
            1.0
            - self.episode_length_buf.float()
            / self.max_episode_length
        ).clamp(0.0, 1.0)

        self._pack_observations(
            ids,
            state.base_lin_vel,
            state.pelvis_height,
            remaining,
        )

        # These tensors must survive subsequent resets.
        self.extras.update(successor_snapshot(
            self._policy_cache,
            self._critic_cache,
        ))

        done = self.reset_terminated | self.reset_time_outs

        completed_ids = done.nonzero(
            as_tuple=False
        ).squeeze(-1)

        success = (
            self.ever_stood[completed_ids]
            & ~self.reset_terminated[completed_ids]
        )

        stable_required = round(
            self.cfg.stable_duration_s / self.step_dt
        )

        stable_success = (
            (self.stable_steps[completed_ids] >= stable_required)
            & ~self.reset_terminated[completed_ids]
        )

        self.extras["completed_posture_id"] = (
            self.posture_ids[completed_ids].clone()
        )

        self.extras["completed_stand_success"] = success.clone()

        self.extras["completed_stable_success"] = (
            stable_success.clone()
        )

        self.extras["completed_assist_n"] = (
            self.assistance.force_n[completed_ids].clone()
        )

        self.extras["completed_curriculum_stage"] = (
            self.assistance.stage[completed_ids].clone()
        )

        if completed_ids.numel():
            self.assistance.observe_completed(
                completed_ids, success
            )

        log = {}

        for i, group in enumerate(
            ("task", "style", "regu", "post")
        ):
            log[f"Recovery/{group}"] = torch.nan_to_num(
                rates[:, i],
                nan=0.0, posinf=0.0, neginf=0.0,
            ).mean().detach()

        for name, value in terms.items():
            log[f"Recovery/{name}"] = torch.nan_to_num(
                value,
                nan=0.0, posinf=0.0, neginf=0.0,
            ).mean().detach()

        log.update(self.curriculum.metrics())

        log["Recovery/episode_assist_mean_n"] = (
            self.assistance.force_n.mean().detach()
        )

        log["Recovery/mean_applied_pull_n"] = (
            self.applied_pull_force.mean().detach()
        )

        log["Recovery/peak_normal_contact_force_n"] = (
            torch.nan_to_num(
                self.peak_contact_force,
                nan=0.0, posinf=0.0, neginf=0.0,
            ).max().detach()
        )

        log["Recovery/nonfinite_events"] = (
            self.nonfinite_events
        )

        self.extras["log"] = log

        # [N, 4], consumed by the custom PPO runner.
        return rewards

    def _get_observations(self):

        # No history update here. Isaac calls this
        # after automatic reset.
        return {
            "policy": self._policy_cache.clone(),
            "critic": self._critic_cache.clone(),
        }

    def _reset_idx(self, env_ids):

        if env_ids is None:
            env_ids = torch.arange(
                self.num_envs, device=self.device
            )

        if env_ids.numel() == 0:
            return

        super()._reset_idx(env_ids)

        n = env_ids.numel()

        sample = self.pool.sample(
            n, generator=self.generator
        )

        q = sample["joint_pos"]
        qdot = sample["joint_vel"]

        root_pos = sample["root_pos"] + (
            self.scene.env_origins[env_ids]
        )

        root_quat = sample["root_quat_wxyz"]

        self.robot.write_root_link_pose_to_sim(
            torch.cat((root_pos, root_quat), dim=-1),
            env_ids=env_ids,
        )

        self.robot.write_root_link_velocity_to_sim(
            torch.cat((
                sample["root_lin_vel_w"],
                sample["root_ang_vel_w"],
            ), dim=-1),
            env_ids=env_ids,
        )

        self.robot.write_joint_state_to_sim(
            q[:, self.native_from_policy],
            qdot[:, self.native_from_policy],
            env_ids=env_ids,
        )

        self.beta[env_ids] = sample_beta(
            n,
            device=self.device,
            generator=self.generator,
        )

        default = self.default_joint_pos[env_ids]

        initial_action, residual = reset_action_from_pose(
            q, default, self.beta[env_ids]
        )

        if residual.abs().max().item() > 1e-5:
            raise RuntimeError("Reset pose cannot be reconstructed")

        self.last_action[env_ids] = initial_action
        self.previous_action[env_ids] = initial_action
        self.position_targets[env_ids] = q

        self.robot.set_joint_position_target(
            q[:, self.native_from_policy],
            env_ids=env_ids,
        )

        self.assistance.reset(env_ids)

        self.posture_ids[env_ids] = sample["posture_id"]

        self.ever_stood[env_ids] = False
        self.stable_steps[env_ids] = 0

        self.torque[env_ids] = 0.0
        self.previous_torque[env_ids] = 0.0
        self.requested_torque[env_ids] = 0.0

        self.foot_force[env_ids] = 0.0
        self.peak_contact_force[env_ids] = 0.0
        self.applied_pull_force[env_ids] = 0.0

        clean, noisy = self._frames(
            sample["root_ang_vel_w"],
            sample["projected_gravity"],
            q,
            qdot,
            initial_action,
            default,
        )

        self.clean_history.reset(env_ids, clean)
        self.actor_history.reset(env_ids, noisy)

        # The reset state is constructed from the actual
        # pose written to PhysX, not stale pre-reset data.
        self._pack_observations(
            env_ids,
            sample["root_lin_vel_w"],
            sample["root_pos"][:, 2],
            torch.ones(n, device=self.device),
        )
