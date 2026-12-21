import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import Mock

import numpy as np
import onnx
from onnx import TensorProto, helper
import pytest
import torch
import yaml

from g1_wholebody.domain_randomization import Sim2SimDRCfg
from g1_wholebody.motion_reference import (
    MultiMotionLibrary, POLICY_JOINT_NAMES, ReferenceActionRangeError, load_motion_clips,
)
from g1_wholebody.samplers import MotionSampler
from test_tracking_env import cfg, env_class


ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "motion/processed/phase1b_suite/motion_manifest.json"
CONFIG = ROOT / "policies/v2_baseline_v2_seed42/params/deploy.yaml"
sys.path.insert(0, str(ROOT))
from scripts.eval_motion_mujoco import CONTACT_DWELL_STEPS, ContactAudit


@pytest.fixture(scope="module")
def library():
    return MultiMotionLibrary(MANIFEST)


def test_manifest_library_clamps_each_clip_independently(library):
    clips = load_motion_clips(MANIFEST)
    assert len(clips) == 5
    assert tuple(clips) == library.clip_ids
    assert len(set(library.lengths)) > 1
    assert library.joint_pos.is_contiguous()
    ends = torch.tensor([clip.num_frames - 1 for clip in clips.values()])
    torch.testing.assert_close(library.clip_last_frame, ends)
    torch.testing.assert_close(library.clip_offsets, torch.cat((torch.zeros(1, dtype=torch.long),
                                                               library.clip_lengths.cumsum(0)[:-1])))

    motion_ids = torch.arange(len(clips)).repeat(4)
    frames = torch.cat((ends - 1, ends, ends + 500, torch.full_like(ends, -3)))
    positions, velocities = library.preview(motion_ids, frames)
    states = library.frame(motion_ids, frames)
    anchor = library.anchor_quat(motion_ids, frames)
    for i, (clip_id, frame_id) in enumerate(zip(motion_ids.tolist(), frames)):
        ref = list(clips.values())[clip_id]
        expected_pos, expected_vel = ref.preview(frame_id[None])
        torch.testing.assert_close(positions[i], expected_pos[0])
        torch.testing.assert_close(velocities[i], expected_vel[0])
        for key, value in ref.frame(frame_id[None]).items():
            torch.testing.assert_close(states[key][i], value[0])
        torch.testing.assert_close(anchor[i], ref.anchor_quat(frame_id[None])[0])

    single = MultiMotionLibrary(next(iter(clips.values())).path)
    assert single.clip_ids == (library.clip_ids[0],)
    torch.testing.assert_close(single.joint_pos, next(iter(clips.values())).joint_pos)


def test_motion_library_checks_every_clip(library):
    nominal = torch.tensor(yaml.safe_load(CONFIG.read_text())["default_joint_pos"])
    expected = json.loads(MANIFEST.read_text())["clips"]
    result = library.validate_action_range(nominal, 0.25, 10.0)
    assert result == pytest.approx({row["clip_id"]: row["max_required_action"] for row in expected}, abs=1e-6)
    with pytest.raises(ReferenceActionRangeError, match=r"single_leg_dynamic=.*lunge_shift=") as error:
        library.validate_action_range(nominal, 0.25, 7.0)
    assert error.value.clip_requirements == result
    assert error.value.max_required_action == max(result.values())


def test_adaptive_sampler_boosts_failures_and_predecessor_without_starvation():
    sampler = MotionSampler([101, 61, 151], "adaptive", ema_decay=0.5,
                            generator=torch.Generator().manual_seed(7))
    # First bin has many more absolute failures but a much lower failure rate.
    motion = torch.tensor([0] * 1000 + [1] * 10)
    frames = torch.tensor([0] * 1000 + [56] * 10)
    failed = torch.tensor([True] * 20 + [False] * 980 + [True] * 8 + [False] * 2)
    for _ in range(10):
        sampler.update(motion, torch.zeros_like(frames), frames, failed, torch.ones_like(failed))

    probability = sampler.probabilities()
    excess = probability - 0.2 * sampler.uniform
    assert probability[3] > 4 * probability[0]
    assert probability[2] > 1.5 * sampler.uniform[2]
    assert excess[2] == pytest.approx(0.5 * excess[3].item())
    assert (probability >= 0.2 * sampler.uniform - 1e-7).all()
    assert probability.sum().item() == pytest.approx(1.0)
    sampled_motion, sampled_frame = sampler.sample(25_000)
    assert (sampled_motion == 2).sum() > 1500
    assert (sampled_frame < torch.tensor([100, 60, 150])[sampled_motion]).all()
    metrics = sampler.metrics()
    torch.testing.assert_close(metrics["failure_rate"], torch.tensor([0.02, 0.8, 0.0]))
    assert metrics["sampling_share"].sum().item() == pytest.approx(1.0)
    assert 0 < metrics["sampling_entropy"] <= np.log(len(probability))


def test_nonterminal_bin_risk_counts_all_episodes_that_reached_it():
    sampler = MotionSampler([151, 101], "adaptive")
    assert sampler.ema_decay == 0.995
    motion = torch.tensor([0] * 1001 + [1])
    start = torch.tensor([0] * 800 + [60] * 201 + [52])
    end = torch.tensor([75] + [150] * 999 + [80, 100])
    failed = torch.tensor([True] + [False] * 999 + [True, False])
    done = torch.ones_like(failed)
    done[-2] = False
    sampler.update(motion, start, end, failed, done)

    update = 1 - sampler.ema_decay
    torch.testing.assert_close(sampler.ema_reached / update, torch.tensor([800., 1000., 999., 0., 1.]))
    torch.testing.assert_close(sampler.ema_fail / update, torch.tensor([0., 1., 0., 0., 0.]))
    risk = sampler.ema_fail[1] / (sampler.ema_reached[1] + 0.1)
    assert risk.item() == pytest.approx(0.001, abs=3e-5)


def test_sampler_zero_failure_uses_frame_weights_and_never_smooths_across_clips():
    lengths = [51, 61]
    sampler = MotionSampler(lengths, "adaptive", ema_decay=0.0)
    uniform = MotionSampler(lengths)
    torch.testing.assert_close(uniform.probabilities(), torch.tensor([50, 50, 10]) / 110)
    motion = torch.tensor([1, 1])
    frame = torch.tensor([0, 60])
    sampler.update(motion, frame, frame, torch.tensor([True, False]), torch.zeros(2, dtype=torch.bool))
    assert torch.equal(sampler.probabilities(), uniform.probabilities())
    sampler.update(motion, frame, frame, torch.tensor([True, False]), torch.ones(2, dtype=torch.bool))
    expected = 0.2 * uniform.probabilities() + torch.tensor([0.0, 0.8, 0.0])
    torch.testing.assert_close(sampler.probabilities(), expected)


@pytest.mark.parametrize("mode", ["uniform", "adaptive"])
def test_sampler_metrics_follow_recent_outcomes_and_current_distribution(mode):
    sampler = MotionSampler([101, 101], mode, ema_decay=0.5)
    initial = sampler.metrics()
    torch.testing.assert_close(initial["sampling_share"], torch.tensor([0.5, 0.5]))
    assert not initial["failure_rate"].any()
    assert not initial["completion_rate"].any()

    starts = torch.zeros(200, dtype=torch.long)
    flags = torch.ones(200, dtype=torch.bool)
    sampler.update(starts, starts, starts, flags, flags)
    before = sampler.metrics()
    torch.testing.assert_close(before["failure_rate"], torch.tensor([1., 0.]))
    early_share = [0.5, 0.5] if mode == "uniform" else [0.9, 0.1]
    torch.testing.assert_close(before["sampling_share"], torch.tensor(early_share))

    motion = torch.tensor([0, 1, 1, 1])
    start = torch.zeros_like(motion)
    end = torch.tensor([100, 51, 100, 51])
    failed = torch.tensor([False, True, False, False])
    for _ in range(20):
        sampler.update(motion, start, end, failed, torch.ones_like(failed))

    after = sampler.metrics()
    assert after["failure_rate"][0] < 0.001
    assert after["completion_rate"][0] > 0.999
    # A completion, a failure and an early timeout each count toward ended episodes.
    assert after["failure_rate"][1].item() == pytest.approx(1 / 3)
    assert after["completion_rate"][1].item() == pytest.approx(1 / 3)
    if mode == "adaptive":
        assert after["sampling_share"][1] > 0.89
    else:
        torch.testing.assert_close(after["sampling_share"], torch.tensor([0.5, 0.5]))


@pytest.fixture
def multi_env(env_class, cfg):
    deploy = yaml.safe_load(CONFIG.read_text())
    nominal = dict(zip(POLICY_JOINT_NAMES, deploy["default_joint_pos"]))
    cfg.robot.data.default_joint_pos[:] = torch.tensor([nominal[name] for name in cfg.robot.joint_names])
    cfg.manifest_file = MANIFEST
    cfg.sampler_mode = "adaptive"
    cfg.episode_length_s = 5.2
    cfg.seed = 7
    return env_class(cfg)


def test_multi_motion_done_precedence_and_per_clip_accounting(multi_env):
    env = multi_env
    assert env.cfg.episode_length_s >= 6.02
    env.motion_ids[:] = torch.tensor([0, 1, 4, 3])
    env.start_frame_ids[:] = torch.tensor([200, 100, 150, 50])
    env.frame_ids[:] = torch.tensor([214, 214, 199, 100])
    env._pre_physics_step(torch.zeros(4, 29))
    torch.testing.assert_close(env.frame_ids, torch.tensor([215, 215, 200, 101]))
    env.robot.data.joint_vel[2, 0] = torch.nan
    env.episode_length_buf[3] = env.max_episode_length - 1
    env._actual_state = env._target_state
    terminated, truncated = env._get_dones()
    assert terminated.tolist() == [False, False, True, False]
    assert truncated.tolist() == [True, False, False, True]
    assert env.last_completed.tolist() == [True, False, False, False]
    update = 1 - env.sampler.ema_decay
    torch.testing.assert_close(env.sampler.ema_clip_done / update, torch.tensor([1., 0., 0., 1., 1.]))
    walk_bins = slice(env.sampler.first_bin[0], env.sampler.last_bin[0] + 1)
    torch.testing.assert_close(env.sampler.ema_reached[walk_bins] / update, torch.tensor([0., 0., 0., 0., 1.]))
    metrics = env.sampling_metrics()
    assert metrics["Tracking/walk_natural/completion_rate"] == 1
    assert metrics["Tracking/lunge_shift/failure_rate"] == 1
    assert metrics["Tracking/single_leg_dynamic/completion_rate"] == 0


def test_multi_motion_rsi_centers_each_selected_clip(multi_env):
    env = multi_env
    env_ids = torch.tensor([1, 3])
    motion_ids, frames = torch.tensor([4, 1]), torch.tensor([170, 271])
    env.sampler.sample = Mock(return_value=(motion_ids, frames))
    ids = env.motion.clip_offsets[motion_ids] + frames
    env.motion.body_pos_w[ids, :, :2] += torch.tensor([[5.0, -4.0], [-9.0, 6.0]])[:, None]

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        env._reset_idx(env_ids)

    assert env.motion_ids.tolist() == [0, 4, 0, 1]
    torch.testing.assert_close(env.start_frame_ids[env_ids], frames)
    pose = env.robot.write_root_link_pose_to_sim.call_args.args[0]
    torch.testing.assert_close(pose[:, :2], env.scene.env_origins[env_ids, :2], atol=0, rtol=0)
    torch.testing.assert_close(pose[:, :3], env._target_state().pos[env_ids, 0], atol=1e-5, rtol=0)


def test_dr_only_changes_actor_terms_and_keeps_rotation_on_so3(multi_env):
    env = multi_env
    env._actual_state = env._target_state
    data = env.robot.data
    data.root_link_quat_w = env._target_state().quat[:, 0]
    data.root_link_ang_vel_b = torch.zeros(4, 3)
    clean = env._get_observations()
    env.dr = Sim2SimDRCfg()
    env.dr_rng = torch.Generator().manual_seed(19)
    observations = env._get_observations()

    torch.testing.assert_close(observations["critic"], clean["critic"], atol=0, rtol=0)
    error = (observations["policy"] - clean["policy"]).abs()
    for block, bound in ((slice(0, 3), 0.10 * 0.2), (slice(3, 6), 0.03),
                         (slice(6, 35), 0.01), (slice(35, 64), 0.20 * 0.05)):
        assert 0 < error[:, block].max() <= bound + 1e-7
    assert not error[:, 64:267].any()
    cols = observations["policy"][:, -6:].reshape(-1, 2, 3)
    torch.testing.assert_close(cols @ cols.transpose(1, 2), torch.eye(2).expand(4, 2, 2), atol=1e-6, rtol=0)
    assert 0 < error[:, -6:].max() <= 0.0201


def test_dr_rsi_perturbs_robot_without_moving_target(multi_env):
    env = multi_env
    env.dr = Sim2SimDRCfg()
    env.dr_rng = torch.Generator().manual_seed(19)
    env.cfg.randomize_heading = False
    env.robot.data.joint_pos_limits = torch.tensor([-4., 4.]).expand(4, 29, 2)
    env_ids = torch.tensor([0, 2])
    motion_ids, frames = torch.tensor([3, 4]), torch.tensor([50, 120])
    env.sampler.sample = Mock(return_value=(motion_ids, frames))
    env._reset_idx(env_ids)
    target = env._target_state()
    pose = env.robot.write_root_link_pose_to_sim.call_args.args[0]
    delta = (pose[:, :2] - target.pos[env_ids, 0, :2]).abs()
    assert 0 < delta.max() <= env.dr.init_pos_xy
    torch.testing.assert_close(target.pos[env_ids, 0, :2], env.scene.env_origins[env_ids, :2])
    q, qdot = env.robot.write_joint_state_to_sim.call_args.args
    ref = env.motion.frame(motion_ids, frames)
    assert 0 < (q[:, env.policy_ids] - ref["joint_pos"]).abs().max() <= env.dr.init_q
    assert 0 < (qdot[:, env.policy_ids] - ref["joint_vel"]).abs().max() <= env.dr.init_qdot


def test_physics_dr_sets_friction_and_only_changes_torso_mass(multi_env):
    env = multi_env
    env.dr = Sim2SimDRCfg()
    body_count = len(env.robot.body_names)
    materials = torch.tensor([1., 1., 0.1]).repeat(4, 6, 1)
    nominal_mass = torch.full((4, body_count), 4.)
    nominal_inertia = torch.full((4, body_count, 9), 2.)
    view = Mock()
    view.get_material_properties.return_value = materials.clone()
    view.get_masses.return_value = nominal_mass.clone()
    view.get_inertias.return_value = nominal_inertia.clone()
    env.robot.root_physx_view = view
    env._randomize_physics(torch.Generator().manual_seed(7))

    changed = view.set_material_properties.call_args.args[0]
    assert 0.6 <= changed[..., :2].min() < changed[..., :2].max() <= 1.2
    torch.testing.assert_close(changed[..., :2], changed[:, :1, :1].expand(4, 6, 2))
    torch.testing.assert_close(changed[..., 2], materials[..., 2])
    mass = view.set_masses.call_args.args[0]
    inertia = view.set_inertias.call_args.args[0]
    torso = env.robot.body_names.index("torso_link")
    assert -1.0 <= (mass - nominal_mass).min() < (mass - nominal_mass).max() <= 2.0
    assert not (mass[:, :torso] - nominal_mass[:, :torso]).any()
    assert not (mass[:, torso + 1:] - nominal_mass[:, torso + 1:]).any()
    torch.testing.assert_close(inertia, nominal_inertia * (mass / nominal_mass)[..., None])


def test_native_contact_hysteresis_dwell_switches_and_hops():
    audit = ContactAudit()
    dwell = CONTACT_DWELL_STEPS

    def phase(force, steps, reference):
        for _ in range(steps):
            audit.sample(np.asarray(force), np.asarray(reference))

    phase((25, 0), dwell, (True, False))
    phase((10, 0), dwell, (True, False))  # Keep the existing contact below 20 N.
    phase((25, 25), dwell, (True, True))
    phase((5, 25), dwell, (False, True))
    phase((0, 0), dwell - 1, (False, True))  # Ignore a short interruption.
    phase((0, 25), dwell, (False, True))
    audit.finish_trial()
    phase((30, 30), dwell, (True, True))
    phase((0, 0), dwell, (False, False))
    phase((30, 30), dwell, (True, True))

    report = audit.summarize()
    assert report["verified_alternating_switches"] == 1
    assert report["synchronous_complete_hops"] == 1
    assert report["double_flight_ratio"] == pytest.approx(dwell / (9 * dwell - 1))
    assert report["reference_contact_agreement"] == 1.0
    assert report["reference_contact_samples"] == report["contact_physics_steps"] == 9 * dwell - 1


def test_mujoco_manifest_batch_with_dummy_onnx(tmp_path):
    policy = tmp_path / "dummy.onnx"
    constant = helper.make_tensor("zero", TensorProto.FLOAT, [1, 29], [0.] * 29)
    graph = helper.make_graph(
        [helper.make_node("Constant", [], ["actions"], value=constant)], "dummy_actor",
        [helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, 273])],
        [helper.make_tensor_value_info("actions", TensorProto.FLOAT, [1, 29])],
    )
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8), policy)
    output = tmp_path / "batch.json"
    subprocess.run([
        sys.executable, str(ROOT / "scripts/eval_motion_mujoco.py"),
        "--manifest", str(MANIFEST), "--policy", str(policy), "--config", str(CONFIG),
        "--json-out", str(output),
    ], cwd=tmp_path, check=True, capture_output=True, text=True, timeout=30)

    report = json.loads(output.read_text())
    expected = json.loads(MANIFEST.read_text())["clips"]
    assert report["clip_count"] == 5
    assert list(report["clips"]) == [clip["clip_id"] for clip in expected]

    ratios = []
    for clip in expected:
        row = report["clips"][clip["clip_id"]]
        assert row["total_frames"] == clip["frames"]
        assert 0 <= row["frames_survived"] <= row["total_frames"]
        assert row["verified_alternating_switches"] >= 0
        assert row["synchronous_complete_hops"] >= 0
        assert 0 <= row["double_flight_ratio"] <= 1
        assert 0 <= row["reference_contact_agreement"] <= 1
        assert row["contact_physics_steps"] == row["reference_contact_samples"] > 0
        ratios.append(row["completion_ratio"])

    summary = report["summary"]
    assert summary["means"]["completion_ratio"] == pytest.approx(np.mean(ratios))
    assert summary["worst_clip"]["completion_ratio"] == min(ratios)
    assert summary["clips_at_or_above_90_pct"] == sum(ratio >= 0.9 for ratio in ratios)
    assert summary["clips_at_or_above_80_pct"] == sum(ratio >= 0.8 for ratio in ratios)
