import json
import math
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import onnx
import pytest
import torch
from onnx import TensorProto, helper

from g1_wholebody.evaluation import (
    DeploymentConfig,
    TrackingMetrics,
    build_observation,
    evaluation_parser,
    failure_reason,
    parse_evaluation_args,
)
from g1_wholebody.motion_reference import MotionReference
from g1_wholebody.observations import build_actor_terms, pack_actor_terms, yaw_quat
from g1_wholebody.rewards import BodyState, TRACK_BODY_NAMES, quat_conjugate, quat_rotate


ROOT = Path(__file__).resolve().parents[2]
MOTION = ROOT / "motion/processed/squat_ik_v1.npz"
CONFIG = ROOT / "deploy_cpp/tests/fixtures/motion_track_stub.yaml"
V2_CONFIG = ROOT / "policies/v2_baseline_v2_seed42/params/deploy.yaml"
sys.path.insert(0, str(ROOT))
from scripts.eval_motion_mujoco import MujocoMotion, motor_torques


def test_mujoco_observation_matches_training_terms():
    config = DeploymentConfig.load(CONFIG)
    scales = config.obs_scales | {
        "base_ang_vel": torch.full((3,), 0.2),
        "joint_vel_rel": torch.full((29,), 0.05),
        "qdot_ref_preview": torch.full((87,), 0.05),
    }
    config = replace(config, obs_scales=scales)
    motion = MotionReference(MOTION)
    engine = MujocoMotion(config)
    frame = torch.tensor([4])
    q = config.default_joint_pos[None] + torch.linspace(-0.04, 0.04, 29)[None]
    qdot = torch.linspace(-0.3, 0.4, 29)[None]
    last_action = torch.linspace(-1., 0.7, 29)[None]
    pelvis = torch.tensor([[0.82, 0.2, -0.1, 0.5]])
    pelvis /= pelvis.norm()
    ang_vel_world = torch.tensor([[0.4, -1.2, 0.9]])
    root_pose = torch.cat((torch.tensor([[0.1, 0.2, 0.85]]), pelvis), dim=-1)
    root_velocity = torch.cat((torch.tensor([[0.3, -0.4, 0.2]]), ang_vel_world), dim=-1)
    engine.reset(root_pose, root_velocity, q, qdot)
    measured, measured_q, measured_qdot = engine.sample()
    align = yaw_quat(torch.tensor([1.4]))

    q_ref, qdot_ref = motion.preview(frame)
    inv = quat_conjugate(pelvis)
    expected = pack_actor_terms(build_actor_terms(
        base_ang_vel=quat_rotate(inv, ang_vel_world),
        projected_gravity=quat_rotate(inv, torch.tensor([[0., 0., -1.]])),
        joint_pos=q,
        joint_vel=qdot,
        default_joint_pos=config.default_joint_pos,
        last_action=last_action,
        q_ref_preview=q_ref,
        qdot_ref_preview=qdot_ref,
        pelvis_quat=pelvis,
        reference_quat=motion.anchor_quat(frame),
        alignment=align,
    ), scales=scales)
    actual = build_observation(measured, measured_q, measured_qdot, last_action, motion, frame, align, config)

    assert actual.shape == (1, 273)
    assert (actual - expected).abs().max().item() < 1e-6


@pytest.fixture
def upright():
    n = len(TRACK_BODY_NAMES)
    pos = torch.zeros(1, n, 3)
    pos[..., 2] = 0.8
    quat = yaw_quat(torch.zeros(1, n))
    return BodyState(pos, quat, torch.zeros_like(pos), torch.zeros_like(pos))


def test_per_body_metrics_pool_frames(upright):
    metrics = TrackingMetrics()
    q = torch.zeros(1, 29)
    limits = torch.tensor([-1., 1.]).expand(1, 29, 2)
    for offset, yaw, angular in ((0.003, 30, (3., 4., 0.)), (0.009, 60, (0., 0., 12.))):
        pos = upright.pos + torch.tensor([0.25, 0., 0.])
        pos[0, 1, 0] += offset
        quat = upright.quat.clone()
        quat[0, 1] = yaw_quat(torch.tensor(math.radians(yaw)))
        ang_vel = upright.ang_vel.clone()
        ang_vel[0, 1] = torch.tensor(angular)
        actual = replace(upright, pos=pos, quat=quat, ang_vel=ang_vel)
        metrics.sample(actual, upright, q, limits)

    result = metrics.summarize()
    assert result["anchor_pos_mean_mm"] == pytest.approx(250)
    assert result["mpkpe_mean_mm"] == pytest.approx(6 / 11, abs=2e-6)
    assert result["mpkpe_max_mm"] == pytest.approx(9 / 11, abs=2e-6)
    assert result["body_ori_mean_deg"] == pytest.approx(45 / 11)
    assert result["body_ang_vel_rmse_rads"] == pytest.approx(math.sqrt((25 + 144) / 22))
    assert list(result["per_body_metrics"]) == list(TRACK_BODY_NAMES[1:])
    body = result["per_body_metrics"]["torso_link"]
    assert body == pytest.approx({
        "pos_mean_mm": 6., "pos_max_mm": 9., "ang_vel_rmse_rads": math.sqrt((25 + 144) / 2),
    }, abs=2e-5)
    assert result["per_body_metrics"]["left_knee_link"] == {
        "pos_mean_mm": 0.0, "pos_max_mm": 0.0, "ang_vel_rmse_rads": 0.0,
    }


def test_failure_checks_match_training(upright):
    q = torch.zeros(1, 29)
    assert failure_reason(upright, upright, q, q) is None
    for offset in ([0., 0., -0.5], [0.76, 0., 0.], [0., 0., 0.26]):
        displaced = replace(upright, pos=upright.pos + torch.tensor(offset))
        assert failure_reason(displaced, upright, q, q) == "tracking_failure"
    quat = upright.quat.clone()
    quat[:, 0] = torch.tensor([math.cos(0.45), math.sin(0.45), 0., 0.])
    assert failure_reason(replace(upright, quat=quat), upright, q, q) == "tracking_failure"
    qdot = q.clone()
    qdot[0, 0] = torch.nan
    assert failure_reason(upright, upright, q, qdot) == "nonfinite_state"


def test_motor_torque_four_quadrants():
    raw = torch.tensor([12., -12., -12., 12., 12., -12., -12., 12., 4., 0.])
    speed = torch.tensor([5., 5., -5., -5., 12., -12., 12., -12., 5., 12.])
    clipped, saturated = motor_torques(raw, speed, 8., 10., 10.)
    torch.testing.assert_close(clipped, torch.tensor([5., -8., -5., 8., 0., 0., -8., 8., 4., 0.]))
    assert saturated.tolist() == [True] * 8 + [False, False]


def test_multiple_trials_require_perturbation():
    parser = evaluation_parser("test evaluator")
    with pytest.raises(SystemExit) as error:
        parse_evaluation_args(parser, [
            "--policy", "policy.onnx", "--motion", "motion.npz",
            "--config", "deploy.yaml", "--num-trials", "2",
        ])
    assert error.value.code == 2


def test_mujoco_cli_dummy_onnx(tmp_path):
    policy = tmp_path / "dummy.onnx"
    node = helper.make_node("Constant", [], ["actions"], value=helper.make_tensor(
        "zero", TensorProto.FLOAT, [1, 29], [0.] * 29,
    ))
    graph = helper.make_graph(
        [node], "dummy_actor",
        [helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, 273])],
        [helper.make_tensor_value_info("actions", TensorProto.FLOAT, [1, 29])],
    )
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8), policy)

    motion = tmp_path / "short_motion.npz"
    num_frames = 6
    with np.load(MOTION, allow_pickle=False) as ref:
        np.savez(motion, **{
            name: ref[name][:num_frames] if name.startswith(("joint_pos", "joint_vel", "body_")) and ref[name].ndim >= 2
            else ref[name]
            for name in ref.files
        })

    output = tmp_path / "result.json"
    result = subprocess.run([
        sys.executable, str(ROOT / "scripts/eval_motion_mujoco.py"),
        "--policy", str(policy), "--config", str(V2_CONFIG), "--motion", str(motion),
        "--num-trials", "2", "--init-pos-noise", "0.001", "--init-yaw-noise", "0.002",
        "--json-out", str(output),
    ], cwd=tmp_path, capture_output=True, text=True, check=True, timeout=30)
    report = json.loads(output.read_text())

    fields = {
        "completed", "completion_ratio", "frames_survived", "total_frames", "termination_reason",
        "anchor_pos_mean_mm", "anchor_pos_max_mm", "anchor_ori_mean_deg", "mpkpe_mean_mm",
        "mpkpe_max_mm", "body_ori_mean_deg", "body_lin_vel_rmse_mps", "body_ang_vel_rmse_rads",
        "per_body_metrics", "action_rate_rms", "max_soft_limit_excess_rad", "mean_step_reward",
        "torque_rate_rms_nms", "peak_torque_util", "all_torque_sat_ratio", "mech_power_w",
        "foot_slip_mps", "left_right_grf_si_pct",
    }
    assert fields <= report.keys()
    assert report["completed"] is True
    assert report["completion_ratio"] == 1.0
    assert report["frames_survived"] == report["total_frames"] == num_frames * 2
    assert report["termination_reason"] == "completed"
    assert "12/12 frames" in result.stderr
    first, second = report["trials"]
    assert first["init_pos_delta_m"] != second["init_pos_delta_m"]
    assert first["init_yaw_delta_rad"] != second["init_yaw_delta_rad"]
    assert first["frames_survived"] == second["frames_survived"] == num_frames
    assert len(report["per_body_metrics"]) == 11
    assert 0.0 < report["peak_torque_util"] <= 1.0
    assert report["torque_rate_rms_nms"] > 0.0

    def check_finite(value):
        if isinstance(value, dict):
            for item in value.values():
                check_finite(item)
        elif isinstance(value, list):
            for item in value:
                check_finite(item)
        elif isinstance(value, (int, float)):
            assert math.isfinite(value)
        else:
            assert isinstance(value, str)

    check_finite(report)
