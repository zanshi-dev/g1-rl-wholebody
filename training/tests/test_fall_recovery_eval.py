"""Recovery export, motor parity and MuJoCo smoke tests."""

import numpy as np
import pytest
import torch
import yaml

from g1_wholebody.fall_recovery.multi_critic_ppo import (
    MultiCriticActorCritic,
)

from g1_wholebody.fall_recovery.export import (
    build_deployment_config,
    export_recovery_actor,
)

from g1_wholebody.fall_recovery.asset_contract import (
    verify_recovery_assets,
)

from g1_wholebody.fall_recovery.pose_pool import (
    load_pose_pool,
)

from g1_locomotion.assets.dc_motor_math import (
    dc_motor_effort_bounds,
)

from scripts.eval_fall_recovery_mujoco import (
    wilson_interval,
    motor_bounds,
    motor_torque,
    load_deploy_config,
    load_actor,
    RecoverySimulation,
    summarize,
)


@pytest.fixture(scope="module")
def exported(tmp_path_factory):

    output = tmp_path_factory.mktemp("recovery_export")

    torch.manual_seed(42)

    model = MultiCriticActorCritic(
        hidden_dims=(16, 8)
    )

    # A deterministic zero-action actor.
    # This is not a trained recovery policy.
    with torch.no_grad():

        for parameter in model.actor.parameters():
            parameter.zero_()

    report = export_recovery_actor(model, output)

    return output, report


@pytest.fixture(scope="module")
def simulation(exported):

    output, _ = exported

    policy = output / "exported/policy.onnx"

    config = load_deploy_config(
        output / "params/deploy.yaml",
        policy,
    )

    actor = load_actor(policy)

    return RecoverySimulation(
        verify_recovery_assets()["scene"],
        actor,
        config,
    )


@pytest.fixture(scope="module")
def test_pool():

    return load_pose_pool("test")


def test_recovery_deploy_dimensions():

    config = build_deployment_config()

    assert config["policy_type"] == "fall_recovery"

    assert config["observation_dim"] == 466
    assert config["action_dim"] == 29

    assert config["beta_default"] == 0.6
    assert config["action_scale"] == 0.5
    assert config["action_clip"] == 10.0

    assert config["history_length"] == 5
    assert config["history_layout"] == "term_major"


def test_recovery_motor_limits():

    config = build_deployment_config()

    names = config["joint_names"]

    for name, expected in (
        ("left_hip_pitch_joint", 88.0),
        ("left_knee_joint", 139.0),
        ("left_ankle_roll_joint", 50.0),
        ("left_elbow_joint", 25.0),
        ("left_wrist_yaw_joint", 5.0),
    ):

        index = names.index(name)

        assert config["effort_limit"][index] == (
            pytest.approx(expected)
        )


def test_onnx_export_parity(exported):

    _, report = exported

    assert report["passed"]

    assert report["input_shape"] == [1, 466]
    assert report["output_shape"] == [1, 29]

    assert report["max_abs_error"] < 1e-5


def test_wrong_onnx_hash_rejected(exported, tmp_path):

    output, _ = exported

    config = yaml.safe_load(
        (output / "params/deploy.yaml").read_text()
    )

    config["policy_sha256"] = "0" * 64

    path = tmp_path / "bad_deploy.yaml"

    path.write_text(yaml.safe_dump(config))

    with pytest.raises(ValueError):

        load_deploy_config(
            path,
            output / "exported/policy.onnx",
        )


def test_motor_envelope_numpy_torch_parity():

    config = build_deployment_config()

    rng = np.random.default_rng(42)

    effort = np.asarray(config["effort_limit"])
    saturation = np.asarray(config["saturation_effort"])
    velocity = np.asarray(config["velocity_limit"])

    qdot = rng.uniform(
        -50.0, 50.0, size=(100, 29)
    )

    lo, hi = motor_bounds(
        qdot, effort, saturation, velocity
    )

    torch_lo, torch_hi = dc_motor_effort_bounds(
        torch.from_numpy(qdot),
        torch.from_numpy(effort),
        torch.from_numpy(saturation),
        torch.from_numpy(velocity),
    )

    np.testing.assert_allclose(
        lo, torch_lo.numpy(), atol=1e-10
    )

    np.testing.assert_allclose(
        hi, torch_hi.numpy(), atol=1e-10
    )


def test_motor_zero_position_error():

    config = build_deployment_config()

    for key in (
        "stiffness",
        "damping",
        "effort_limit",
        "saturation_effort",
        "velocity_limit",
    ):
        config[key] = np.asarray(config[key])

    torque = motor_torque(
        np.zeros(29),
        np.zeros(29),
        np.zeros(29),
        config,
    )

    np.testing.assert_array_equal(
        torque, np.zeros(29)
    )


def test_wilson_interval():

    low, high = wilson_interval(100, 100)

    assert low == pytest.approx(
        0.9630065, abs=1e-6
    )

    assert high == pytest.approx(1.0)

    low, high = wilson_interval(0, 100)

    assert low == pytest.approx(0.0)

    assert high == pytest.approx(
        0.0369935, abs=1e-6
    )

    assert wilson_interval(0, 0) is None


def test_mujoco_local_ang_velocity_contract(
    simulation, test_pool
):

    import mujoco as mj

    sample = {
        key: value[0]
        for key, value in test_pool.items()
    }

    simulation.reset(sample)

    angular = np.array([0.2, -0.3, 0.4])

    simulation.data.qvel[
        simulation.root_v + 3:simulation.root_v + 6
    ] = angular

    mj.mj_forward(
        simulation.model,
        simulation.data,
    )

    velocity = np.zeros(6)

    mj.mj_objectVelocity(
        simulation.model,
        simulation.data,
        mj.mjtObj.mjOBJ_XBODY,
        simulation.pelvis,
        velocity,
        1,
    )

    np.testing.assert_allclose(
        velocity[:3], angular, atol=1e-8
    )

    np.testing.assert_allclose(
        simulation.frame()[0, :3].numpy(),
        angular * 0.25,
        atol=1e-6,
    )


@pytest.mark.parametrize("posture_id", range(4))
def test_mujoco_two_samples_per_posture(
    simulation, test_pool, posture_id
):

    selected = np.flatnonzero(
        test_pool["posture_id"] == posture_id
    )[:2]

    rows = []

    for index in selected:

        sample = {
            key: value[index]
            for key, value in test_pool.items()
        }

        result = simulation.run(sample)

        assert result["completed_8s"], result

        assert result["failure"] is None

        assert result["sim_time_s"] == pytest.approx(8.0)

        assert np.isfinite(
            result["torque_rate_rms_nms"]
        )

        assert np.isfinite(
            result["peak_contact_force_n"]
        )

        assert result["peak_torque_util"] <= 1.0001

        if result["stable_standing"]:
            assert result["stand_up_success"]

        assert not np.any(
            simulation.data.xfrc_applied
        )

        assert not np.any(
            simulation.data.qfrc_applied
        )

        rows.append(result)

    summary = summarize(rows)

    assert summary["trials"] == 2

    assert summary["completed_8s_count"] == 2

    assert 0 <= summary["stand_success_rate"] <= 1

    assert 0 <= summary["stable_success_rate"] <= 1
