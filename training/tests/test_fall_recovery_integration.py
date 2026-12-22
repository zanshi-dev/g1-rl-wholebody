"""CPU integration tests for frozen recovery contracts."""

import numpy as np
import pytest
import torch

from g1_wholebody.fall_recovery.asset_contract import (
    RecoveryContractError,
    sha256_file,
    verify_hash,
    verify_recovery_assets,
    verify_pose_pool_audit,
)

from g1_wholebody.fall_recovery.pose_pool import (
    POSTURES,
    RecoveryPosePool,
    gravity_from_quat,
    load_pose_pool,
    parse_postures,
)

from g1_wholebody.fall_recovery.critic_observations import (
    ACTOR_DIM,
    CRITIC_DIM,
    CRITIC_SLICES,
    PRIVILEGED_TERMS,
    build_critic_obs,
)


def test_recovery_asset_contract():
    result = verify_recovery_assets()

    assert result["urdf"].is_file()
    assert result["mjcf"].is_file()
    assert result["scene"].is_file()


def test_isaac_gate_contract():
    result = verify_recovery_assets()

    if result["isaac_runtime_verified"]:
        verify_recovery_assets(require_isaac=True)
    else:
        with pytest.raises(
            RecoveryContractError,
            match="Gate 0",
        ):
            verify_recovery_assets(require_isaac=True)


def test_hash_rejects_modified_file(tmp_path):
    path = tmp_path / "sample.txt"
    path.write_text("original")

    digest = sha256_file(path)

    verify_hash(path, digest)

    path.write_text("modified")

    with pytest.raises(
        RecoveryContractError,
        match="SHA-256 mismatch",
    ):
        verify_hash(path, digest)


def test_missing_asset_root(tmp_path):
    with pytest.raises(RecoveryContractError):
        verify_recovery_assets(tmp_path)


def test_pose_audit_chain():
    report = verify_pose_pool_audit()

    assert report["total_samples"] == 1400
    assert report["safety_failure_events"] == 0


@pytest.mark.parametrize(
    "split,count",
    [("train", 1000), ("test", 400)],
)
def test_frozen_pool_schema(split, count):
    data = load_pose_pool(split)

    assert data["joint_pos"].shape == (count, 29)
    assert data["root_quat_wxyz"].shape == (count, 4)

    np.testing.assert_array_equal(
        np.bincount(data["posture_id"]),
        np.full(4, count // 4),
    )


@pytest.mark.parametrize(
    "name,pid",
    list(zip(POSTURES, range(4))),
)
def test_single_posture_sampling(name, pid):
    pool = RecoveryPosePool(postures=name)

    assert len(pool) == 250

    sample = pool.sample(64)

    assert torch.all(sample["posture_id"] == pid)
    assert sample["joint_pos"].shape == (64, 29)


def test_two_posture_filter():
    pool = RecoveryPosePool(
        postures="supine,prone"
    )

    assert len(pool) == 500

    sample = pool.sample(512)

    assert set(
        sample["posture_id"].tolist()
    ) == {0, 1}


def test_all_posture_filter():
    pool = RecoveryPosePool(postures="all")

    assert len(pool) == 1000


def test_independent_test_pool():
    pool = RecoveryPosePool(
        split="test",
        postures="all",
    )

    assert len(pool) == 400


@pytest.mark.parametrize(
    "value",
    [
        "",
        "unknown",
        "all,supine",
        "supine,supine",
    ],
)
def test_invalid_posture_selection(value):
    with pytest.raises(ValueError):
        parse_postures(value)


def test_deterministic_sampling():
    pool = RecoveryPosePool()

    g1 = torch.Generator().manual_seed(123)
    g2 = torch.Generator().manual_seed(123)

    a = pool.sample(64, generator=g1)
    b = pool.sample(64, generator=g2)

    for key in a:
        assert torch.equal(a[key], b[key])


def test_reset_velocities_are_zero():
    pool = RecoveryPosePool()

    sample = pool.sample(32)

    assert sample["root_lin_vel_w"].shape == (32, 3)
    assert sample["root_ang_vel_w"].shape == (32, 3)
    assert sample["joint_vel"].shape == (32, 29)

    for key in (
        "root_lin_vel_w",
        "root_ang_vel_w",
        "joint_vel",
    ):
        assert torch.count_nonzero(sample[key]) == 0


def test_gravity_identity():
    quat = np.array([[1.0, 0.0, 0.0, 0.0]])

    np.testing.assert_allclose(
        gravity_from_quat(quat),
        [[0.0, 0.0, -1.0]],
        atol=1e-12,
    )


def test_gravity_quaternion_sign_invariance():
    data = load_pose_pool("train")
    q = data["root_quat_wxyz"]

    np.testing.assert_allclose(
        gravity_from_quat(q),
        gravity_from_quat(-q),
        atol=1e-12,
    )


def critic_inputs(n=4):
    fields = {}

    offset = 0

    for name, dim in PRIVILEGED_TERMS:
        values = torch.arange(
            offset,
            offset + dim,
            dtype=torch.float32,
        )

        fields[name] = values.repeat(n, 1)
        offset += dim

    fields["remaining_time_ratio"].fill_(0.5)

    return fields


def test_critic_exact_layout():
    actor = torch.arange(
        ACTOR_DIM,
        dtype=torch.float32,
    ).repeat(4, 1)

    fields = critic_inputs()

    result = build_critic_obs(
        actor,
        **fields,
        check_finite=True,
    )

    assert result.shape == (4, CRITIC_DIM)
    assert CRITIC_DIM == 481

    assert torch.equal(result[:, :466], actor)

    for name, value in fields.items():
        assert torch.equal(
            result[:, CRITIC_SLICES[name]],
            value,
        )


def test_critic_accepts_scalar_vectors():
    actor = torch.zeros(4, ACTOR_DIM)
    fields = critic_inputs()

    for name, dim in PRIVILEGED_TERMS:
        if dim == 1:
            fields[name] = fields[name].squeeze(-1)

    result = build_critic_obs(actor, **fields)

    assert result.shape == (4, 481)


def test_critic_rejects_wrong_actor_dim():
    with pytest.raises(ValueError):
        build_critic_obs(
            torch.zeros(4, 465),
            **critic_inputs(),
        )


def test_critic_rejects_wrong_privileged_dim():
    fields = critic_inputs()
    fields["base_lin_vel_b"] = torch.zeros(4, 2)

    with pytest.raises(ValueError):
        build_critic_obs(
            torch.zeros(4, ACTOR_DIM),
            **fields,
        )


def test_critic_rejects_nonfinite():
    fields = critic_inputs()
    fields["pelvis_height"][0, 0] = float("nan")

    with pytest.raises(ValueError, match="Non-finite"):
        build_critic_obs(
            torch.zeros(4, ACTOR_DIM),
            **fields,
            check_finite=True,
        )


def test_critic_rejects_invalid_time_ratio():
    fields = critic_inputs()
    fields["remaining_time_ratio"].fill_(1.1)

    with pytest.raises(ValueError, match="outside"):
        build_critic_obs(
            torch.zeros(4, ACTOR_DIM),
            **fields,
            check_finite=True,
        )


def test_critic_gradient_is_finite():
    actor = torch.randn(
        4, ACTOR_DIM,
        requires_grad=True,
    )

    result = build_critic_obs(
        actor,
        **critic_inputs(),
    )

    result.square().mean().backward()

    assert actor.grad is not None
    assert torch.isfinite(actor.grad).all()
