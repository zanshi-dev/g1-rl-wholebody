"""CPU tests for recovery deployment parameter mapping."""

import numpy as np
import pytest
import torch
import yaml

from g1_locomotion.contracts import (
    SDK_JOINT_NAMES,
    POLICY_JOINT_NAMES,
    JOINT_IDS_MAP,
)

from g1_wholebody.fall_recovery.asset_contract import (
    RecoveryContractError,
)

from g1_wholebody.fall_recovery.deploy_contract import (
    joint_permutation,
    reorder_joints,
    load_baseline_deploy,
)

from g1_wholebody.fall_recovery.observations import (
    reset_action_from_pose,
    action_to_joint_target,
)

from g1_wholebody.fall_recovery.pose_pool import (
    load_pose_pool,
)


@pytest.fixture
def baseline_cfg():
    q = [
        -0.1, -0.1, 0,
        0, 0, 0,
        0, 0, 0,
        0.3, 0.3, 0.3, 0.3,
        -0.2, -0.2,
        0.25, -0.25,
        0, 0, 0, 0,
        0.97, 0.97,
        0.15, -0.15,
        0, 0, 0, 0,
    ]

    kp = (
        [100, 100, 100, 150, 40, 40] * 2
        + [200, 40, 40]
        + [40] * 14
    )

    kd = (
        [2, 2, 2, 4, 2, 2] * 2
        + [5, 5, 5]
        + [1] * 14
    )

    return {
        "joint_names": list(SDK_JOINT_NAMES),
        "joint_ids_map": list(JOINT_IDS_MAP),
        "step_dt": 0.02,
        "stiffness": kp,
        "damping": kd,
        "default_joint_pos": q,
        "actions": {
            "JointPositionAction": {
                "joint_names": list(POLICY_JOINT_NAMES),
                "scale": [0.25] * 29,
                "offset": q.copy(),
            }
        },
    }


def write_cfg(tmp_path, cfg):
    path = tmp_path / "deploy.yaml"

    path.write_text(
        yaml.safe_dump(cfg),
        encoding="utf-8",
    )

    return path


def test_policy_permutation():
    assert joint_permutation(
        SDK_JOINT_NAMES,
        POLICY_JOINT_NAMES,
    ) == JOINT_IDS_MAP


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_joint_roundtrip(backend):
    values = np.arange(58).reshape(2, 29)

    if backend == "torch":
        values = torch.from_numpy(values)

    policy = reorder_joints(
        values,
        SDK_JOINT_NAMES,
        POLICY_JOINT_NAMES,
    )

    restored = reorder_joints(
        policy,
        POLICY_JOINT_NAMES,
        SDK_JOINT_NAMES,
    )

    np.testing.assert_array_equal(restored, values)


def test_duplicate_joint_rejected():
    names = list(SDK_JOINT_NAMES)
    names[-1] = names[0]

    with pytest.raises(ValueError):
        joint_permutation(names, POLICY_JOINT_NAMES)


def test_wrong_joint_dimension():
    with pytest.raises(ValueError):
        reorder_joints(
            torch.zeros(4, 28),
            SDK_JOINT_NAMES,
            POLICY_JOINT_NAMES,
        )


def test_default_pose_not_reordered(
    tmp_path,
    baseline_cfg,
):
    contract = load_baseline_deploy(
        write_cfg(tmp_path, baseline_cfg)
    )

    assert contract.default_joint_pos == tuple(
        baseline_cfg["default_joint_pos"]
    )


def test_pd_gains_by_joint_name(
    tmp_path,
    baseline_cfg,
):
    contract = load_baseline_deploy(
        write_cfg(tmp_path, baseline_cfg)
    )

    kp = dict(zip(
        contract.joint_names,
        contract.stiffness,
    ))

    kd = dict(zip(
        contract.joint_names,
        contract.damping,
    ))

    for side in ("left", "right"):
        assert kp[f"{side}_knee_joint"] == 150
        assert kd[f"{side}_knee_joint"] == 4

        assert kp[f"{side}_hip_pitch_joint"] == 100
        assert kp[f"{side}_ankle_pitch_joint"] == 40
        assert kd[f"{side}_elbow_joint"] == 1

    assert kp["waist_yaw_joint"] == 200

    for axis in ("yaw", "roll", "pitch"):
        assert kd[f"waist_{axis}_joint"] == 5


def test_recovery_action_parameters(
    tmp_path,
    baseline_cfg,
):
    contract = load_baseline_deploy(
        write_cfg(tmp_path, baseline_cfg)
    )

    assert contract.action_scale == 0.5
    assert contract.action_clip == 10.0
    assert contract.beta_min == 0.4
    assert contract.beta_max == 0.8
    assert contract.beta_default == 0.6
    assert contract.step_dt == 0.02


def test_contract_tensors(tmp_path, baseline_cfg):
    contract = load_baseline_deploy(
        write_cfg(tmp_path, baseline_cfg)
    )

    tensors = contract.tensors(dtype=torch.float64)

    for value in tensors.values():
        assert value.shape == (29,)
        assert value.dtype == torch.float64
        assert torch.isfinite(value).all()


@pytest.mark.parametrize(
    "field",
    [
        "joint_ids_map",
        "joint_names",
        "step_dt",
        "stiffness",
        "default_joint_pos",
    ],
)
def test_invalid_baseline_rejected(
    tmp_path,
    baseline_cfg,
    field,
):
    if field == "step_dt":
        baseline_cfg[field] = 0.01
    elif field == "default_joint_pos":
        baseline_cfg[field][0] += 0.1
    else:
        baseline_cfg[field][0] = (
            baseline_cfg[field][1]
            if field != "stiffness"
            else -1
        )

    with pytest.raises(RecoveryContractError):
        load_baseline_deploy(
            write_cfg(tmp_path, baseline_cfg)
        )


@pytest.mark.parametrize("split", ["train", "test"])
@pytest.mark.parametrize("beta_value", [0.4, 0.6, 0.8])
def test_pool_reset_action_representability(
    tmp_path,
    baseline_cfg,
    split,
    beta_value,
):
    contract = load_baseline_deploy(
        write_cfg(tmp_path, baseline_cfg)
    )

    default = contract.tensors(
        dtype=torch.float64
    )["default_joint_pos"]

    q = torch.from_numpy(
        load_pose_pool(split)["joint_pos"]
    )

    beta = torch.full(
        (len(q), 1),
        beta_value,
        dtype=q.dtype,
    )

    action, residual = reset_action_from_pose(
        q,
        default,
        beta,
    )

    reconstructed, clipped = action_to_joint_target(
        action,
        default,
        beta,
    )

    error = residual.abs().max().item()

    assert error <= 1e-6, (
        f"{split}, beta={beta_value}: "
        f"reset target residual={error:.9f} rad"
    )

    assert action.abs().max() <= 10.0

    torch.testing.assert_close(
        reconstructed,
        q,
        atol=1e-6,
        rtol=0,
    )

    assert torch.equal(action, clipped)


def test_real_frozen_baseline():
    from g1_wholebody.fall_recovery.deploy_contract import (
        BASELINE_V2_SHA256,
        load_frozen_baseline_deploy,
    )

    contract = load_frozen_baseline_deploy()

    assert contract.source_sha256 == BASELINE_V2_SHA256
    assert contract.joint_names == POLICY_JOINT_NAMES

    assert contract.action_scale == 0.5
    assert contract.beta_min == 0.4


@pytest.mark.parametrize("split", ["train", "test"])
def test_real_baseline_reset_representability(split):
    from g1_wholebody.fall_recovery.deploy_contract import (
        load_frozen_baseline_deploy,
    )

    contract = load_frozen_baseline_deploy()

    q = torch.as_tensor(
        load_pose_pool(split)["joint_pos"],
        dtype=torch.float64,
    )

    default = contract.tensors(
        dtype=torch.float64
    )["default_joint_pos"]

    beta = torch.full(
        (len(q), 1),
        contract.beta_min,
        dtype=q.dtype,
    )

    action, residual = reset_action_from_pose(
        q, default, beta
    )

    max_delta = (q - default).abs().max().item()

    beta_required = max_delta / (
        contract.action_scale * contract.action_clip
    )

    print(
        f"split={split}, "
        f"samples={len(q)}, "
        f"max_delta_rad={max_delta:.9f}, "
        f"min_required_beta={beta_required:.9f}, "
        f"max_reset_residual_rad="
        f"{residual.abs().max().item():.12e}"
    )

    assert beta_required <= contract.beta_min + 1e-9
    assert residual.abs().max().item() <= 1e-6
    assert action.abs().max().item() <= 10.0
