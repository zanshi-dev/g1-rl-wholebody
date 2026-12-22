"""Recovery deployment parameters derived from Baseline V2."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import yaml

from g1_locomotion.contracts import (
    SDK_JOINT_NAMES,
    POLICY_JOINT_NAMES,
    JOINT_IDS_MAP,
)

from .asset_contract import (
    require,
    sha256_file,
)

from .observations import (
    ACTION_SCALE,
    ACTION_CLIP,
    BETA_MIN,
    BETA_MAX,
    BETA_DEFAULT,
    STEP_DT,
)


def joint_permutation(source_names, target_names):
    """Return indices mapping source values into target order."""

    source = tuple(source_names)
    target = tuple(target_names)

    if (
        len(source) != 29
        or len(target) != 29
        or len(set(source)) != 29
        or len(set(target)) != 29
        or set(source) != set(target)
        or set(source) != set(POLICY_JOINT_NAMES)
    ):
        raise ValueError("Invalid joint name contract")

    lookup = {
        name: i
        for i, name in enumerate(source)
    }

    return tuple(lookup[name] for name in target)


def reorder_joints(values, source_names, target_names):
    """Reorder the last dimension of NumPy or Torch data."""

    permutation = joint_permutation(
        source_names,
        target_names,
    )

    if values.ndim == 0 or values.shape[-1] != 29:
        raise ValueError("Expected last dimension of 29")

    if isinstance(values, torch.Tensor):
        indices = torch.tensor(
            permutation,
            dtype=torch.long,
            device=values.device,
        )

        return values.index_select(-1, indices)

    return np.take(values, permutation, axis=-1)


def vector29(value, name):
    result = np.asarray(value, dtype=np.float64)

    require(
        result.shape == (29,),
        f"{name}: expected 29 values",
    )

    require(
        np.isfinite(result).all(),
        f"{name}: non-finite values",
    )

    return result


@dataclass(frozen=True)
class RecoveryDeployContract:
    source_path: Path
    source_sha256: str

    default_joint_pos: tuple
    stiffness: tuple
    damping: tuple

    joint_names: tuple = POLICY_JOINT_NAMES

    step_dt: float = STEP_DT
    action_scale: float = ACTION_SCALE
    action_clip: float = ACTION_CLIP

    beta_min: float = BETA_MIN
    beta_max: float = BETA_MAX
    beta_default: float = BETA_DEFAULT

    def tensors(self, device="cpu", dtype=torch.float32):
        return {
            name: torch.tensor(
                getattr(self, name),
                device=device,
                dtype=dtype,
            )
            for name in (
                "default_joint_pos",
                "stiffness",
                "damping",
            )
        }


def load_baseline_deploy(path):
    """Load Baseline V2 parameters in explicit policy order."""

    path = Path(path).resolve()

    digest = sha256_file(path)

    with path.open(encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)

    require(
        isinstance(cfg, dict),
        "Invalid deploy YAML",
    )

    sdk_names = tuple(cfg["joint_names"])

    require(
        sdk_names == SDK_JOINT_NAMES,
        "Baseline SDK joint order mismatch",
    )

    require(
        tuple(cfg["joint_ids_map"]) == JOINT_IDS_MAP,
        "Baseline joint_ids_map mismatch",
    )

    action = cfg["actions"]["JointPositionAction"]

    policy_names = tuple(action["joint_names"])

    require(
        policy_names == POLICY_JOINT_NAMES,
        "Baseline action joint order mismatch",
    )

    require(
        joint_permutation(sdk_names, policy_names)
        == JOINT_IDS_MAP,
        "Policy-to-SDK permutation mismatch",
    )

    require(
        abs(float(cfg["step_dt"]) - STEP_DT) < 1e-9,
        "Baseline policy step_dt mismatch",
    )

    baseline_scale = vector29(
        action["scale"],
        "Baseline action scale",
    )

    require(
        np.allclose(
            baseline_scale,
            0.25,
            atol=1e-9,
            rtol=0,
        ),
        "Unexpected Baseline action scale",
    )

    q_default = vector29(
        cfg["default_joint_pos"],
        "default_joint_pos",
    )

    q_offset = vector29(
        action["offset"],
        "action offset",
    )

    require(
        np.allclose(
            q_default,
            q_offset,
            atol=1e-7,
            rtol=0,
        ),
        "Default pose and action offset disagree",
    )

    kp_sdk = vector29(cfg["stiffness"], "stiffness")
    kd_sdk = vector29(cfg["damping"], "damping")

    require(
        np.all(kp_sdk > 0) and np.all(kd_sdk > 0),
        "Invalid PD gains",
    )

    kp_policy = reorder_joints(
        kp_sdk,
        sdk_names,
        policy_names,
    )

    kd_policy = reorder_joints(
        kd_sdk,
        sdk_names,
        policy_names,
    )

    return RecoveryDeployContract(
        source_path=path,
        source_sha256=digest,
        default_joint_pos=tuple(q_default.tolist()),
        stiffness=tuple(kp_policy.tolist()),
        damping=tuple(kd_policy.tolist()),
    )


BASELINE_V2_RELATIVE_PATH = (
    "policies/v2_baseline_v2_seed42/params/deploy.yaml"
)

BASELINE_V2_SHA256 = (
    "1ed3eb9df775e3f1c0acb36a89acb943"
    "e675044d4e28deeea9ad67b299cdebfa"
)


def load_frozen_baseline_deploy(root=None):
    """Load only the qualified Baseline V2 parameters."""

    from .asset_contract import ROOT, verify_hash

    root = ROOT if root is None else Path(root)

    path = root / BASELINE_V2_RELATIVE_PATH

    verify_hash(path, BASELINE_V2_SHA256)

    return load_baseline_deploy(path)
