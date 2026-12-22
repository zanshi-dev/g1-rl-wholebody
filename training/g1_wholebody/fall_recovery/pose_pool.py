"""Frozen recovery reset pools and batched sampling."""

from pathlib import Path

import numpy as np
import torch

from g1_locomotion.contracts import POLICY_JOINT_NAMES

from .asset_contract import (
    ROOT,
    POOL_HASHES,
    ASSET_HASHES,
    require,
    read_json,
    verify_hash,
    verify_pose_pool_audit,
)


POSTURES = ("supine", "prone", "left", "right")

POOL_COUNTS = {
    "train": 1000,
    "test": 400,
}

POOL_SEEDS = {
    "train": 42,
    "test": 9001,
}

COLLECTOR_SHA = (
    "91b42e2c6a2fd6704579dc79a7b1315cb"
    "65a98e60839083cee885b9ac818a76f"
)


def parse_postures(value):
    if isinstance(value, str):
        names = tuple(
            x.strip() for x in value.split(",")
        )
    else:
        names = tuple(value)

    if names == ("all",):
        return POSTURES

    if (
        not names
        or len(set(names)) != len(names)
        or any(name not in POSTURES for name in names)
    ):
        raise ValueError(
            f"Invalid postures: {value!r}. "
            f"Expected all or a subset of {POSTURES}"
        )

    return names


def gravity_from_quat(quat):
    """World gravity rotated into the root frame, wxyz."""

    w, x, y, z = np.moveaxis(quat, -1, 0)

    return np.stack(
        (
            2.0 * (w * y - x * z),
            -2.0 * (w * x + y * z),
            -(1.0 - 2.0 * (x * x + y * y)),
        ),
        axis=-1,
    )


def load_pose_pool(split="train", root=ROOT):
    if split not in POOL_COUNTS:
        raise ValueError(f"Invalid pool split: {split}")

    root = Path(root).resolve()
    data_dir = root / "data/fall_poses"

    verify_pose_pool_audit(root)

    path = data_dir / f"{split}_pool_v1.npz"
    n = POOL_COUNTS[split]

    audit = read_json(
        path.with_suffix(".audit.json")
    )

    require(
        audit["status"] == "PASS"
        and audit["seed"] == POOL_SEEDS[split]
        and audit["total_accepted"] == n
        and audit["pool_sha256"] == POOL_HASHES[split]
        and audit["collector_sha256"] == COLLECTOR_SHA,
        "Pool provenance mismatch",
    )

    require(
        audit["policy_joint_names"]
        == list(POLICY_JOINT_NAMES),
        "Pool policy joint order mismatch",
    )

    require(
        audit["asset_hashes"] == ASSET_HASHES,
        "Pool recovery asset mismatch",
    )

    verify_hash(
        root / "scripts/collect_fall_poses.py",
        COLLECTOR_SHA,
    )

    with np.load(path, allow_pickle=False) as source:
        data = {
            key: source[key].copy()
            for key in source.files
        }

    shapes = {
        "root_pos": (n, 3),
        "root_quat_wxyz": (n, 4),
        "joint_pos": (n, 29),
        "posture_id": (n,),
        "projected_gravity": (n, 3),
        "settle_time_s": (n,),
        "penetration_m": (n,),
    }

    require(
        set(data) == set(shapes),
        "Unexpected NPZ field schema",
    )

    for key, shape in shapes.items():
        array = data[key]

        require(
            array.shape == shape,
            f"Invalid shape: {key}",
        )

        require(
            np.isfinite(array).all(),
            f"Non-finite values: {key}",
        )

    ids = data["posture_id"]

    require(
        np.issubdtype(ids.dtype, np.integer)
        and np.all((ids >= 0) & (ids < 4)),
        "Invalid posture IDs",
    )

    require(
        np.all(
            np.bincount(ids, minlength=4) == n // 4
        ),
        "Unexpected posture distribution",
    )

    quat = data["root_quat_wxyz"]

    require(
        np.max(
            np.abs(np.linalg.norm(quat, axis=1) - 1)
        ) <= 1e-6,
        "Invalid root quaternion norm",
    )

    require(
        np.max(
            np.abs(
                gravity_from_quat(quat)
                - data["projected_gravity"]
            )
        ) <= 1e-6,
        "Quaternion/gravity convention mismatch",
    )

    require(
        np.all(data["root_pos"][:, 2] > 0),
        "Invalid root height",
    )

    require(
        np.all(data["penetration_m"] >= 0)
        and np.all(data["penetration_m"] <= 0.005),
        "Invalid initial penetration",
    )

    require(
        np.all(data["settle_time_s"] >= 0.5)
        and np.all(
            data["settle_time_s"] <= 8.0 + 1e-9
        ),
        "Invalid settling time",
    )

    return data


class RecoveryPosePool:
    """Device-resident, uniformly sampled reset states."""

    def __init__(
        self,
        split="train",
        postures="all",
        device="cpu",
        root=ROOT,
    ):
        self.split = split
        self.postures = parse_postures(postures)
        self.device = torch.device(device)

        data = load_pose_pool(split, root)

        self.data = {
            key: torch.as_tensor(
                array,
                dtype=(
                    torch.long
                    if key == "posture_id"
                    else torch.float32
                ),
                device=self.device,
            )
            for key, array in data.items()
        }

        allowed = [
            POSTURES.index(name)
            for name in self.postures
        ]

        mask = torch.zeros(
            POOL_COUNTS[split],
            dtype=torch.bool,
            device=self.device,
        )

        for pid in allowed:
            mask |= self.data["posture_id"] == pid

        self.indices = torch.where(mask)[0]

        require(
            self.indices.numel() > 0,
            "Empty filtered pose pool",
        )

    def __len__(self):
        return self.indices.numel()

    def sample(self, count, *, generator=None):
        if count <= 0:
            raise ValueError("count must be positive")

        selected = torch.randint(
            len(self),
            (count,),
            device=self.device,
            generator=generator,
        )

        ids = self.indices[selected]

        result = {
            key: value[ids]
            for key, value in self.data.items()
        }

        result["sample_id"] = ids

        result["root_lin_vel_w"] = torch.zeros_like(
            result["root_pos"]
        )

        result["root_ang_vel_w"] = torch.zeros_like(
            result["root_pos"]
        )

        result["joint_vel"] = torch.zeros_like(
            result["joint_pos"]
        )

        return result
