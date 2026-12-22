"""Read-only qualification checks for frozen recovery assets."""

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "data/fall_poses"

RECOVERY_URDF = "assets/urdf_local/g1_29dof_recovery.urdf"
RECOVERY_MJCF = "assets/g1/g1_29dof_recovery.xml"
RECOVERY_SCENE = "assets/g1/scene_29dof_recovery.xml"

ASSET_HASHES = {
    RECOVERY_URDF:
        "53cc00afd0dda9123264f8d3a953044fc18"
        "e69c37b27535c6bf4c23d9b043113",
    RECOVERY_MJCF:
        "86824d470e6f42880db7833d27ed80bdf"
        "cce2434b2ce4dfa8daf0cb597c9ed20",
    RECOVERY_SCENE:
        "8c7ae5f3b0e21ed58957324ae5cc737f"
        "86f2620b93551d00c660e9be1017b807",
}

POOL_HASHES = {
    "train":
        "750c16f3ba3fb23e3ef462d7786a30fc10"
        "bc6abe40a03152fa31d35387a3d42d",
    "test":
        "f993af91a35d621f43077935f9a389e6"
        "031ab313ff73eb76f639965629d8ff09",
}


class RecoveryContractError(RuntimeError):
    """A frozen recovery qualification contract was violated."""


def require(condition, message):
    if not condition:
        raise RecoveryContractError(message)


def sha256_file(path):
    path = Path(path)

    if not path.is_file():
        raise RecoveryContractError(
            f"Missing required file: {path}"
        )

    digest = hashlib.sha256()

    with path.open("rb") as stream:
        for chunk in iter(
            lambda: stream.read(1024 * 1024), b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def verify_hash(path, expected):
    actual = sha256_file(path)

    require(
        actual == expected,
        f"SHA-256 mismatch: {path}\n"
        f"Expected: {expected}\n"
        f"Actual:   {actual}",
    )

    return actual


def read_json(path):
    path = Path(path)

    require(
        path.is_file(),
        f"Missing audit manifest: {path}",
    )

    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def verify_recovery_assets(
    root=ROOT,
    *,
    require_isaac=False,
):
    """Validate assets without changing qualification reports."""

    root = Path(root).resolve()
    data = root / "data/fall_poses"

    collision = read_json(
        data / "collision_verification.json"
    )

    require(
        collision.get("schema_version") == 1,
        "Unsupported collision audit schema",
    )

    require(
        collision.get("status") == "PASS",
        "Collision audit did not pass",
    )

    require(
        collision.get("asset_hashes") == ASSET_HASHES,
        "Collision manifest asset hashes differ "
        "from frozen recovery contract",
    )

    for name, expected in ASSET_HASHES.items():
        path = root / name

        require(
            path.is_file(),
            f"Missing recovery asset: {path}. "
            "Run scripts/build_recovery_assets.py first.",
        )

        verify_hash(path, expected)

    geometry = collision["geometry"]

    require(
        geometry["pass"] is True
        and geometry["matched_count"] == 39
        and not geometry["failures"],
        "Recovery collision geometry not qualified",
    )

    for side in ("left", "right"):
        palm = collision["palm_floor_contact"][side]

        require(
            palm["pass"] is True
            and palm["contact_count"] > 0
            and any(
                force > 0
                for force in palm["normal_forces_n"]
            ),
            f"{side} palm contact not qualified",
        )

    require(
        collision["default_qpos_self_contact"]["pass"]
        is True,
        "Default pose self-contact audit failed",
    )

    isaac_verified = collision.get(
        "isaac_runtime_verified"
    )

    require(
        isinstance(isaac_verified, bool),
        "Invalid Isaac verification flag",
    )

    if require_isaac:
        require(
            isaac_verified,
            "Isaac PhysX Gate 0 has not passed",
        )

    return {
        "urdf": root / RECOVERY_URDF,
        "mjcf": root / RECOVERY_MJCF,
        "scene": root / RECOVERY_SCENE,
        "isaac_runtime_verified": isaac_verified,
    }


def verify_pose_pool_audit(root=ROOT):
    root = Path(root).resolve()
    data = root / "data/fall_poses"

    verify_recovery_assets(root)

    report = read_json(data / "pose_pool_audit.json")

    require(
        report.get("schema_version") == 2,
        "Unsupported pose pool audit schema",
    )

    require(
        report.get("status") == "PASS"
        and report.get("static_validity") == "PASS"
        and report.get("dynamic_safety") == "PASS"
        and report.get("total_samples") == 1400
        and report.get("safety_failure_events") == 0,
        "Pose pool qualification failed",
    )

    require(
        report.get("asset_hashes") == ASSET_HASHES,
        "Pose pool asset contract mismatch",
    )

    require(
        report.get("pool_hashes") == POOL_HASHES,
        "Frozen pool hashes mismatch",
    )

    expected_reports = {
        "collision_audit.json",
        "collision_verification.json",
        "pose_pool_static_audit.json",
        "pose_pool_reset_audit.json",
    }

    sources = report["source_report_hashes"]

    require(
        set(sources) == expected_reports,
        "Incomplete source audit chain",
    )

    for name, expected in sources.items():
        verify_hash(data / name, expected)

    for split, expected in POOL_HASHES.items():
        verify_hash(
            data / f"{split}_pool_v1.npz",
            expected,
        )

    return report
