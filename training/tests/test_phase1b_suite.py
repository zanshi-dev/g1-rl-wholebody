import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
import pytest
import torch
import yaml

from g1_wholebody.motion_reference import MotionReference, POLICY_JOINT_NAMES
from g1_wholebody.rewards import TRACK_BODY_NAMES, body_indices, select_body_state


ROOT = Path(__file__).resolve().parents[2]
SUITE = ROOT / "motion/processed/phase1b_suite"
MANIFEST = json.loads((SUITE / "motion_manifest.json").read_text())
REQUIRED_CLIPS = {
    "walk_natural", "turn_180", "squat_stand", "single_leg_dynamic", "lunge_shift",
}


@pytest.fixture(scope="module")
def joint_contract():
    contract = MANIFEST["action_contract"]
    deployment_bytes = (ROOT / contract["default_joint_pos_source"]).read_bytes()
    assert hashlib.sha256(deployment_bytes).hexdigest() == contract["default_joint_pos_source_sha256"]
    deploy = yaml.safe_load(deployment_bytes)
    assert tuple(deploy["joint_names"][i] for i in deploy["joint_ids_map"]) == POLICY_JOINT_NAMES
    default_q = torch.tensor(deploy["default_joint_pos"])
    assert contract["action_scale"] == 0.25
    assert contract["action_clip"] == 10.0
    assert contract["max_clip_fraction"] == 0.85

    model = mujoco.MjModel.from_xml_path(str(ROOT / "assets/g1/scene_29dof.xml"))
    joint_ids = [model.joint(name).id for name in POLICY_JOINT_NAMES]
    return default_q, model.jnt_range[joint_ids].copy()


def test_manifest_covers_required_clips():
    assert MANIFEST["fps"] == 50
    clips = MANIFEST["clips"]
    ids = {row["clip_id"] for row in clips}
    assert len(ids) == len(clips)
    assert REQUIRED_CLIPS <= ids <= REQUIRED_CLIPS | {"arm_reach"}
    assert {row["difficulty_tier"] for row in clips} == {"easy", "medium", "hard"}
    assert {path.name for path in SUITE.glob("*.npz")} == {row["file"] for row in clips}


@pytest.mark.parametrize("clip", MANIFEST["clips"], ids=lambda row: row["clip_id"])
def test_frozen_clip_loads_and_is_reachable(clip, joint_contract):
    path = SUITE / clip["file"]
    assert path.name == f"{clip['clip_id']}.npz"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == clip["sha256"]
    ref = MotionReference(path, device="cpu")
    assert ref.joint_names == POLICY_JOINT_NAMES
    assert ref.num_frames == clip["frames"]
    assert ref.duration_s == pytest.approx(clip["duration_s"], abs=1e-9)
    assert 4.0 <= ref.duration_s <= 8.0

    frame_ids = torch.tensor([0, ref.num_frames - 1])
    body_state = select_body_state(ref.frame(frame_ids), body_indices(ref.body_names))
    assert body_state.pos.shape == (2, len(TRACK_BODY_NAMES), 3)
    q_preview, qdot_preview = ref.preview(frame_ids)
    assert q_preview.shape == qdot_preview.shape == (2, 3, 29)
    torch.testing.assert_close(q_preview[-1], ref.joint_pos[-1].expand(3, -1))

    default_q, hard_limits = joint_contract
    joint_pos = ref.joint_pos.numpy().astype(np.float64)
    assert (joint_pos >= hard_limits[:, 0]).all()
    assert (joint_pos <= hard_limits[:, 1]).all()
    assert clip["joint_limit_violation_ratio"] == 0.0

    contract = MANIFEST["action_contract"]
    action_scale, action_clip = contract["action_scale"], contract["action_clip"]
    peak_action = ref.validate_action_range(default_q, action_scale, action_clip)
    assert peak_action <= contract["max_clip_fraction"] * action_clip
    assert peak_action == pytest.approx(clip["max_required_action"], abs=1e-6)

    assert 0.0 <= clip["penetration_p95_mm"] <= 20.0
    assert clip["penetration_p95_mm"] <= clip["penetration_max_mm"] <= 40.0
    assert 0.0 <= clip["tracked_bodies_fk_max_mm"] < 1.0
    assert 0.0 <= clip["sole_spheres_fk_max_mm"] < 1.0
