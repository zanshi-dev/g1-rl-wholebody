"""Named configuration and frame mapping for the G1 29-DoF motion tools."""

import os
from hashlib import sha256
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pinocchio as pin

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))
from g1_locomotion.contracts import AMP_KEY_BODIES, POLICY_JOINT_NAMES, VERIFIED_G1_URDF_SHA256

DEFAULT_URDF = Path(os.environ.get("G1_URDF_PATH") or ROOT / "assets/urdf_local/g1_29dof.urdf")
FOOT_NAMES = AMP_KEY_BODIES[:2]
WRIST_NAMES = AMP_KEY_BODIES[2:]


def resolve_urdf(urdf, require_verified=True):
    path = Path(urdf).expanduser().resolve(strict=True)
    digest = sha256(path.read_bytes()).hexdigest()
    if require_verified and digest != VERIFIED_G1_URDF_SHA256:
        raise ValueError(f"{path}: SHA-256 {digest}, expected {VERIFIED_G1_URDF_SHA256}")
    return path, digest


def named_order(names, expected):
    names = tuple(names)
    if len(names) != len(expected) or set(names) != set(expected):
        raise ValueError("joint_names must be a permutation of the 29 G1 joint names")
    return [names.index(name) for name in expected]


class G1Model:
    def __init__(self, urdf):
        self.model = pin.buildModelFromUrdf(str(urdf), pin.JointModelFreeFlyer())
        self.data = self.model.createData()
        if self.model.nq != 36 or self.model.nv != 35 or self.model.joints[1].shortname() != "JointModelFreeFlyer":
            raise ValueError("expected a free-flyer G1 with 29 scalar joints")
        self.joint_ids = ids = [self.model.getJointId(name) for name in POLICY_JOINT_NAMES]
        if any(j >= self.model.njoints or self.model.joints[j].nq != 1 or self.model.joints[j].nv != 1 for j in ids):
            raise ValueError("URDF does not contain the expected 29 named scalar joints")
        self.q_indices = [self.model.joints[j].idx_q for j in ids]
        self.v_indices = [self.model.joints[j].idx_v for j in ids]
        self.lower = self.model.lowerPositionLimit[self.q_indices]
        self.upper = self.model.upperPositionLimit[self.q_indices]
        if not np.isfinite([self.lower, self.upper]).all() or np.any(self.lower >= self.upper):
            raise ValueError("expected finite ordered G1 position limits")
        # 使用 Isaac 的 BFS 关节顺序对应的活动刚体，排除与父 link 合并的固定附件。
        child = {j.attrib["name"]: j.find("child").attrib["link"] for j in ET.parse(urdf).findall("joint")}
        self.body_names = ("pelvis", *(child[name] for name in POLICY_JOINT_NAMES))
        self.body_ids = [self.frame_id(name) for name in self.body_names]

    def frame_id(self, name):
        index = self.model.getFrameId(name, pin.FrameType.BODY)
        if index >= self.model.nframes:
            raise ValueError(f"URDF BODY frame {name!r} missing")
        return index

    def configurations(self, root_pos, root_xyzw, joint_pos):
        q = np.empty((len(joint_pos), self.model.nq))
        q[:, :3] = root_pos
        q[:, 3:7] = root_xyzw  # Pinocchio free-flyer 的四元数为 xyzw。
        q[:, self.q_indices] = joint_pos
        return q
