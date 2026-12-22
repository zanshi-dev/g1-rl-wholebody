#!/usr/bin/env python3
"""Derive recovery collision assets without modifying v1."""

import copy
import hashlib
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

U_SRC = ROOT / "assets/urdf_local/g1_29dof.urdf"
U_DST = U_SRC.with_name("g1_29dof_recovery.urdf")

M_SRC = ROOT / "assets/g1/g1_29dof.xml"
M_DST = M_SRC.with_name("g1_29dof_recovery.xml")

S_SRC = ROOT / "assets/g1/scene_29dof.xml"
S_DST = S_SRC.with_name("scene_29dof_recovery.xml")

EXPECTED_HASHES = {
    U_SRC: (
        "e1dc89366bf96aa33ba4ef211884f6d8"
        "1320ddd2ac6f8b1ad82986e64008be31"
    ),
    M_SRC: (
        "423e28bd718b19f7a65cda539b6f794dd"
        "bb268b4b9bdbd85f4bd982b30729617"
    ),
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_sources():
    for path, expected in EXPECTED_HASHES.items():
        actual = digest(path)
        if actual != expected:
            raise RuntimeError(
                f"Frozen asset changed: {path}\n"
                f"Expected: {expected}\nActual: {actual}"
            )


def write_xml(tree, path):
    ET.indent(tree, space="  ")
    tree.write(
        path,
        encoding="utf-8",
        xml_declaration=True,
    )


def build_urdf():
    tree = ET.parse(U_SRC)
    root = tree.getroot()

    for side in ("left", "right"):
        name = f"{side}_rubber_hand"

        link = root.find(f"link[@name='{name}']")
        assert link is not None
        assert not link.findall("collision")

        visuals = link.findall("visual")
        assert len(visuals) == 1

        visual = visuals[0]
        geometry = visual.find("geometry")
        assert geometry is not None

        mesh = geometry.find("mesh")
        assert mesh is not None

        assert mesh.get("filename").endswith(
            f"{name}.STL"
        )

        collision = ET.SubElement(
            link, "collision",
            {"name": f"{name}_collision"},
        )

        origin = visual.find("origin")

        if origin is not None:
            collision.append(copy.deepcopy(origin))

        collision.append(copy.deepcopy(geometry))

        print(f"URDF: added {name} collision")

    write_xml(tree, U_DST)


def build_mjcf():
    tree = ET.parse(M_SRC)
    root = tree.getroot()

    for side in ("left", "right"):
        hand = f"{side}_rubber_hand"
        wrist = f"{side}_wrist_yaw_link"

        body = root.find(f".//body[@name='{wrist}']")
        assert body is not None

        candidates = [
            geom for geom in body.findall("geom")
            if geom.get("mesh") == hand
        ]

        assert len(candidates) == 1

        visual = candidates[0]

        assert visual.get("contype") == "0"
        assert visual.get("conaffinity") == "0"

        collision = copy.deepcopy(visual)

        collision.set("name", f"{hand}_collision")
        collision.set("contype", "1")
        collision.set("conaffinity", "1")
        collision.set("group", "3")
        collision.set("density", "0")

        body.append(collision)

        print(f"MJCF: added {hand} collision")

    write_xml(tree, M_DST)


def build_scene():
    tree = ET.parse(S_SRC)
    root = tree.getroot()

    includes = [
        node for node in root.iter("include")
        if node.get("file") == M_SRC.name
    ]

    assert len(includes) == 1

    includes[0].set("file", M_DST.name)

    write_xml(tree, S_DST)


def verify_dynamics():
    old = mj.MjModel.from_xml_path(str(S_SRC))
    new = mj.MjModel.from_xml_path(str(S_DST))

    assert (old.nq, old.nv, old.nu) == (36, 35, 29)
    assert (new.nq, new.nv, new.nu) == (36, 35, 29)

    assert old.nbody == new.nbody == 31
    assert new.ngeom == old.ngeom + 2

    # Adding collision geometry must not change
    # the existing rigid-body inertial parameters.
    for field in (
        "body_mass",
        "body_inertia",
        "body_ipos",
        "body_iquat",
        "body_pos",
        "body_quat",
        "jnt_range",
        "jnt_pos",
        "jnt_axis",
        "dof_armature",
        "dof_damping",
        "dof_frictionloss",
        "actuator_gear",
    ):
        np.testing.assert_allclose(
            getattr(old, field),
            getattr(new, field),
            rtol=0,
            atol=1e-12,
            err_msg=f"Dynamics changed: {field}",
        )

    assert abs(new.opt.timestep - 0.002) < 1e-12

    floor = mj.mj_name2id(
        new, mj.mjtObj.mjOBJ_GEOM, "floor"
    )

    assert floor >= 0

    for side in ("left", "right"):
        name = f"{side}_rubber_hand_collision"

        gid = mj.mj_name2id(
            new, mj.mjtObj.mjOBJ_GEOM, name
        )

        assert gid >= 0

        compatible = (
            int(new.geom_contype[gid])
            & int(new.geom_conaffinity[floor])
        ) or (
            int(new.geom_conaffinity[gid])
            & int(new.geom_contype[floor])
        )

        assert compatible

        print(
            f"{name}: geom_id={gid}, "
            f"floor_mask_compatible=True"
        )

    print("\n=== DYNAMICS INVARIANCE ===")
    print("Original total mass:", old.body_mass.sum())
    print("Recovery total mass:", new.body_mass.sum())
    print("Original ngeom:", old.ngeom)
    print("Recovery ngeom:", new.ngeom)
    print("Dynamics invariance: PASS")


def main():
    verify_sources()

    build_urdf()
    build_mjcf()
    build_scene()

    verify_dynamics()
    verify_sources()

    print("\n=== GENERATED ASSETS ===")

    for path in (U_DST, M_DST, S_DST):
        print(path.relative_to(ROOT), digest(path))

    print("\nFrozen v1 assets: UNCHANGED")
    print("Recovery asset generation: PASS")


if __name__ == "__main__":
    main()
