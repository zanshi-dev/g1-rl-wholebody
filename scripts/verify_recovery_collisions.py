#!/usr/bin/env python3
"""Verify recovery geometry transforms and MuJoCo contacts."""

import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np

from audit_fall_collisions import urdf_inventory

ROOT = Path(__file__).resolve().parents[1]

URDF = ROOT / "assets/urdf_local/g1_29dof_recovery.urdf"
MJCF = ROOT / "assets/g1/g1_29dof_recovery.xml"
SCENE = ROOT / "assets/g1/scene_29dof_recovery.xml"
OUT = ROOT / "data/fall_poses/collision_verification.json"

POS_TOL = 1e-6
SIZE_TOL = 1e-6
ROT_TOL = 1e-5


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def vec(value, default):
    return np.array(
        value.split() if value else default,
        dtype=np.float64,
    )


def quat_matrix(q):
    q = np.asarray(q, dtype=np.float64)
    q = q / np.linalg.norm(q)

    out = np.empty(9)
    mj.mju_quat2Mat(out, q)

    return out.reshape(3, 3)


def rpy_matrix(rpy):
    r, p, y = rpy

    cr, sr = np.cos(r), np.sin(r)
    cp, sp = np.cos(p), np.sin(p)
    cy, sy = np.cos(y), np.sin(y)

    rx = np.array([
        [1, 0, 0],
        [0, cr, -sr],
        [0, sr, cr],
    ])

    ry = np.array([
        [cp, 0, sp],
        [0, 1, 0],
        [-sp, 0, cp],
    ])

    rz = np.array([
        [cy, -sy, 0],
        [sy, cy, 0],
        [0, 0, 1],
    ])

    return rz @ ry @ rx


def transform(origin):
    t = np.eye(4)

    t[:3, :3] = rpy_matrix(origin["rpy"])
    t[:3, 3] = origin["xyz"]

    return t


def urdf_geom(record):
    t = np.eye(4)

    for item in reversed(record["fixed_chain"]):
        t = t @ transform(item["origin"])

    t = t @ transform(record["local_origin"])

    kind = record["type"]
    params = record["parameters"]

    if kind == "mesh":
        size = vec(params.get("scale"), [1, 1, 1])
        mesh_hash = record["mesh"]["sha256"]

    elif kind == "sphere":
        size = np.array([float(params["radius"])])
        mesh_hash = None

    elif kind == "cylinder":
        size = np.array([
            float(params["radius"]),
            float(params["length"]) / 2,
        ])
        mesh_hash = None

    elif kind == "box":
        size = vec(params["size"], []) / 2
        mesh_hash = None

    else:
        raise ValueError(f"Unsupported URDF geom: {kind}")

    return {
        "type": kind,
        "size": size,
        "mesh_hash": mesh_hash,
        "pos": t[:3, 3],
        "rot": t[:3, :3],
        "source": record["source_link"],
    }


def mjcf_geom(node, mesh_assets):
    kind = node.get("type", "sphere")

    unsupported = {
        "axisangle", "euler", "xyaxes",
        "zaxis", "fromto", "class",
    } & set(node.attrib)

    if unsupported:
        raise ValueError(
            f"Unsupported MJCF geom attributes: {unsupported}"
        )

    pos = vec(node.get("pos"), [0, 0, 0])

    rot = quat_matrix(
        vec(node.get("quat"), [1, 0, 0, 0])
    )

    if kind == "mesh":
        asset = mesh_assets[node.get("mesh")]

        size = asset["scale"]
        mesh_hash = asset["sha256"]

    else:
        size = vec(node.get("size"), [])
        mesh_hash = None

    return {
        "type": kind,
        "size": size,
        "mesh_hash": mesh_hash,
        "pos": pos,
        "rot": rot,
        "source": node.get("mesh", kind),
    }


def compare(a, b):
    if a["type"] != b["type"]:
        return None

    if a["mesh_hash"] != b["mesh_hash"]:
        return None

    if a["size"].shape != b["size"].shape:
        return None

    size_error = float(
        np.max(np.abs(a["size"] - b["size"]))
    )

    pos_error = float(
        np.linalg.norm(a["pos"] - b["pos"])
    )

    # Sphere orientation is physically irrelevant.
    if a["type"] == "sphere":
        rot_error = 0.0
    else:
        rot_error = float(
            np.linalg.norm(a["rot"] - b["rot"])
        )

    if (
        size_error > SIZE_TOL
        or pos_error > POS_TOL
        or rot_error > ROT_TOL
    ):
        return None

    return {
        "urdf_source": a["source"],
        "mjcf_source": b["source"],
        "type": a["type"],
        "size_error": size_error,
        "position_error_m": pos_error,
        "rotation_matrix_error": rot_error,
    }


def geometry_check():
    bodies, inventory, _, _ = urdf_inventory(URDF)

    root = ET.parse(MJCF).getroot()

    compiler = root.find("compiler")
    meshdir = compiler.get("meshdir", "")

    mesh_assets = {}

    for node in root.findall("asset/mesh"):
        if node.get("refpos") or node.get("refquat"):
            raise ValueError(
                "Mesh reference transforms require audit"
            )

        path = MJCF.parent / meshdir / node.get("file")

        mesh_assets[node.get("name")] = {
            "sha256": digest(path),
            "scale": vec(node.get("scale"), [1, 1, 1]),
        }

    model = mj.MjModel.from_xml_path(str(MJCF))

    matches = []
    failures = []

    for body in bodies:
        node = root.find(f".//body[@name='{body}']")
        assert node is not None

        bid = mj.mj_name2id(
            model, mj.mjtObj.mjOBJ_BODY, body
        )

        start = int(model.body_geomadr[bid])
        count = int(model.body_geomnum[bid])

        raw = node.findall("geom")

        # The frozen MJCF uses direct body-local geoms.
        assert len(raw) == count, body

        active = []

        for i, geom in enumerate(raw):
            gid = start + i

            if (
                model.geom_contype[gid]
                or model.geom_conaffinity[gid]
            ):
                active.append(
                    mjcf_geom(geom, mesh_assets)
                )

        expected = [
            urdf_geom(g)
            for g in inventory[body]
        ]

        remaining = list(active)

        for a in expected:
            for i, b in enumerate(remaining):
                result = compare(a, b)

                if result is not None:
                    matches.append({
                        "body": body,
                        **result,
                    })
                    remaining.pop(i)
                    break
            else:
                failures.append(
                    f"Unmatched URDF geometry: "
                    f"{body}/{a['source']}"
                )

        for b in remaining:
            failures.append(
                f"Unmatched MJCF geometry: "
                f"{body}/{b['source']}"
            )

    print("=== GEOMETRY MATCH ===")
    print("Matched collision geoms:", len(matches))
    print("Failures:", len(failures))

    for failure in failures:
        print("-", failure)

    return {
        "matched_count": len(matches),
        "matches": matches,
        "failures": failures,
        "pass": not failures,
    }


def geom_name(model, gid):
    return (
        mj.mj_id2name(
            model, mj.mjtObj.mjOBJ_GEOM, gid
        )
        or f"geom_{gid}"
    )


def contact_records(model, data):
    records = []

    for i in range(data.ncon):
        c = data.contact[i]

        records.append({
            "geom1": int(c.geom1),
            "geom2": int(c.geom2),
            "name1": geom_name(model, c.geom1),
            "name2": geom_name(model, c.geom2),
            "distance_m": float(c.dist),
        })

    return records


def palm_contact_check():
    model = mj.MjModel.from_xml_path(str(SCENE))
    data = mj.MjData(model)

    floor = mj.mj_name2id(
        model, mj.mjtObj.mjOBJ_GEOM, "floor"
    )

    assert floor >= 0

    # Test each palm independently, isolating its
    # collision with the ground from other body geoms.
    original_contype = model.geom_contype.copy()
    original_affinity = model.geom_conaffinity.copy()

    results = {}

    for side in ("left", "right"):
        name = f"{side}_rubber_hand_collision"

        gid = mj.mj_name2id(
            model, mj.mjtObj.mjOBJ_GEOM, name
        )

        assert gid >= 0

        model.geom_contype[:] = 0
        model.geom_conaffinity[:] = 0

        for idx in (floor, gid):
            model.geom_contype[idx] = original_contype[idx]
            model.geom_conaffinity[idx] = original_affinity[idx]

        mj.mj_resetData(model, data)

        data.qpos[2] = 2.0

        mj.mj_forward(model, data)

        # Use compiled mesh vertices and geom transform.
        mesh_id = int(model.geom_dataid[gid])

        start = int(model.mesh_vertadr[mesh_id])
        count = int(model.mesh_vertnum[mesh_id])

        vertices = model.mesh_vert[start:start + count]

        rot = data.geom_xmat[gid].reshape(3, 3)

        world_vertices = (
            vertices @ rot.T + data.geom_xpos[gid]
        )

        min_z = float(world_vertices[:, 2].min())
        floor_z = float(data.geom_xpos[floor, 2])

        # Controlled 1 mm geometric penetration.
        data.qpos[2] += floor_z - min_z - 0.001

        mj.mj_forward(model, data)

        contacts = [
            c for c in contact_records(model, data)
            if {c["geom1"], c["geom2"]} == {floor, gid}
        ]

        force_values = []

        for i in range(data.ncon):
            c = data.contact[i]

            if {int(c.geom1), int(c.geom2)} == {floor, gid}:
                force = np.zeros(6)

                mj.mj_contactForce(model, data, i, force)

                force_values.append(float(force[0]))

        min_dist = min(
            (c["distance_m"] for c in contacts),
            default=None,
        )

        passed = (
            bool(contacts)
            and min_dist is not None
            and -0.005 <= min_dist < 0
        )

        results[side] = {
            "contact_count": len(contacts),
            "min_distance_m": min_dist,
            "normal_forces_n": force_values,
            "contacts": contacts,
            "pass": passed,
        }

        print(
            f"{side}: contacts={len(contacts)}, "
            f"min_dist={min_dist}, pass={passed}"
        )

    model.geom_contype[:] = original_contype
    model.geom_conaffinity[:] = original_affinity

    return results


def nominal_self_contact_check():
    old = mj.MjModel.from_xml_path(str(
        ROOT / "assets/g1/scene_29dof.xml"
    ))

    new = mj.MjModel.from_xml_path(str(SCENE))

    results = {}

    for label, model in (("original", old), ("recovery", new)):
        data = mj.MjData(model)

        mj.mj_resetData(model, data)

        # Lift above the floor to isolate self-collision.
        data.qpos[2] = 2.0

        mj.mj_forward(model, data)

        contacts = []

        for c in contact_records(model, data):
            b1 = model.geom_bodyid[c["geom1"]]
            b2 = model.geom_bodyid[c["geom2"]]

            if b1 != 0 and b2 != 0:
                contacts.append(c)

        palm_contacts = [
            c for c in contacts
            if "rubber_hand_collision" in (
                c["name1"] + c["name2"]
            )
        ]

        deep_palm = [
            c for c in palm_contacts
            if c["distance_m"] < -0.005
        ]

        results[label] = {
            "self_contact_count": len(contacts),
            "palm_contact_count": len(palm_contacts),
            "deep_palm_contact_count": len(deep_palm),
            "palm_contacts": palm_contacts,
        }

        print(label, json.dumps(results[label], indent=2))

    results["pass"] = (
        results["recovery"]["deep_palm_contact_count"] == 0
    )

    return results


def main():
    geometry = geometry_check()

    print("\n=== ISOLATED PALM FLOOR CONTACT ===")
    palms = palm_contact_check()

    print("\n=== DEFAULT QPOS SELF CONTACT ===")
    self_contact = nominal_self_contact_check()

    passed = (
        geometry["pass"]
        and all(x["pass"] for x in palms.values())
        and self_contact["pass"]
    )

    report = {
        "schema_version": 1,
        "status": "PASS" if passed else "BLOCKED",
        "scope": "static_geometry_and_mujoco_contact",
        "asset_hashes": {
            str(p.relative_to(ROOT)): digest(p)
            for p in (URDF, MJCF, SCENE)
        },
        "geometry": geometry,
        "palm_floor_contact": palms,
        "default_qpos_self_contact": self_contact,
        "isaac_runtime_verified": False,
    }

    OUT.write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\n=== FINAL RESULT ===")
    print("Status:", report["status"])
    print("Report:", OUT)

    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
