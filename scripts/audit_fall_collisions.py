#!/usr/bin/env python3
"""CPU-only collision inventory for G1 fall recovery assets."""

import argparse
import hashlib
import json
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))

from g1_locomotion.contracts import POLICY_JOINT_NAMES


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def numbers(value, default):
    return [float(x) for x in value.split()] if value else default


def origin(element):
    node = element.find("origin")
    return {
        "xyz": numbers(node.get("xyz"), [0., 0., 0.])
        if node is not None else [0., 0., 0.],
        "rpy": numbers(node.get("rpy"), [0., 0., 0.])
        if node is not None else [0., 0., 0.],
    }


def mesh_record(path):
    path = path.resolve(strict=True)
    return {
        "filename": path.name,
        "sha256": sha256(path),
        "bytes": path.stat().st_size,
    }


def urdf_inventory(path):
    root = ET.parse(path).getroot()

    joints = {
        j.get("name"): j
        for j in root.findall("joint")
    }

    bodies = ["pelvis"] + [
        joints[name].find("child").get("link")
        for name in POLICY_JOINT_NAMES
    ]

    assert len(bodies) == len(set(bodies)) == 30

    fixed = {
        j.find("child").get("link"): {
            "parent": j.find("parent").get("link"),
            "origin": origin(j),
        }
        for j in joints.values()
        if j.get("type") == "fixed"
    }

    def resolve_owner(name):
        chain = []
        visited = set()

        while name in fixed:
            if name in visited:
                raise ValueError("Fixed joint cycle")

            visited.add(name)
            entry = fixed[name]

            chain.append({
                "child": name,
                **entry,
            })

            name = entry["parent"]

        if name not in bodies:
            raise ValueError(f"Unmapped link: {name}")

        return name, chain

    inventory = {name: [] for name in bodies}
    link_records = {}

    for link in root.findall("link"):
        name = link.get("name")
        owner, chain = resolve_owner(name)

        records = []

        for collision in link.findall("collision"):
            geometry = list(collision.find("geometry"))

            if len(geometry) != 1:
                raise ValueError(f"Invalid geometry: {name}")

            geom = geometry[0]

            record = {
                "source_link": name,
                "owner_body": owner,
                "type": geom.tag,
                "parameters": dict(geom.attrib),
                "local_origin": origin(collision),
                "fixed_chain": chain,
            }

            if geom.tag == "mesh":
                record["mesh"] = mesh_record(
                    path.parent / geom.get("filename")
                )

            records.append(record)
            inventory[owner].append(record)

        link_records[name] = {
            "owner_body": owner,
            "collision_count": len(records),
        }

    return bodies, inventory, link_records, fixed


def mujoco_inventory(path):
    model = mj.MjModel.from_xml_path(str(path))

    assert (model.nq, model.nv, model.nu) == (36, 35, 29)
    assert model.nbody == 31

    root = ET.parse(path).getroot()
    compiler = root.find("compiler")

    meshdir = (
        compiler.get("meshdir", "")
        if compiler is not None else ""
    )

    mesh_assets = {}

    for mesh in root.findall("asset/mesh"):
        mesh_assets[mesh.get("name")] = mesh_record(
            path.parent / meshdir / mesh.get("file")
        )

    inventory = {}

    for body_id in range(1, model.nbody):
        name = mj.mj_id2name(
            model, mj.mjtObj.mjOBJ_BODY, body_id
        )

        records = []

        start = int(model.body_geomadr[body_id])
        count = int(model.body_geomnum[body_id])

        for gid in range(start, start + count):
            geom_type = mj.mjtGeom(
                int(model.geom_type[gid])
            ).name

            contype = int(model.geom_contype[gid])
            conaffinity = int(model.geom_conaffinity[gid])

            record = {
                "geom_id": gid,
                "type": geom_type.removeprefix(
                    "mjGEOM_"
                ).lower(),
                "size_compiled": model.geom_size[gid].tolist(),
                "pos_compiled": model.geom_pos[gid].tolist(),
                "quat_wxyz_compiled": (
                    model.geom_quat[gid].tolist()
                ),
                "contype": contype,
                "conaffinity": conaffinity,
                "mask_active": bool(contype or conaffinity),
            }

            if geom_type == "mjGEOM_MESH":
                mesh_id = int(model.geom_dataid[gid])

                mesh_name = mj.mj_id2name(
                    model, mj.mjtObj.mjOBJ_MESH, mesh_id
                )

                record["mesh_name"] = mesh_name
                record["mesh"] = mesh_assets[mesh_name]

            records.append(record)

        inventory[name] = records

    raw_geoms = {
        body.get("name"): [
            dict(g.attrib)
            for g in body.findall("geom")
        ]
        for body in root.iter("body")
    }

    metadata = {
        "nq": model.nq,
        "nv": model.nv,
        "nu": model.nu,
        "nbody": model.nbody,
        "ngeom": model.ngeom,
        "timestep": model.opt.timestep,
        "explicit_pairs": model.npair,
        "excluded_pairs": model.nexclude,
    }

    return inventory, metadata, raw_geoms


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--urdf", type=Path,
        default=ROOT / "assets/urdf_local/g1_29dof.urdf",
    )

    parser.add_argument(
        "--mjcf", type=Path,
        default=ROOT / "assets/g1/g1_29dof.xml",
    )

    parser.add_argument(
        "--json-out", type=Path,
        default=ROOT / "data/fall_poses/collision_audit.json",
    )

    args = parser.parse_args()

    urdf = args.urdf.resolve(strict=True)
    mjcf = args.mjcf.resolve(strict=True)

    bodies, u, links, fixed = urdf_inventory(urdf)
    m, metadata, raw_geoms = mujoco_inventory(mjcf)

    if set(bodies) != set(m):
        raise ValueError("URDF/MJCF body sets differ")

    blockers = []
    warnings = []
    comparison = {}

    allowed_empty = {
        "waist_yaw_link",
        "waist_roll_link",
    }

    for body in bodies:
        ug = u[body]
        mg = [
            g for g in m[body]
            if g["mask_active"]
        ]

        ut = Counter(g["type"] for g in ug)
        mt = Counter(g["type"] for g in mg)

        um = Counter(
            g["mesh"]["sha256"]
            for g in ug if "mesh" in g
        )

        mm = Counter(
            g["mesh"]["sha256"]
            for g in mg if "mesh" in g
        )

        if bool(ug) != bool(mg):
            blockers.append(
                f"One-sided collision coverage: {body}"
            )

        if not ug and not mg and body not in allowed_empty:
            blockers.append(
                f"Missing collision coverage: {body}"
            )

        if ut != mt:
            blockers.append(
                f"Geometry type/count mismatch: {body}"
            )

        if um != mm:
            blockers.append(
                f"Mesh byte hash mismatch: {body}"
            )

        comparison[body] = {
            "urdf_count": len(ug),
            "mujoco_active_count": len(mg),
            "urdf_types": dict(ut),
            "mujoco_types": dict(mt),
            "mesh_hash_multiset_match": um == mm,
            "urdf_geoms": ug,
            "mujoco_geoms": m[body],
            "mujoco_raw_geoms": raw_geoms.get(body, []),
        }

    hand_coverage = {}

    for side in ("left", "right"):
        hand = f"{side}_rubber_hand"
        wrist = f"{side}_wrist_yaw_link"

        urdf_active = links[hand]["collision_count"] > 0

        mjcf_active = any(
            g.get("mesh_name") == hand
            and g["mask_active"]
            for g in m[wrist]
        )

        hand_coverage[side] = {
            "urdf_collision": urdf_active,
            "mujoco_collision": mjcf_active,
        }

        if not urdf_active or not mjcf_active:
            blockers.append(
                f"Missing palm collision: {side}"
            )

    warnings.extend([
        "Isaac cylinder-to-capsule conversion requires "
        "separate recovery configuration.",
        "Compiled MuJoCo mesh frames include mesh "
        "recentring; do not directly compare them "
        "against raw URDF origins.",
        "Mask-active does not prove effective contact.",
        "Geometry transforms are recorded but not yet "
        "numerically matched.",
        "Mesh byte equality does not prove identical "
        "PhysX/MuJoCo cooked collision geometry.",
    ])

    if metadata["explicit_pairs"]:
        blockers.append(
            "Explicit contact pairs require separate audit"
        )

    if metadata["excluded_pairs"]:
        blockers.append(
            "Excluded contact pairs require separate audit"
        )

    report = {
        "schema_version": 1,
        "audit_scope": "static_inventory_precheck",
        "status": "BLOCKED" if blockers else "PRECHECK_PASS",
        "urdf": {
            "path": str(urdf),
            "sha256": sha256(urdf),
        },
        "mjcf": {
            "path": str(mjcf),
            "sha256": sha256(mjcf),
        },
        "mujoco_version": mj.__version__,
        "model": metadata,
        "policy_joint_names": list(POLICY_JOINT_NAMES),
        "body_count": len(bodies),
        "fixed_joint_mapping": fixed,
        "link_inventory": links,
        "hand_coverage": hand_coverage,
        "comparison": comparison,
        "blockers": blockers,
        "warnings": warnings,
    }

    args.json_out.parent.mkdir(
        parents=True, exist_ok=True
    )

    args.json_out.write_text(
        json.dumps(report, indent=2, ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )

    print("=== COLLISION AUDIT ===")

    for body, item in comparison.items():
        print(
            f"{body:32s} "
            f"URDF={item['urdf_count']:2d} "
            f"MJ={item['mujoco_active_count']:2d} "
            f"mesh_hash_match="
            f"{item['mesh_hash_multiset_match']}"
        )

    print("\n=== HAND COVERAGE ===")
    print(json.dumps(hand_coverage, indent=2))

    print("\n=== BLOCKERS ===")
    for item in blockers:
        print("-", item)

    print("\n=== WARNINGS ===")
    for item in warnings:
        print("-", item)

    print("\nStatus:", report["status"])
    print("Report:", args.json_out)

    return 2 if blockers else 0


if __name__ == "__main__":
    raise SystemExit(main())
