"""Deployable motion-tracking actor observation contract."""

import torch


ACTOR_TERMS = (
    ("base_ang_vel", 3),
    ("projected_gravity", 3),
    ("joint_pos_rel", 29),
    ("joint_vel_rel", 29),
    ("last_action", 29),
    ("q_ref_preview", 87),
    ("qdot_ref_preview", 87),
    ("anchor_orientation_6d", 6),
)

ACTOR_DIM = sum(dim for _, dim in ACTOR_TERMS)
ACTION_DIM = 29

assert ACTOR_DIM == 273


def normalize_quat(q):
    return q / torch.linalg.vector_norm(
        q, dim=-1, keepdim=True
    ).clamp_min(1e-8)


def quat_conjugate(q):
    return torch.cat((q[..., :1], -q[..., 1:]), dim=-1)


def quat_mul(a, b):
    """Hamilton product, wxyz convention."""
    aw, ax, ay, az = a.unbind(dim=-1)
    bw, bx, by, bz = b.unbind(dim=-1)

    return torch.stack((
        aw*bw - ax*bx - ay*by - az*bz,
        aw*bx + ax*bw + ay*bz - az*by,
        aw*by - ax*bz + ay*bw + az*bx,
        aw*bz + ax*by - ay*bx + az*bw,
    ), dim=-1)


def yaw_from_quat(q):
    q = normalize_quat(q)
    w, x, y, z = q.unbind(dim=-1)

    return torch.atan2(
        2.0 * (w*z + x*y),
        1.0 - 2.0 * (y*y + z*z),
    )


def yaw_quat(yaw):
    zero = torch.zeros_like(yaw)

    return torch.stack((
        torch.cos(0.5 * yaw),
        zero,
        zero,
        torch.sin(0.5 * yaw),
    ), dim=-1)


def heading_alignment(
    pelvis_quat_start,
    reference_quat_start,
):
    """Constant alignment captured once per tracking episode."""
    delta = (
        yaw_from_quat(pelvis_quat_start)
        - yaw_from_quat(reference_quat_start)
    )

    return yaw_quat(delta)


def quat_to_6d(q):
    """First two rotation matrix columns, column-major."""
    q = normalize_quat(q)
    w, x, y, z = q.unbind(dim=-1)

    return torch.stack((
        1 - 2*(y*y + z*z),
        2*(x*y + w*z),
        2*(x*z - w*y),
        2*(x*y - w*z),
        1 - 2*(x*x + z*z),
        2*(y*z + w*x),
    ), dim=-1)


def anchor_orientation_6d(
    pelvis_quat,
    reference_quat,
    alignment,
    perturbation=None,
):
    target = quat_mul(
        alignment, normalize_quat(reference_quat)
    )

    relative = quat_mul(
        quat_conjugate(normalize_quat(pelvis_quat)),
        target,
    )

    if perturbation is not None:
        relative = quat_mul(relative, perturbation)
    return quat_to_6d(relative)


def build_actor_terms(
    *,
    base_ang_vel,
    projected_gravity,
    joint_pos,
    joint_vel,
    default_joint_pos,
    last_action,
    q_ref_preview,
    qdot_ref_preview,
    pelvis_quat,
    reference_quat,
    alignment,
):
    """Raw observations. No simulator ground-truth translation."""
    N = joint_pos.shape[0]

    if q_ref_preview.shape != (N, 3, 29):
        raise ValueError("Invalid q reference preview")

    if qdot_ref_preview.shape != (N, 3, 29):
        raise ValueError("Invalid qdot reference preview")

    if default_joint_pos.shape not in (
        (29,), (1, 29), (N, 29)
    ):
        raise ValueError("Invalid default joint position")

    for q in (
        pelvis_quat, reference_quat, alignment
    ):
        if q.shape != (N, 4):
            raise ValueError("Invalid quaternion shape")

    terms = {
        "base_ang_vel": base_ang_vel,
        "projected_gravity": projected_gravity,

        "joint_pos_rel": joint_pos - default_joint_pos,

        # Nominal joint velocity is zero.
        "joint_vel_rel": joint_vel,

        "last_action": last_action,

        "q_ref_preview": q_ref_preview.reshape(N, 87),
        "qdot_ref_preview": qdot_ref_preview.reshape(N, 87),

        "anchor_orientation_6d": anchor_orientation_6d(
            pelvis_quat,
            reference_quat,
            alignment,
        ),
    }

    for name, dim in ACTOR_TERMS:
        if terms[name].shape != (N, dim):
            raise ValueError(
                f"{name}: invalid observation shape"
            )

    return terms


def pack_actor_terms(terms, scales=None):
    """Fixed term-major layout; optional explicit scale."""
    expected = {name for name, _ in ACTOR_TERMS}

    if set(terms) != expected:
        raise ValueError("Actor term contract mismatch")

    scales = {} if scales is None else scales

    if set(scales) - expected:
        raise ValueError("Unknown observation scale")

    blocks = []

    for name, dim in ACTOR_TERMS:
        x = terms[name]

        if x.ndim != 2 or x.shape[-1] != dim:
            raise ValueError(
                f"{name}: expected [N, {dim}]"
            )

        blocks.append(x * scales.get(name, 1.0))

    obs = torch.cat(blocks, dim=-1)

    if obs.shape[-1] != ACTOR_DIM:
        raise RuntimeError("Actor dimension mismatch")

    return obs
