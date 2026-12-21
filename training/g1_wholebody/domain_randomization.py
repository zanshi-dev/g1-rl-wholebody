"""Phase 1B observation and reset randomization ranges."""

from dataclasses import dataclass

import torch

from .observations import anchor_orientation_6d


@dataclass(frozen=True)
class Sim2SimDRCfg:
    init_pos_xy: float = 0.015
    init_yaw: float = 0.05
    init_q: float = 0.03
    init_qdot: float = 0.10
    base_ang_vel: float = 0.10
    projected_gravity: float = 0.03
    joint_pos_rel: float = 0.01
    joint_vel_rel: float = 0.20
    anchor_orientation_angle: float = 0.02
    ground_friction: tuple[float, float] = (0.6, 1.2)
    torso_mass_delta: tuple[float, float] = (-1.0, 2.0)


def symmetric_noise(value, radius, generator):
    return torch.empty_like(value).uniform_(-radius, radius, generator=generator)


def noisy_actor_terms(terms, pelvis, reference, alignment, cfg, generator):
    noisy = terms.copy()
    for name in ("base_ang_vel", "projected_gravity", "joint_pos_rel", "joint_vel_rel"):
        noisy[name] = terms[name] + symmetric_noise(terms[name], getattr(cfg, name), generator)
    axis = torch.empty_like(pelvis[:, 1:]).normal_(generator=generator)
    axis = torch.nn.functional.normalize(axis, dim=-1)
    half = 0.5 * symmetric_noise(pelvis[:, :1], cfg.anchor_orientation_angle, generator)
    quaternion = torch.cat((half.cos(), axis * half.sin()), dim=-1)
    noisy["anchor_orientation_6d"] = anchor_orientation_6d(pelvis, reference, alignment, quaternion)
    return noisy
