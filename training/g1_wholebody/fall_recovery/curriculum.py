"""Vertical assistance curriculum for fall recovery."""

from collections import deque
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class PullForceConfig:
    initial_force_n: float = 200.0
    decrement_n: float = 20.0

    fade_start_height: float = 0.55
    zero_force_height: float = 0.70

    success_threshold: float = 0.70
    window_size: int = 256


def vertical_pull_force(
    pelvis_height,
    force_n,
    fade_start=0.55,
    zero_height=0.70,
):
    """World +Z force with exact zero above cutoff."""

    if zero_height <= fade_start:
        raise ValueError("Invalid force fade interval")

    if force_n < 0:
        raise ValueError("Negative assistance force")

    h = pelvis_height.reshape(-1)

    scale = (
        (zero_height - h)
        / (zero_height - fade_start)
    ).clamp(0.0, 1.0)

    force = scale * force_n

    return torch.where(
        h >= zero_height,
        torch.zeros_like(force),
        force,
    )


def world_pull_force(
    pelvis_height,
    force_n,
    fade_start=0.55,
    zero_height=0.70,
):
    fz = vertical_pull_force(
        pelvis_height,
        force_n,
        fade_start,
        zero_height,
    )

    zero = torch.zeros_like(fz)

    return torch.stack(
        (zero, zero, fz), dim=-1
    )


class PullForceCurriculum:
    """Decrease assistance only with fresh evidence."""

    def __init__(self, cfg=None):
        self.cfg = (
            PullForceConfig() if cfg is None else cfg
        )

        c = self.cfg

        if (
            c.initial_force_n < 0
            or c.decrement_n <= 0
            or c.window_size <= 0
            or not 0 < c.success_threshold <= 1
            or c.zero_force_height <= c.fade_start_height
        ):
            raise ValueError("Invalid curriculum config")

        self.force_n = float(c.initial_force_n)

        self.history = deque(
            maxlen=c.window_size
        )

        self.num_reductions = 0

    @property
    def success_rate(self):
        if not self.history:
            return 0.0

        return sum(self.history) / len(self.history)

    def force(self, pelvis_height):
        return world_pull_force(
            pelvis_height,
            self.force_n,
            self.cfg.fade_start_height,
            self.cfg.zero_force_height,
        )

    def observe(self, episode_success):
        """Consume completed episodes at current force.

        At most one decrement per call. Old-stage
        outcomes are discarded after a decrement.
        """

        success = torch.as_tensor(
            episode_success
        ).detach().reshape(-1).cpu()

        if not torch.all(
            (success == 0) | (success == 1)
        ):
            raise ValueError(
                "Expected binary episode success"
            )

        self.history.extend(
            bool(x) for x in success.tolist()
        )

        if self.force_n <= 0:
            return False

        if len(self.history) < self.cfg.window_size:
            return False

        if self.success_rate < self.cfg.success_threshold:
            return False

        self.force_n = max(
            0.0,
            self.force_n - self.cfg.decrement_n,
        )

        self.num_reductions += 1

        self.history.clear()

        return True

    def metrics(self):
        return {
            "Curriculum/pull_force_n": self.force_n,
            "Curriculum/window_success_rate": (
                self.success_rate
            ),
            "Curriculum/window_count": len(self.history),
            "Curriculum/num_reductions": (
                self.num_reductions
            ),
        }

    def state_dict(self):
        return {
            "config": dict(vars(self.cfg)),
            "force_n": self.force_n,
            "history": list(self.history),
            "num_reductions": self.num_reductions,
        }

    def load_state_dict(self, state):
        if state["config"] != dict(vars(self.cfg)):
            raise ValueError(
                "Curriculum config mismatch"
            )

        force = float(state["force_n"])

        if not 0 <= force <= self.cfg.initial_force_n:
            raise ValueError(
                "Invalid checkpoint force"
            )

        history = state["history"]

        if (
            len(history) > self.cfg.window_size
            or any(x not in (0, 1) for x in history)
        ):
            raise ValueError(
                "Invalid checkpoint history"
            )

        self.force_n = force

        self.history.clear()
        self.history.extend(history)

        self.num_reductions = int(
            state["num_reductions"]
        )
