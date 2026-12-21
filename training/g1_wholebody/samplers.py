"""Frame-weighted RSI and failure-driven sampling on clip-local bins."""

import torch


class MotionSampler:
    def __init__(self, clip_lengths, mode="uniform", *, bin_size=50, ema_decay=0.95, generator=None):
        if mode not in ("uniform", "adaptive"):
            raise ValueError(f"Unknown motion sampler {mode!r}")
        lengths = torch.as_tensor(clip_lengths, dtype=torch.long)
        if lengths.ndim != 1 or lengths.numel() == 0 or (lengths < 2).any():
            raise ValueError("Each clip must contain at least two frames")
        if bin_size < 1 or not 0 <= ema_decay < 1:
            raise ValueError("Invalid bin size or EMA decay")

        self.mode = mode
        self.generator = generator
        self.bin_size = bin_size
        self.ema_decay = ema_decay
        self.uniform_fraction = 0.2
        self.device = lengths.device
        self.num_clips = lengths.numel()

        # The final frame is an outcome, never an RSI start.
        eligible = lengths - 1
        counts = (eligible + bin_size - 1) // bin_size
        self.first_bin = counts.cumsum(0) - counts
        self.last_bin = self.first_bin + counts - 1
        self.bin_clip = torch.arange(self.num_clips, device=self.device).repeat_interleave(counts)
        bins = torch.arange(self.bin_clip.numel(), device=self.device)
        self.bin_start = (bins - self.first_bin[self.bin_clip]) * bin_size
        self.bin_frames = (eligible[self.bin_clip] - self.bin_start).clamp_max(bin_size)
        self.uniform = self.bin_frames.float() / eligible.sum()
        self.same_clip_next = self.bin_clip[:-1] == self.bin_clip[1:]

        self.ema_fail = torch.zeros_like(self.uniform)
        self.ema_total = torch.zeros_like(self.uniform)
        self.clip_draws = torch.zeros(self.num_clips, dtype=torch.long, device=self.device)
        self.clip_done = torch.zeros_like(self.clip_draws)
        self.clip_failed = torch.zeros_like(self.clip_draws)

    def probabilities(self):
        if self.mode == "uniform":
            return self.uniform
        rates = self.ema_fail / self.ema_total.clamp_min(1.0)
        weights = rates.clone()
        weights[:-1] += 0.5 * rates[1:] * self.same_clip_next
        total = weights.sum()
        fail = weights / total.clamp_min(torch.finfo(weights.dtype).tiny)
        mixed = self.uniform_fraction * self.uniform + (1 - self.uniform_fraction) * fail
        return torch.where(total > 0, mixed, self.uniform)

    def sample(self, num_envs):
        if num_envs == 0:
            empty = self.bin_clip[:0]
            return empty, empty
        bins = torch.multinomial(self.probabilities(), num_envs, replacement=True, generator=self.generator)
        motion_ids = self.bin_clip[bins]
        offsets = torch.rand(num_envs, device=self.device, generator=self.generator)
        frames = self.bin_start[bins] + (offsets * self.bin_frames[bins]).long()
        self.clip_draws.scatter_add_(0, motion_ids, torch.ones_like(motion_ids))
        return motion_ids, frames

    def update(self, motion_ids, frame_ids, failed, done):
        """Record terminal outcomes at their end frame, including timeouts in the denominator."""
        failures = failed & done
        self.clip_done.scatter_add_(0, motion_ids, done.long())
        self.clip_failed.scatter_add_(0, motion_ids, failures.long())
        if self.mode == "adaptive":
            bins = (self.first_bin[motion_ids] + frame_ids.clamp_min(0) // self.bin_size).minimum(
                self.last_bin[motion_ids]
            )
            total = torch.zeros_like(self.ema_total).scatter_add_(0, bins, done.float())
            fail = torch.zeros_like(self.ema_fail).scatter_add_(0, bins, failures.float())
            update = 1 - self.ema_decay
            self.ema_total.lerp_(total, update)
            self.ema_fail.lerp_(fail, update)

    def metrics(self):
        probability = self.probabilities()
        return {
            "sampling_share": self.clip_draws.float() / self.clip_draws.sum().clamp_min(1),
            "failure_rate": self.clip_failed.float() / self.clip_done.clamp_min(1),
            "sampling_entropy": -torch.special.xlogy(probability, probability).sum(),
        }
