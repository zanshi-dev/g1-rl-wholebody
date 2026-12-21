"""Frame-weighted RSI and failure-driven sampling on clip-local bins."""

import torch


class MotionSampler:
    def __init__(self, clip_lengths, mode="uniform", *, bin_size=50, ema_decay=0.995, generator=None):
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
        self.clip_last_frame = eligible = lengths - 1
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
        self.ema_reached = torch.zeros_like(self.uniform)
        self.ema_clip_done = self.uniform.new_zeros(self.num_clips)
        self.ema_clip_failed = torch.zeros_like(self.ema_clip_done)
        self.ema_clip_completed = torch.zeros_like(self.ema_clip_done)

    def probabilities(self):
        if self.mode == "uniform":
            return self.uniform
        rates = self.ema_fail / (self.ema_reached + 0.1)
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
        return motion_ids, frames

    def update(self, motion_ids, start_frame_ids, end_frame_ids, failed, done):
        """Update per-step EMAs from ended episodes and all bins they visited."""
        failures = failed & done
        completed = done & ~failed & (end_frame_ids >= self.clip_last_frame[motion_ids])
        done_count = done.float()
        first, last = self.first_bin[motion_ids], self.last_bin[motion_ids]
        start = (first + start_frame_ids.clamp_min(0) // self.bin_size).minimum(last)
        end = (first + end_frame_ids.clamp_min(0) // self.bin_size).minimum(last)

        # Difference array for inclusive intervals, with a sentinel beyond the last bin.
        changes = self.ema_reached.new_zeros(self.bin_clip.numel() + 1)
        changes.scatter_add_(0, start, done_count)
        changes.scatter_add_(0, end + 1, -done_count)
        reached = changes[:-1].cumsum(0)
        bin_fail = torch.zeros_like(self.ema_fail).scatter_add_(0, end, failures.float())

        clip_done = torch.zeros_like(self.ema_clip_done).scatter_add_(0, motion_ids, done_count)
        clip_fail = torch.zeros_like(self.ema_clip_failed).scatter_add_(0, motion_ids, failures.float())
        clip_completed = torch.zeros_like(self.ema_clip_completed).scatter_add_(0, motion_ids, completed.float())
        update = 1 - self.ema_decay
        self.ema_reached.lerp_(reached, update)
        self.ema_fail.lerp_(bin_fail, update)
        self.ema_clip_done.lerp_(clip_done, update)
        self.ema_clip_failed.lerp_(clip_fail, update)
        self.ema_clip_completed.lerp_(clip_completed, update)

    def metrics(self):
        probability = self.probabilities()
        clip_share = torch.zeros_like(self.ema_clip_done).scatter_add_(0, self.bin_clip, probability)
        denominator = torch.where(self.ema_clip_done > 0, self.ema_clip_done, 1.0)
        return {
            "sampling_share": clip_share,
            "failure_rate": self.ema_clip_failed / denominator,
            "completion_rate": self.ema_clip_completed / denominator,
            "sampling_entropy": -torch.special.xlogy(probability, probability).sum(),
        }
