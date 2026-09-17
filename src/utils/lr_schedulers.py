import math


class LinearWarmupCosineDecay:
    def __init__(
        self,
        warmup_steps: int,
        total_steps: int,
        final_lr_ratio: float,
    ):
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.final_lr_ratio = final_lr_ratio

    def __call__(self, current_step: int) -> float:
        if current_step < self.warmup_steps:
            # Linear warmup
            return float(current_step) / float(max(1, self.warmup_steps))

        # Cosine decay
        progress = float(current_step - self.warmup_steps) / float(
            max(1, self.total_steps - self.warmup_steps)
        )
        progress = min(1.0, max(0.0, progress))  # Clip to [0, 1]

        # Cosine decay from 1.0 to final_lr_ratio
        # formula: final + 0.5 * (initial - final) * (1 + cos(pi * progress))
        # scaled relative to initial lr (which is 1.0 in lambda)

        cosine_part = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.final_lr_ratio + (1.0 - self.final_lr_ratio) * cosine_part


class LinearWarmupStable:
    """Linear warmup followed by a horizon-free constant learning rate."""

    def __init__(self, warmup_steps: int):
        if warmup_steps < 0:
            raise ValueError(f"warmup_steps must be non-negative, got {warmup_steps}")
        self.warmup_steps = int(warmup_steps)

    def __call__(self, current_step: int) -> float:
        if current_step < self.warmup_steps:
            return float(current_step) / float(max(1, self.warmup_steps))
        return 1.0


class LinearWarmupStableCosineDecay:
    """Linear warmup, constant peak rate, then cosine cooldown."""

    def __init__(
        self,
        warmup_steps: int,
        decay_start_step: int,
        total_steps: int,
        final_lr_ratio: float,
    ):
        if total_steps <= 0:
            raise ValueError(f"total_steps must be positive, got {total_steps}")
        if not 0 <= warmup_steps <= decay_start_step < total_steps:
            raise ValueError(
                "Expected 0 <= warmup_steps <= decay_start_step < total_steps, "
                f"got {warmup_steps}, {decay_start_step}, {total_steps}"
            )
        if not 0.0 <= final_lr_ratio <= 1.0:
            raise ValueError(f"final_lr_ratio must be in [0, 1], got {final_lr_ratio}")

        self.warmup_steps = int(warmup_steps)
        self.decay_start_step = int(decay_start_step)
        self.total_steps = int(total_steps)
        self.final_lr_ratio = float(final_lr_ratio)

    def __call__(self, current_step: int) -> float:
        if current_step < self.warmup_steps:
            return float(current_step) / float(max(1, self.warmup_steps))
        if current_step < self.decay_start_step:
            return 1.0

        progress = float(current_step - self.decay_start_step) / float(
            self.total_steps - self.decay_start_step
        )
        progress = min(1.0, max(0.0, progress))
        cosine_part = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.final_lr_ratio + (1.0 - self.final_lr_ratio) * cosine_part
