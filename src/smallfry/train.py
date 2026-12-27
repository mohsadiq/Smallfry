def lr_at(
    step: int,
    peak_lr: float,
    warmup_steps: int,
    total_steps: int,
    decay_fraction: float = 0.2,
) -> float:
    """The learning rate at a step: a linear warmup, flat at peak_lr, then a linear decay to
    zero over the last decay_fraction of the steps (the WSD schedule)."""
    warmup = (step + 1) / warmup_steps if warmup_steps > 0 else 1.0
    decay_steps = decay_fraction * total_steps
    decay = (total_steps - step) / decay_steps if decay_steps > 0 else 1.0
    # Each factor is 1 or more outside its own phase, so the smallest one sets the rate.
    return peak_lr * max(0.0, min(1.0, warmup, decay))
