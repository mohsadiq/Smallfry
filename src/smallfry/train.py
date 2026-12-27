import torch
import torch.nn.functional as F
from torch import nn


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


def accumulate_gradients(
    model: nn.Module, x: torch.Tensor, y: torch.Tensor, micro_batch_size: int
) -> float:
    """Forward and backward passes over x and y, [batch, seq], one micro-batch at a time.

    Adds the same gradients to each parameter's .grad as one pass over the whole batch, and
    returns the batch's mean loss. The caller zeroes the gradients and steps the optimisers.
    """
    if x.shape[0] % micro_batch_size != 0:
        raise ValueError(f"a batch of {x.shape[0]} doesn't split into {micro_batch_size}s")
    n_micro = x.shape[0] // micro_batch_size
    total = torch.zeros((), device=x.device)
    for xb, yb in zip(x.split(micro_batch_size), y.split(micro_batch_size), strict=True):
        logits = model(xb)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), yb.reshape(-1))
        # Dividing each micro-batch's mean by their number makes the gradients add up to the
        # whole batch's mean.
        (loss / n_micro).backward()
        total += loss.detach()
    # One .item() per step, so a GPU isn't made to stop and wait after every micro-batch.
    return (total / n_micro).item()
