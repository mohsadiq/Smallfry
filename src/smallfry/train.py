"""Training: the learning-rate schedule, gradient accumulation, optimisers, and the loop.

    uv run python -m smallfry.train configs/<name>.toml

The TOML file sets TrainConfig's fields, and its [model] table is the ModelConfig. A run writes
metrics.jsonl, latest.pt and final.json to out_dir. Run the same command after a crash and it
carries on from latest.pt.
"""

import argparse
import json
import math
import os
import time
import tomllib
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from smallfry.config import ModelConfig
from smallfry.data import ShardLoader
from smallfry.model import Smallfry


@dataclass(frozen=True, kw_only=True)
class TrainConfig:
    model: ModelConfig
    data_dir: str  # holds train_*.bin and heldout_*.bin
    out_dir: str  # latest.pt, metrics.jsonl and final.json go here
    batch_size: int  # sequences per optimiser step
    micro_batch_size: int  # sequences per forward and backward pass
    seq_len: int
    total_steps: int
    warmup_steps: int
    peak_lr: float
    optimiser: str = "adamw"
    weight_decay: float = 0.01
    decay_fraction: float = 0.2
    device: str = "auto"  # picks cuda, then mps, then cpu
    dtype: str = "bfloat16"  # "float32" on a Mac and in tests
    compile: bool = True
    seed: int = 0
    data_offset: int = 0  # tokens to skip, so each seed can read its own slice
    log_every: int = 10
    eval_every: int = 250  # 0 turns evaluation off
    eval_tokens: int = 1_000_000
    ckpt_every_minutes: float = 30.0
    save_at_tokens: list[int] = field(default_factory=list)  # weights-only copies
    stop_at_step: int | None = None
    overfit_one_batch: bool = False

    def __post_init__(self) -> None:
        if self.batch_size % self.micro_batch_size != 0:
            raise ValueError("batch_size must be a multiple of micro_batch_size")
        if self.seq_len > self.model.max_seq_len:
            raise ValueError("seq_len can't be more than the model's max_seq_len")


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


def build_optimisers(
    model: nn.Module, name: str, lr: float, weight_decay: float
) -> list[torch.optim.Optimizer]:
    """The optimisers for a run. "adamw" is one AdamW, which decays the 2D weight matrices,
    including the embedding, but not the 1D norm weights."""
    if name != "adamw":
        raise ValueError(f"unknown optimiser {name!r}")
    matrices = [p for p in model.parameters() if p.ndim >= 2]
    vectors = [p for p in model.parameters() if p.ndim < 2]
    groups = [
        {"params": matrices, "weight_decay": weight_decay},
        {"params": vectors, "weight_decay": 0.0},
    ]
    return [torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), eps=1e-8)]


def pick_device(name: str) -> torch.device:
    """name, or for "auto" the best available: cuda, then mps, then cpu."""
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def evaluate(model: nn.Module, loader: ShardLoader, max_tokens: int | None = None) -> float:
    """Mean loss over the loader's first max_tokens tokens, or over all of them for None.

    Scores whole batches only, so up to one batch's worth at the end is left out. Always starts
    from the beginning, so every evaluation of a run scores the same tokens.
    """
    tokens_per_batch = loader.batch_size * loader.seq_len
    n_batches = (loader.total_tokens - 1) // tokens_per_batch
    if max_tokens is not None:
        n_batches = max(1, min(n_batches, max_tokens // tokens_per_batch))
    loader.position = 0
    device = next(model.parameters()).device
    model.eval()
    total = torch.zeros((), device=device)
    for _ in range(n_batches):
        x, y = loader.next_batch()
        logits = model(x.to(device))
        total += F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.to(device).reshape(-1))
    model.train()
    return (total / n_batches).item()


def save_atomically(obj: dict, path: Path) -> None:
    """Saves to a temporary file, then renames it, so a crash mid-save can't destroy the last
    good copy."""
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def append_jsonl(path: Path, record: dict) -> None:
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")


def drop_records_after(path: Path, step: int) -> None:
    """Removes records logged after step, because the run is about to do those steps again."""
    if path.exists():
        lines = [line for line in path.read_text().splitlines() if json.loads(line)["step"] <= step]
        path.write_text("".join(line + "\n" for line in lines))


def train(cfg: TrainConfig) -> None:
    """One training run, with checkpoints. Carries on from out_dir/latest.pt if it exists."""
    if cfg.dtype != "float32" or cfg.compile:
        raise NotImplementedError(
            'bf16 autocast and torch.compile aren\'t written yet: use dtype = "float32" '
            "and compile = false"
        )
    torch.manual_seed(cfg.seed)
    device = pick_device(cfg.device)
    model = Smallfry(cfg.model).to(device)
    optimisers = build_optimisers(model, cfg.optimiser, cfg.peak_lr, cfg.weight_decay)
    data_dir, out_dir = Path(cfg.data_dir), Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_pattern = str(data_dir / "train_*.bin")
    loader = ShardLoader(train_pattern, cfg.batch_size, cfg.seq_len, position=cfg.data_offset)
    heldout = ShardLoader(str(data_dir / "heldout_*.bin"), cfg.micro_batch_size, cfg.seq_len)
    latest, metrics = out_dir / "latest.pt", out_dir / "metrics.jsonl"

    step, hours_before = 0, 0.0
    if latest.exists():
        checkpoint = torch.load(latest, map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["model"])
        for optimiser, state in zip(optimisers, checkpoint["optimisers"], strict=True):
            optimiser.load_state_dict(state)
        step, loader.position = checkpoint["step"], checkpoint["position"]
        hours_before = checkpoint["hours"]
        torch.set_rng_state(checkpoint["rng"])
        print(f"Resuming from {latest} at step {step:,}", flush=True)
    # Without latest.pt, step is 0, so this clears the records of a run that crashed before its
    # first checkpoint.
    drop_records_after(metrics, step)

    tokens_per_step = cfg.batch_size * cfg.seq_len
    last_step = cfg.total_steps
    if cfg.stop_at_step is not None:
        last_step = min(last_step, cfg.stop_at_step)
    overfit_batch = None
    if cfg.overfit_one_batch:
        overfit_batch = ShardLoader(
            train_pattern, cfg.batch_size, cfg.seq_len, position=cfg.data_offset
        ).next_batch()
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"Training {n_params / 1e6:.1f}M parameters on {device}: steps {step:,} to {last_step:,} "
        f"of {cfg.total_steps:,}, {tokens_per_step:,} tokens each",
        flush=True,
    )

    start = last_save = time.time()

    def hours() -> float:
        return hours_before + (time.time() - start) / 3600

    def save_latest() -> None:
        state = {
            "model": model.state_dict(),
            "optimisers": [optimiser.state_dict() for optimiser in optimisers],
            "step": step,
            "position": loader.position,
            "hours": hours(),
            "rng": torch.get_rng_state(),
            "config": asdict(cfg),
        }
        save_atomically(state, latest)

    model.train()
    step_seconds, steps_timed = 0.0, 0
    while step < last_step:
        step_start = time.perf_counter()
        lr = lr_at(step, cfg.peak_lr, cfg.warmup_steps, cfg.total_steps, cfg.decay_fraction)
        for optimiser in optimisers:
            for group in optimiser.param_groups:
                group["lr"] = lr
        x, y = overfit_batch if overfit_batch is not None else loader.next_batch()
        loss = accumulate_gradients(model, x.to(device), y.to(device), cfg.micro_batch_size)
        if not math.isfinite(loss):
            raise RuntimeError(f"the loss is {loss} at step {step + 1:,}")
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for optimiser in optimisers:
            optimiser.step()
        model.zero_grad(set_to_none=True)
        step += 1
        step_seconds += time.perf_counter() - step_start
        steps_timed += 1
        tokens = step * tokens_per_step

        if step % cfg.log_every == 0 or step == 1:
            record = {
                "step": step,
                "tokens": tokens,
                "loss": loss,
                "lr": lr,
                "grad_norm": grad_norm.item(),
                "tokens_per_s": steps_timed * tokens_per_step / step_seconds,
                "hours": hours(),
            }
            append_jsonl(metrics, record)
            print(
                f"step {step:>6,} | loss {loss:.4f} | lr {lr:.2e} | "
                f"grad norm {record['grad_norm']:.3f} | {record['tokens_per_s']:,.0f} tokens/s",
                flush=True,
            )
            step_seconds, steps_timed = 0.0, 0
        if cfg.eval_every > 0 and step % cfg.eval_every == 0:
            heldout_loss = evaluate(model, heldout, cfg.eval_tokens)
            append_jsonl(
                metrics,
                {"step": step, "tokens": tokens, "heldout_loss": heldout_loss, "hours": hours()},
            )
            print(f"step {step:>6,} | held-out loss {heldout_loss:.4f}", flush=True)
        for n in cfg.save_at_tokens:
            if tokens - tokens_per_step < n <= tokens:
                weights = {
                    "model": model.state_dict(),
                    "config": asdict(cfg),
                    "step": step,
                    "tokens": tokens,
                }
                save_atomically(weights, out_dir / f"tokens-{n}.pt")
        if time.time() - last_save >= cfg.ckpt_every_minutes * 60:
            save_latest()
            last_save = time.time()

    save_latest()
    if step < cfg.total_steps:
        print(f"Stopped at step {step:,}", flush=True)
        return
    final = {
        "heldout_loss": evaluate(model, heldout),
        "tokens": step * tokens_per_step,
        "hours": hours(),
        "step": step,
    }
    (out_dir / "final.json").write_text(json.dumps(final, indent=2) + "\n")
    print(
        f"Done: held-out loss {final['heldout_loss']:.4f} over every whole batch of the "
        f"{heldout.total_tokens:,} held-out tokens, after {final['hours']:.2f} hours",
        flush=True,
    )


def load_config(path: str | Path) -> TrainConfig:
    """A TrainConfig from a TOML file whose [model] table holds the ModelConfig."""
    with open(path, "rb") as f:
        settings = tomllib.load(f)
    return TrainConfig(**{**settings, "model": ModelConfig(**settings["model"])})


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Smallfry with the settings in a TOML file.")
    parser.add_argument("config", help="a TOML file, such as configs/tinystories.toml")
    train(load_config(parser.parse_args().config))


if __name__ == "__main__":
    main()
