import json

import numpy as np
import torch

from smallfry.config import ModelConfig
from smallfry.train import TrainConfig, train


def write_tokens(path, n, seed):
    np.random.default_rng(seed).integers(0, 1000, n).astype(np.uint16).tofile(path)


def run(tmp_path, out_name, **overrides):
    cfg = TrainConfig(
        model=ModelConfig.tiny(),
        data_dir=str(tmp_path),
        out_dir=str(tmp_path / out_name),
        batch_size=8,
        micro_batch_size=4,
        seq_len=32,
        total_steps=20,
        warmup_steps=2,
        peak_lr=1e-3,
        device="cpu",
        dtype="float32",
        compile=False,
        seed=0,
        eval_every=0,
        **overrides,
    )
    train(cfg)
    return torch.load(tmp_path / out_name / "latest.pt", weights_only=False)


def test_resumed_run_matches_uninterrupted_run(tmp_path):
    write_tokens(tmp_path / "train_000.bin", 50_000, seed=1)
    write_tokens(tmp_path / "heldout_000.bin", 5_000, seed=2)

    straight = run(tmp_path, "straight")
    stopped = run(tmp_path, "resumed", stop_at_step=10)  # as if it crashed after step 10
    assert stopped["step"] == 10
    resumed = run(tmp_path, "resumed")  # finds latest.pt and carries on

    assert resumed["step"] == straight["step"] == 20
    for name, tensor in straight["model"].items():
        torch.testing.assert_close(resumed["model"][name], tensor, atol=1e-6, rtol=0)


def test_a_fresh_start_replaces_the_old_metrics(tmp_path):
    write_tokens(tmp_path / "train_000.bin", 50_000, seed=1)
    write_tokens(tmp_path / "heldout_000.bin", 5_000, seed=2)

    run(tmp_path, "crashed", stop_at_step=6, log_every=1)
    # As if it crashed before saving latest.pt, so the next run starts again from step 0.
    (tmp_path / "crashed" / "latest.pt").unlink()
    run(tmp_path, "crashed", stop_at_step=3, log_every=1)

    lines = (tmp_path / "crashed" / "metrics.jsonl").read_text().splitlines()
    assert [json.loads(line)["step"] for line in lines] == [1, 2, 3]
