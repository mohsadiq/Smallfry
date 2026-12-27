import math

import torch
from transformers.models.llama.modeling_llama import LlamaRMSNorm

from smallfry.config import ModelConfig
from smallfry.model import RMSNorm, apply_rope, rope_cos_sin


def test_smollm2_config():
    cfg = ModelConfig.smollm2_135m()
    assert (cfg.vocab_size, cfg.d_model, cfg.n_layers) == (49152, 576, 30)
    assert (cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, cfg.d_ff) == (9, 3, 64, 1536)
    assert cfg.rope_theta == 100_000
    assert cfg.max_seq_len == 2048
    assert math.isclose(cfg.init_std, 576**-0.5)


def test_rmsnorm_matches_hugging_face():
    torch.manual_seed(0)
    ours, ref = RMSNorm(576, eps=1e-5), LlamaRMSNorm(576, eps=1e-5)
    weight = torch.randn(576)
    with torch.no_grad():
        ours.weight.copy_(weight)
        ref.weight.copy_(weight)
    x = torch.randn(2, 8, 576)
    torch.testing.assert_close(ours(x), ref(x))


def test_rmsnorm_output_has_unit_rms():
    norm = RMSNorm(576, eps=1e-5)
    y = norm(torch.randn(4, 576) * 7)
    torch.testing.assert_close(y.pow(2).mean(-1).sqrt(), torch.ones(4), atol=1e-3, rtol=0)


def test_rope_shapes():
    cos, sin = rope_cos_sin(seq_len=16, head_dim=64, theta=100_000.0)
    assert cos.shape == sin.shape == (16, 64)


def test_rope_position_zero_is_unchanged():
    cos, sin = rope_cos_sin(seq_len=16, head_dim=64, theta=100_000.0)
    x = torch.randn(1, 2, 16, 64)
    torch.testing.assert_close(apply_rope(x, cos, sin)[:, :, 0], x[:, :, 0])


def test_rope_keeps_vector_length():
    cos, sin = rope_cos_sin(seq_len=16, head_dim=64, theta=100_000.0)
    x = torch.randn(1, 2, 16, 64)
    torch.testing.assert_close(apply_rope(x, cos, sin).norm(dim=-1), x.norm(dim=-1))


def test_rope_scores_depend_only_on_distance():
    cos, sin = rope_cos_sin(seq_len=32, head_dim=64, theta=100_000.0)
    q = torch.randn(64).repeat(1, 1, 32, 1)  # the same vector at every position
    k = torch.randn(64).repeat(1, 1, 32, 1)
    rq, rk = apply_rope(q, cos, sin)[0, 0], apply_rope(k, cos, sin)[0, 0]
    # A query at 5 and a key at 2 are 3 apart, and so are 20 and 17.
    torch.testing.assert_close(rq[5] @ rk[2], rq[20] @ rk[17], atol=1e-4, rtol=1e-4)
