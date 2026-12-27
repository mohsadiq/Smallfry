from dataclasses import dataclass
from typing import Self


@dataclass(frozen=True, kw_only=True)
class ModelConfig:
    vocab_size: int
    d_model: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    d_ff: int
    rope_theta: float
    rms_norm_eps: float
    max_seq_len: int
    init_std: float

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @classmethod
    def smollm2_135m(cls) -> Self:
        """SmolLM2-135M's settings, with a 2,048-token training context instead of 8,192."""
        return cls(
            vocab_size=49152,
            d_model=576,
            n_layers=30,
            n_heads=9,
            n_kv_heads=3,
            d_ff=1536,
            rope_theta=100_000.0,
            rms_norm_eps=1e-5,
            max_seq_len=2048,
            init_std=576**-0.5,
        )

    @classmethod
    def tiny(cls) -> Self:
        """A small, fast model for tests."""
        return cls(
            vocab_size=49152,
            d_model=64,
            n_layers=2,
            n_heads=4,
            n_kv_heads=2,
            d_ff=128,
            rope_theta=100_000.0,
            rms_norm_eps=1e-5,
            max_seq_len=128,
            init_std=64**-0.5,
        )
