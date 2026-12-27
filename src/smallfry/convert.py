from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, PreTrainedConfig

from smallfry.config import ModelConfig
from smallfry.model import Smallfry


def config_from_hf(hf_config: PreTrainedConfig) -> ModelConfig:
    """The ModelConfig matching a Hugging Face Llama config."""
    rope = hf_config.rope_parameters
    # Anything else would load without errors and give wrong outputs.
    if not hf_config.tie_word_embeddings or rope.get("rope_type", "default") != "default":
        raise ValueError("Smallfry needs tied embeddings and the default RoPE")
    return ModelConfig(
        vocab_size=hf_config.vocab_size,
        d_model=hf_config.hidden_size,
        n_layers=hf_config.num_hidden_layers,
        n_heads=hf_config.num_attention_heads,
        n_kv_heads=hf_config.num_key_value_heads,
        d_ff=hf_config.intermediate_size,
        rope_theta=float(rope["rope_theta"]),
        rms_norm_eps=hf_config.rms_norm_eps,
        max_seq_len=hf_config.max_position_embeddings,
        init_std=hf_config.initializer_range,
    )


def load_from_hf(path_or_id: str | Path) -> Smallfry:
    """A Smallfry holding the weights of a Hugging Face Llama model, in fp32."""
    hf = AutoModelForCausalLM.from_pretrained(path_or_id, dtype=torch.float32)
    model = Smallfry(config_from_hf(hf.config))
    # lm_head.weight is the same tensor as model.embed_tokens.weight.
    state = {
        name.removeprefix("model."): tensor
        for name, tensor in hf.state_dict().items()
        if name != "lm_head.weight"
    }
    model.load_state_dict(state, strict=True)
    return model
