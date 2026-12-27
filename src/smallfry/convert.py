import json
from pathlib import Path

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    LlamaConfig,
    LlamaForCausalLM,
    PreTrainedConfig,
)

from smallfry.config import ModelConfig
from smallfry.model import Smallfry

TOKENIZER_ID = "HuggingFaceTB/SmolLM2-135M"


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


def save_hf(model: Smallfry, out_dir: str | Path) -> None:
    """Writes a Hugging Face Llama folder that Transformers, lm-eval and llama.cpp can load."""
    config = model.config
    hf = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=config.vocab_size,
            hidden_size=config.d_model,
            intermediate_size=config.d_ff,
            num_hidden_layers=config.n_layers,
            num_attention_heads=config.n_heads,
            num_key_value_heads=config.n_kv_heads,
            head_dim=config.head_dim,
            max_position_embeddings=config.max_seq_len,
            rms_norm_eps=config.rms_norm_eps,
            initializer_range=config.init_std,
            rope_parameters={"rope_type": "default", "rope_theta": config.rope_theta},
            tie_word_embeddings=True,
            bos_token_id=0,
            eos_token_id=0,
        )
    )
    state = {f"model.{name}": tensor for name, tensor in model.state_dict().items()}
    state["lm_head.weight"] = state["model.embed_tokens.weight"]
    hf.load_state_dict(state, strict=True)
    hf.save_pretrained(out_dir)

    AutoTokenizer.from_pretrained(TOKENIZER_ID).save_pretrained(out_dir)
    # Smallfry never trains with a start token, so stop llama.cpp from adding one.
    path = Path(out_dir) / "tokenizer_config.json"
    tokenizer_config = json.loads(path.read_text())
    tokenizer_config["add_bos_token"] = False
    path.write_text(json.dumps(tokenizer_config, indent=2, ensure_ascii=False) + "\n")
