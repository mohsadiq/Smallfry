# Smallfry notes

A lab notebook, written as I go. Every session gets an entry; every rented GPU gets a line in the rental log.

## Rental log

| Date | Machine | Hours | Cost | Running total |
| --- | --- | --- | --- | --- |

No rentals yet.

## 2026-12-27 · First session, steps 0.1–0.3

**Goal:** plan the project and set up the repo.

**Did:**

- Installed `gh` and `hf` and logged in to both.
- Created the uv project: Python 3.12, PyTorch 2.16.0, Transformers 5.27.1, with pytest and ruff set up. 81 packages locked in `uv.lock`.
- Wrote a README, published the repo at github.com/mohsadiq/Smallfry, and added a description and topics.
- Reserved `itxmsh/Smallfry-135M` on Hugging Face as a private repo.

**Numbers:** PyTorch can use the Mac's GPU (MPS: `True`).

**Next:** Step 0.4, look inside SmolLM2-135M.

## 2026-12-27 · First session, step 0.4

**Goal:** look inside SmolLM2-135M, the model Smallfry copies, and learn what each tensor is for.

**Did:**

- Loaded SmolLM2-135M in fp32 and printed its parameters: everything outside the layers, plus layer 0. The other 29 layers have the same shapes.
- Checked each shape against the guide's table, reading every `nn.Linear` weight as `[out, in]`. All match, and there are no biases.
- Confirmed the output layer is tied: `lm_head.weight` is the same tensor as `embed_tokens.weight`, so `named_parameters()` lists it only once.

**Numbers:**

- 134,515,008 parameters, as expected.
- Embedding: 28,311,552 (21%). Each layer: 3,540,096, so 106,202,880 for all 30 (79%). Final norm: 576.
- In each layer, the MLP has 3× the parameters of attention: 2,654,208 vs 884,736.
- An untied output layer would add another 28,311,552, for 162,826,560.
- `initializer_range` is 0.041666…, which is `576 ** -0.5`: the `init_std` for Step 0.5.

**Output:**

```text
model.embed_tokens.weight                          (49152, 576)
model.layers.0.self_attn.q_proj.weight             (576, 576)
model.layers.0.self_attn.k_proj.weight             (192, 576)
model.layers.0.self_attn.v_proj.weight             (192, 576)
model.layers.0.self_attn.o_proj.weight             (576, 576)
model.layers.0.mlp.gate_proj.weight                (1536, 576)
model.layers.0.mlp.up_proj.weight                  (1536, 576)
model.layers.0.mlp.down_proj.weight                (576, 1536)
model.layers.0.input_layernorm.weight              (576,)
model.layers.0.post_attention_layernorm.weight     (576,)
model.norm.weight                                  (576,)
total parameters: 134,515,008
LlamaConfig {
  "architectures": [
    "LlamaForCausalLM"
  ],
  "attention_bias": false,
  "attention_dropout": 0.0,
  "bos_token_id": 0,
  "dtype": "float32",
  "eos_token_id": 0,
  "head_dim": 64,
  "hidden_act": "silu",
  "hidden_size": 576,
  "initializer_range": 0.041666666666666664,
  "intermediate_size": 1536,
  "is_llama_config": true,
  "max_position_embeddings": 8192,
  "mlp_bias": false,
  "model_type": "llama",
  "num_attention_heads": 9,
  "num_hidden_layers": 30,
  "num_key_value_heads": 3,
  "pad_token_id": null,
  "pretraining_tp": 1,
  "rms_norm_eps": 1e-05,
  "rope_interleaved": false,
  "rope_parameters": {
    "rope_theta": 100000,
    "rope_type": "default"
  },
  "tie_word_embeddings": true,
  "transformers_version": "5.27.1",
  "use_cache": true,
  "vocab_size": 49152
}
```

**Next:** Step 0.5, the model config.

## 2026-12-27 · First session, step 0.5

**Goal:** write `ModelConfig`, the settings that every later step reads.

**Did:**

- Wrote `ModelConfig` in `src/smallfry/config.py`: the ten fields from the guide's names table, a `head_dim` property (`d_model // n_heads`), and two presets, `smollm2_135m()` and `tiny()`.
- Made it frozen and keyword-only. A config can't change after a model is built from it, and ten similar-looking numbers can't be passed in the wrong order.
- Compared `smollm2_135m()` with SmolLM2-135M's own config, field by field. The only difference is `max_seq_len`: 2,048, Smallfry's training context, instead of 8,192.
- Ran Step 0.6's `test_smollm2_config` assertions early. All pass.

**Numbers:**

- A Hugging Face Llama built from `smollm2_135m()` has 134,515,008 parameters, the same as SmolLM2-135M in Step 0.4.
- One built from `tiny()` has 3,219,776, and 97.7% of them are the embedding. `head_dim` is 16 and `init_std` is 0.125.

**Next:** Step 0.6, RMSNorm, test first.

## 2026-12-27 · First session, step 0.6

**Goal:** write RMSNorm, test first.

**Did:**

- Copied the guide's three tests into `tests/test_layers.py` and ran them before writing any code. They failed as expected: `ModuleNotFoundError: No module named 'smallfry.model'`.
- Wrote `RMSNorm` in `src/smallfry/model.py`, with the same operations in the same order as Hugging Face's `LlamaRMSNorm`: normalise in fp32, cast back to the input's dtype, then multiply by `weight`.
- Checked it against `LlamaRMSNorm` more strictly than the test does. Forward and backward passes are bit-identical (`torch.equal`) in fp32, bf16 and fp16, on the CPU and on MPS.
- Found that the order matters. Multiplying by `weight` in fp32 and casting back at the very end changes 25.6% of bf16 outputs, by up to 0.031. fp32 outputs don't change.

**Numbers:** `uv run pytest tests/test_layers.py -v` shows 3 passed, in 1.75 seconds.

**Next:** Week 1, Step 1.1, rotary position embeddings (RoPE).
