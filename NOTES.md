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

## 2026-12-27 · Week 1, steps 1.1–1.4

**Goal:** write the model: RoPE, attention, the MLP, and the blocks that make the whole network.

**Did:**

- Added the guide's four RoPE tests to `tests/test_layers.py`, and created `tests/test_causal.py`, before writing the code they test. Both failed first with import errors.
- Wrote `rope_cos_sin` and `apply_rope` in the rotate-half layout. Over 2,048 positions, the cosines, sines and rotated queries and keys are bit-identical to Hugging Face's `LlamaRotaryEmbedding` and `apply_rotary_pos_emb`. `apply_rope` casts the cosines and sines to the input's dtype, as Hugging Face does, so bf16 queries and keys will stay bf16 in week 3.
- Wrote `Attention` with Hugging Face's names, using `F.scaled_dot_product_attention(..., is_causal=True, enable_gqa=True)`. Given the same weights, its output is bit-identical to `LlamaAttention` with SDPA, and within 2.1e-7 of the eager version.
- Found that `enable_gqa` works on MPS in PyTorch 2.16, within 2.4e-7 of the CPU, so the `repeat_interleave` fallback isn't needed.
- Wrote the SwiGLU `MLP`. It's bit-identical to `LlamaMLP`.
- Wrote `Block` and `Smallfry`. RoPE's tables are non-persistent buffers, every `nn.Linear` and `nn.Embedding` weight starts from a normal distribution with standard deviation `init_std`, and the output layer is `x @ embed_tokens.weight.T`. A sequence longer than `max_seq_len` raises a clear error instead of a broadcasting one.

**Numbers:**

- `Smallfry(ModelConfig.smollm2_135m())` has 134,515,008 parameters, the same as SmolLM2-135M. Its state dict has 272 tensors, named as Hugging Face's without `model.` and `lm_head.weight`.
- At initialisation, the logits' standard deviation is 1.000, and the loss on random tokens is 11.357, against ln 49,152 + ½ = 11.303. Step 2.1's check should pass.
- `uv run pytest tests/test_layers.py tests/test_causal.py -v` shows 9 passed, in 1.91 seconds.

**Next:** Step 1.5, load SmolLM2's weights.

## 2026-12-27 · Week 1, steps 1.5–1.7

**Goal:** load SmolLM2-135M's weights into Smallfry, generate text, and prove the outputs match Hugging Face's.

**Did:**

- Wrote `load_from_hf` in `src/smallfry/convert.py`. It builds a `ModelConfig` from the Hugging Face config, strips `model.` from each name, drops `lm_head.weight` and loads with `strict=True`. It refuses untied embeddings and scaled RoPE, which would otherwise load without errors and give wrong outputs.
- Wrote `generate` in `src/smallfry/generate.py`: greedy when `temperature=0`, otherwise temperature and optional top-k sampling. It always adds exactly `max_new_tokens`, and feeds in only the last `max_seq_len` tokens. Checked that `top_k=1` gives the greedy tokens, and that `top_k=5` only ever picks one of the 5 best.
- Copied the guide's correctness test into `tests/test_parity.py`. All 3 tests passed on the first run.
- Traced why the logits stop being bit-identical beyond 64 tokens. Forward hooks put the first difference in layer 0's attention, where the queries and keys going into SDPA differed but the values didn't. The cause is the RoPE tables: ours are computed once for all 8,192 positions and sliced, Hugging Face's for just the positions in each call. For 512 positions, 371 of the 65,536 entries differ, by up to 1.2e-7. Tables computed for the same length are identical, and so are all of them with one thread, so it comes from how PyTorch splits a big `cos` and `sin` across threads. It's rounding, not a bug.

**Numbers:**

- Loading SmolLM2-135M takes 2.3 seconds, and all 272 tensors equal Hugging Face's. `uv run pytest tests/test_parity.py -v` shows 3 passed, in 6.3 seconds.
- On the test's 2 × 64 tokens, the logits are bit-identical to Hugging Face's default (SDPA) attention. Hugging Face's own eager and SDPA attention differ by 6.3e-5, and so do ours and eager.
- Over a full 2,048-token context, the largest difference is 7.8e-5, from the RoPE rounding above.
- On MPS, ours matches Hugging Face to 6.8e-5, but differs from the CPU by 2.3e-4. The 1e-4 tolerance only makes sense with both models on the same device.
- The greedy continuation, identical to Hugging Face's for all 50 tokens: "Gravity is the force that holds the Earth and the Moon together. The Moon is a satellite of the Earth. It is a rocky body that orbits the Earth. The Moon is the only natural satellite of the Earth. The Moon is the only".

**Broke:** nothing on the first run. To check that the test would have caught the usual bugs, I broke the model on purpose, one bug at a time, with a throwaway script:

| Bug | Largest logit difference | Greedy continuation | First new tokens |
| --- | --- | --- | --- |
| Interleaved RoPE | 15 | Differs from token 1 | "a force that is the force that keeps the the earth in" |
| `rope_theta` 10,000 instead of 100,000 | 7.0 | Differs from token 3 | "the force of attraction between two objects. It is the force that" |
| `repeat` instead of `repeat_interleave` | 46 | Differs from token 1 | Gibberish |
| No causal mask | 41 | Differs from token 1 | "is {:...} is {:...} is {:...}" |
| RMSNorm without the fp32 upcast | 0 | Identical | The same as the correct model |

- The wrong `rope_theta` is the sneakiest: the text stays fluent and plausible, and only comparing logits gives it away.
- Interleaved RoPE passes all four RoPE unit tests. Only this test tells the layouts apart.
- An fp32 test can't see RMSNorm's precision bug at all. Step 0.6's bf16 comparison is what covers it.

**Next:** Step 1.8, export to Hugging Face format.

## 2026-12-27 · Week 1, step 1.8

**Goal:** export Smallfry to Hugging Face format, so Transformers, lm-eval and llama.cpp can load it.

**Did:**

- Copied the guide's two export tests into `tests/test_export.py`. They failed first with an import error.
- Wrote `save_hf` in `src/smallfry/convert.py`. It builds a `LlamaConfig` from the `ModelConfig`, renames the weights back to Hugging Face's names with `lm_head.weight` sharing the embedding's tensor, and saves the model and SmolLM2-135M's tokenizer. Transformers 5 doesn't write `add_bos_token` at all, so `save_hf` adds `"add_bos_token": false` to `tokenizer_config.json` itself.
- Wrote `scripts/export_hf.py`. It loads a checkpoint with `weights_only=True`, rebuilds the model from `checkpoint["config"]["model"]`, loads `checkpoint["model"]` and calls `save_hf`.
- Exported SmolLM2-135M's weights through `load_from_hf` and `save_hf`. Transformers loads the folder with the output layer still tied, and its logits are bit-identical to SmolLM2-135M's. The exported tokenizer gives the same ids for "Gravity is" and adds no start token.
- Ran `export_hf.py` on a checkpoint holding the same weights with `smollm2_135m()`'s config: `max_position_embeddings` is 2,048, and the logits are again bit-identical.

**Numbers:**

- `model.safetensors` is 538 MB, twice SmolLM2's 269 MB, because it's fp32 rather than bf16. It holds only one copy of the tied embedding: 272 tensors, with no `lm_head.weight`.
- `save_hf` takes 2.2 seconds for the full model.
- `uv run pytest -v` shows 14 passed, in 6.8 seconds. `uv run pytest -m "not slow"` runs the 9 fast tests in 1.8 seconds.

**Next:** Week 2, Step 2.1, loss at initialisation. When writing `train.py`, save `asdict(cfg)` under `"config"` in each checkpoint, so `export_hf.py` can read it.

## 2026-12-27 · Week 2, steps 2.1–2.3

**Goal:** the first pieces of the training loop: a check on the starting loss, the learning-rate schedule and gradient accumulation.

**Did:**

- Copied the guide's three tests into `tests/` before writing any code. The schedule and accumulation tests failed first with import errors. The starting-loss test passed straight away, because Week 1's initialisation was already right.
- Wrote `lr_at` in `src/smallfry/train.py`. It multiplies the peak by the smallest of three factors: the warmup's `(step + 1) / warmup_steps`, 1, and the decay's `(total_steps − step) / decay_steps`. Each factor is 1 or more outside its own phase, so that gives the three cases without any `if`s. A short run whose warmup runs into its decay gets the lower rate instead of a jump.
- Wrote `accumulate_gradients`. It divides each micro-batch's loss by the number of micro-batches before `backward()`. It adds up the losses as a tensor and calls `.item()` once per step, so a GPU doesn't have to stop and wait after every micro-batch.

**Numbers:**

- At initialisation, the logits' standard deviation is 1.0002 and the loss is 11.357, against ln 49,152 + ½ = 11.303. With PyTorch's default embedding initialisation instead, they're 24.0 and 111.7.
- For the main run (11,444 steps, 500 warmup), the learning rate reaches its peak at step 499 and starts to decay at step 9,156.
- Four micro-batches of 2 give the same loss as one batch of 8, to every printed digit, and gradients within 3.4e-8. Forgetting to divide by the number of micro-batches makes the gradients exactly 4× too big, which the test catches.
- `uv run pytest -m "not slow"` shows 13 passed, in 3.4 seconds.

**Next:** Step 2.4, data.

## 2026-12-27 · Week 2, step 2.4

**Goal:** turn text into token shards, and read training batches from them.

**Did:**

- Copied the guide's four data tests into `tests/test_data.py`. They failed first with an import error.
- Wrote `encode_documents`, `split_of` and `ShardLoader` in `src/smallfry/data.py`. The loader finds where a batch starts with a binary search over the shards' starting positions, so a batch can span any number of shards. Over five tiny shards, every starting position gives the same tokens as one concatenated array, including batches that cross four shard boundaries.
- Wrote `scripts/prepare_data.py`, with two differences from the guide's outline. Documents wait in memory as `uint16` arrays, not lists of Python ints: 2 bytes a token instead of about 36, so a 100M-token FineWeb-Edu shard in week 3 needs 200 MB instead of 3.6 GB. And `heldout.jsonl` is written in the same shuffled order as the held-out tokens. The script refuses to write into a folder that already holds shards, because the loader would read any leftovers as part of the new data.
- Prepared TinyStories, then decoded 300 tokens from the middle of `train_002.bin` and read them: whole stories, separated by `<|endoftext|>`.

**Numbers:**

- 50,000,007 train tokens in 5 shards and 200,113 held-out tokens in 1: 97 MB from 262,000 stories, in 26 seconds. That's 221 tokens a story, and the largest token id is 49,150.
- The held-out target sets how much is read. At 1 document in 300, 200K held-out tokens takes about 262,000 stories, while 50M train tokens needs only 226,497.
- No held-out story appears in training: hashing each document's tokens, the two sets don't overlap. TinyStories repeats itself, though: 4,084 training stories are copies of others.
- `heldout.jsonl`, tokenized again, gives exactly `heldout_000.bin`.

**Broke:** the first full run crashed after 2 shards with an `IndexError` inside Transformers. One batch of 1,000 stories held no held-out story, which happens to about 1 batch in 30 ((299/300)^1000 = 3.5%), and the tokenizer can't take an empty list. `encode_documents([])` now returns `[]`, and a new test in `tests/test_data.py` checks it.

**Next:** Step 2.5, the training loop.

## 2026-12-27 · Week 2, steps 2.5–2.6

**Goal:** a training loop that resumes exactly, and proof that it can learn.

**Did:**

- Copied the guide's resume test into `tests/test_resume.py`. It failed first with an import error.
- Wrote `TrainConfig`, `build_optimisers`, `train` and the command line in `src/smallfry/train.py`. `TrainConfig` is frozen and keyword-only, like `ModelConfig`, and checks that the batch splits into micro-batches and that `seq_len` fits the model. Checkpoints hold the model, the optimiser states, the step, the loader position, the hours so far, the random-number state and `asdict(cfg)`, which `export_hf.py` reads. They're written to a temporary file and then renamed.
- Added a few things the guide's outline leaves out. Each is cheap now and expensive to discover on a rented GPU:
  - The held-out loader opens at the start, so missing held-out shards fail at once, not at the end of the run.
  - A run that has reached `stop_at_step` stops again straight away when rerun. Otherwise week 3's timing config, rerun with a new micro-batch size, would resume and carry on to step 11,444.
  - Resuming drops any `metrics.jsonl` lines logged after the checkpoint, because those steps run again. Otherwise a crash between checkpoints leaves the same steps twice in the loss curve.
  - A loss that isn't finite stops the run with an error.
  - Every metrics line records the hours so far, carried across resumes, for week 5's plots against hours.
  - The `tokens-<n>.pt` milestone copies hold the config as well as the weights, as Step 6.1 asks, and `export_hf.py` exports them.
  - `dtype = "bfloat16"` or `compile = true` raises an error until week 3 adds them, instead of silently training in fp32.
- Added `configs/overfit.toml` for Step 2.6: the `tiny()` model, one batch of 8 × 128 tokens, 300 steps, 10 warmup steps and a peak learning rate of 1e-3. It ran on the Mac's GPU (MPS), the loop's first run there.

**Numbers:**

- The resumed run's weights are bit-identical to the uninterrupted run's: the largest difference is 0.
- Overfitting: the loss falls from 11.24 to 0.66 at step 100, first drops below 0.1 at step 140, and ends at 0.0051. The guide's fallback of 3e-3 wasn't needed. The held-out loss is 9.74, as it should be for a model that has only memorised 1,024 tokens.
- The `tiny()` model trains at about 53,000 tokens a second on MPS, and the whole run took 9.5 seconds.
- `uv run pytest -m "not slow"` shows 17 passed.

**Broke:** nothing on the first run, so I broke things on purpose, one at a time, with throwaway scripts:

| Bug | Caught by |
| --- | --- |
| Optimiser state not restored on resume | The resume test: the weights differ by 1.2e-2 |
| Loader position not restored | The resume test: 1.2e-2 |
| Step not restored, so the schedule restarts | The resume test: 1.0e-2 |
| Targets not shifted (`y = x`) | Not the overfit check, which passes sooner, at step 120. `test_data.py` catches it |
| No causal mask | Not the overfit check: step 160. `test_causal.py` catches it |
| `zero_grad` forgotten in `train()` | Nothing. The overfit check passes later, at step 200 |

- The overfit check proves that the loop can learn, not that it learns the right thing.
- A forgotten `zero_grad` gets past every test: Adam rescales the piled-up gradients, so training only gets a little worse.
- MPS isn't bit-for-bit repeatable: a second clean run ended at 0.0049 instead of 0.0051. The resume test runs on the CPU, where it is.

**Next:** Step 2.7, the fixed prompts.
