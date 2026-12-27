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

## 2026-12-27 · Week 2, steps 2.7–2.9

**Goal:** fix the evaluation prompts, then train a small model on TinyStories and plot its loss.

**Did:**

- Wrote the 20 fixed prompts in `configs/prompts-base.txt` and `configs/prompts-chat.txt` before any model had produced text. The base prompts open sentences about science, maths, history, literature and everyday life, with two lists, two stories and a letter. The chat prompts include a greeting, facts, explanations, two rewrites, a summary, two lists, simple maths, creative writing, advice and a translation.
- Created `configs/tinystories.toml` from the guide, with one change: `micro_batch_size = 8` instead of 32. On MPS, 32 takes 18.1 GB of the Mac's 24 GB and runs at 19,300 tokens a second; 8 takes 5.6 GB and runs at 24,800. The optimiser still sees 32 sequences a step, and each evaluation still scores the same 98,304 tokens, so only the speed changes.
- Trained it under `caffeinate -i`: 3,000 steps of 16,384 tokens.
- Added a command line to `generate.py`. It rebuilds the model from the checkpoint's config, samples with temperature 0.8 and top-k 50 by default, and cuts each sample at `<|endoftext|>`. Given the opening of the overfit model's batch, it recites the memorised text word for word.
- Wrote `scripts/plot_runs.py`. It draws training loss as a line and held-out loss as dots, against tokens seen on a log scale, and puts the final held-out loss in the legend. Saved `reports/tinystories-loss.png`.
- Exported the trained `latest.pt` with `export_hf.py`. Transformers gives bit-identical logits.

**Numbers:**

- The model has 18,485,504 parameters, 5,902,592 of them outside the embedding.
- **Speed:** my Mac (M4 Pro, 24 GB) trains it in fp32 on MPS at a median of 24,993 tokens a second, between 23,949 and 25,431. By week 3's formula (6 operations per parameter, plus attention), that's 117 million operations a token, or 2.9 trillion a second.
- **Time:** the 49,152,000 tokens took 0.55 hours, evaluations included, not the hour the guide expects.
- **Loss:** it starts at 11.27. Held-out loss is 2.97 at step 250, 2.19 at step 1,000 and 1.97 at step 2,000. It's levelling off by then: 1.95 at step 2,250. Then the decay from step 2,400 takes it to 1.76 at step 3,000.
- **Final held-out loss: 1.755**, over 196,608 of the 200,113 held-out tokens: every whole batch.
- The held-out loss stays on the training curve throughout, as it should when no data repeats.

**Samples:** `uv run python -m smallfry.generate runs/tinystories/latest.pt "Once upon a time" --samples 2 --max-new-tokens 300`, seed 0, the first two it made. Both stopped on their own at `<|endoftext|>`.

```text
Once upon a time, there was a little girl named Lily. She loved to drink tea with her mom and daddy. One day, Lily's dog, Max, noticed that he was being naughty. She asked her mom what was wrong and her mom explained that sometimes others are nice and make people feel good about him.

Lily was sad but excited to learn how to play. She told Max that she would buy him a new toy. Max looked at the toy and then he said, "I will pay for a new one, and then I will get enough for you." Lily smiled and said, "Okay, I'll pay for it."

When Lily got to the toy store, she found a new toy that he wanted. Lily was happy again and thanked her mom for the good things. Max felt good too and continued to teach her new toy.
```

```text
Once upon a time there was a little girl named Maria. Maria was very curious and wanted to explore the world of the world. One day, she went to the park and saw a big ice cream truck! She was so excited!

"I'm going to get a drink!" Maria said.

Her mother smiled and said, "Sure, let's get some cream for your mom."

They got to the store, got a sweet treat of yummy ice cream. Maria ate it and said, "This is the best ice cream ever!"

Her mother smiled and said, "Yes, it is. I made a special treat for you."

Moral of the story: This is always important to have a lot of yummy treats.
```

The grammar is simple and mostly right, and each story has a beginning, a middle and an end. The logic slips: Max "continued to teach her new toy", and Maria wants "to explore the world of the world".

**Week 2 check:** `uv run pytest -v` shows 24 passed, in 10.3 seconds. The starting loss is 11.36 in the test and 11.27 on the first training step, one batch overfits to 0.005, a resumed run matches exactly, and the samples are readable.

**Next:** Week 3, Step 3.1, tokenize FineWeb-Edu.

## 2026-12-27 · Week 3, before step 3.1

**Goal:** fix three things before tokenizing FineWeb-Edu: old metrics surviving a fresh start, the order `prepare_data.py` reads a dataset in, and recording which version of the dataset it read.

**Did:**

- `train()` now drops the records after its starting step every time it starts, not only when it resumes. `latest.pt` is first saved 30 minutes in, so a run that crashed sooner left its records behind, and the next run, starting again from step 0, appended a second copy of the same steps. The new test in `test_resume.py` failed before the fix, with steps 1–6 followed by steps 1–3.
- `prepare_data.py` reads the dataset at its current commit, and `manifest.json` records the commit's sha. It also records the `datasets` version, because the shuffle's order can change between versions, as below.
- `prepare_data.py` calls `reshard()` before `shuffle()`, so each Parquet row group, about 1,000 documents, is a shard of its own, and the shuffle mixes row groups from every file. It reads only the text column.
- Running it into a folder that already holds shards now says there's no resume: delete the folder and run it again.

**Numbers:**

- In `datasets` 5.2.0, `shuffle()` shuffles the shards, splits them into 10 groups and fills its 10,000-document buffer from the groups in turn. Without `reshard()`, FineWeb-Edu's `sample-10BT` has 14 shards, one per file, so 4 of the groups read two files, one after the other.
- Which crawls the first 3B tokens would come from, worked out from the Parquet footers, which give the first and last crawl in each of the 9,673 row groups:

| Order | Files read | Crawls never read | Distance from the whole dataset's mix of crawls |
| --- | --- | --- | --- |
| Whole files (the old order) | 11 of 14 | 35 of 95, with at least 29% of the documents | 0.35 |
| Row groups (the new order) | 14 of 14 | None | 0.06 |

- The distance is the total variation distance: 0 is a perfect match and 1 is no overlap. The new order's 0.06 is the noise of reading a random 30% of the row groups.
- By year, the old order would take 3% of its documents from 2015 instead of 6%, and 14% from 2017 instead of 11%. The new order is within a point of the whole dataset in every year.
- Within one shard: the first 95,000 documents, one 100M-token shard's worth, span 27 crawls in the old order and 61 in the new one.
- The new order reads about 5,000 documents a second once it's going, against 10,000 or more for whole files, because each row group needs its file's footer read again. For the 2.9 million documents that 3B tokens need, that's about 10 minutes of reading.
- A 20M-token trial run on FineWeb-Edu took 0.4 minutes. Its held-out shard matches `heldout.jsonl` token for token, none of its 18,737 train documents is held out, and a random 500-token window decodes to a passage about wool technology, with `<|endoftext|>` between documents. A TinyStories trial still works, from its 2,120 row groups.
- The tokenizer warns once that a 10,221-token document is longer than its 8,192-token maximum. That's harmless: the loader cuts the stream into 2,048-token windows.
- `uv run pytest` shows 25 passed.

**Broke:** my estimate, before I measured. I'd assumed `shuffle()` read one file at a time, which would put 3–7 crawls in each shard. It reads 10 at a time, so each shard gets about 27, but over 3B tokens a third of the crawls would never be read at all. The fix was the same; the reason was different.

**Next:** Step 3.1, tokenize 3B tokens of FineWeb-Edu.

## 2026-12-27 · Week 3, step 3.1

**Goal:** 3B tokens of FineWeb-Edu, tokenized into shards that any machine can download.

**Did:** ran the guide's command under `caffeinate -i`, on mains power, with the new row-group order. Then checked the folder with a throwaway script that reads one shard at a time.

**Numbers:**

- **Time:** 12.2 minutes, not overnight, from 19:38 to 19:51 UTC. That's 4.1M tokens a second, read and tokenized.
- **Train:** 3,000,002,840 tokens from 2,870,967 documents, in 30 shards of 99.95M to 100.01M tokens (200 MB each). The average document is 1,045 tokens.
- **Held-out:** 10,002,063 tokens from 9,949 documents, in one shard, with the same documents' text in `heldout.jsonl`.
- 2,932,000 documents read in all: the 51,084 that weren't kept came after their side was full.
- 5.6 GB on disk, from revision `87f09149` of the dataset.

**Checks:**

- The held-out shard matches `heldout.jsonl` token for token, every held-out text hashes to the held-out side, and none of the train documents is held out.
- 37,210 train documents (1.3%) exactly repeat another one. FineWeb-Edu removes near-duplicates within each crawl, not across crawls.
- A random 500-token window, at token 76,397,250 of `train_004.bin`, is a student essay comparing Ophelia in *Hamlet* with a mother in a Nino Ricci novel. Its quotation marks are garbled (`Ã¢â¬Å"` for `“`), from text that was decoded wrongly twice somewhere along the way. That's rare: none of the 9,949 held-out documents has it, and 14 (0.1%) have the milder kind, such as `â€™` for `’`.
- Around a document boundary in `train_027.bin`, `<|endoftext|>` sits between the end of a page about cats and smoke and the start of one about oil and gas.
- `<|endoftext|>` appears 2,870,968 times, one more than the number of train documents. One document contains the text `<|endoftext|>`, and the tokenizer turns it into the real token. Other special tokens come from text in the same way: `<filename>` 80 times, `<reponame>` 4 and `<repo_name>` 3. The chat tokens, `<|im_start|>` and `<|im_end|>`, never appear. 88 tokens in 3B is too few to matter, so I left `encode_documents` as it is. Passing `split_special_tokens=True` to the tokenizer would keep such text as text.

**Next:** Step 3.2, upload the shards to Hugging Face.
