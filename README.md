# Smallfry

A small Llama-style language model, written and trained from scratch.

I'm building Smallfry to show, end to end, that I understand how modern language models work: how they're built, how to prove the code is correct, how to run fair experiments, and how to ship a model that other people can use.

> **Status:** started December 2026, and paused while I find a GPU for training. This page describes the plan, and results will replace it as each stage finishes.

## The plan

- **Build** a 135M-parameter model in PyTorch, in one readable file. It uses RoPE, RMSNorm, SwiGLU and grouped-query attention, and has the same shape as Hugging Face's [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M).
- **Prove it's correct.** Loaded with SmolLM2-135M's weights, it must give the same outputs as Hugging Face's own implementation. Tests cover every part, from the causal mask to resuming training exactly where it stopped.
- **Train** it on 3 billion tokens of [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu), on one rented RTX 4090, with a hard budget of $50.
- **Experiment.** Two controlled comparisons, each with a prediction and a decision rule committed before any run:
  1. AdamW vs Muon, each at its best learning rate, over three seeds. The winner trains the main model.
  2. A deep, narrow model vs a shallow, wide one of the same size, per token and per GPU-hour. This tests the design choice SmolLM2 makes.
- **Evaluate** on BLiMP, HellaSwag and ARC-Easy, with 95% error margins. The reference models are GPT-2, Pythia-160M at a matched number of training tokens, and SmolLM2's own training checkpoints.
- **Ship** a base model and a chat model on Hugging Face, with GGUF files so the chat model runs locally with one Ollama command.

## What it demonstrates

| Area | Evidence |
| --- | --- |
| How language models work | Every component written from scratch and tested against a reference implementation |
| Experimental judgment | Predictions and decision rules fixed in advance, several seeds, error margins, and a record of what didn't work |
| ML engineering | Resumable training on rented GPUs, reproducible configs and tracked costs |
| Shipping | Published models with model cards, a one-command quickstart and a live demo |

## Roadmap

- [x] Project set-up
- [x] Model code that matches SmolLM2-135M
- [x] A tested training loop
- [ ] Data preparation and GPU timing
- [ ] Experiment 1: AdamW vs Muon
- [ ] Experiment 2: depth vs width
- [ ] Main training run and evaluation
- [ ] Chat model and GGUF release
- [ ] Write-up

## Tools

PyTorch · Hugging Face Transformers, Datasets and Hub · lm-evaluation-harness · llama.cpp · Ollama · uv · pytest

## Acknowledgements

Smallfry is inspired by Andrej Karpathy's [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html).

The architecture and tokenizer follow [SmolLM2](https://huggingface.co/HuggingFaceTB/SmolLM2-135M), and the training data is [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu), both from Hugging Face.
