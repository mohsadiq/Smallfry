"""Sampling. As a command, continues a prompt with a checkpoint saved by training:

    uv run python -m smallfry.generate runs/tinystories/latest.pt "Once upon a time"

It prints the prompt and the continuation, which stops at <|endoftext|>.
"""

import argparse

import torch
import torch.nn.functional as F

from smallfry.config import ModelConfig
from smallfry.data import END_OF_TEXT
from smallfry.model import Smallfry


@torch.no_grad()
def generate(
    model: Smallfry,
    idx: torch.Tensor,
    max_new_tokens: int,
    temperature: float = 1.0,
    top_k: int | None = None,
) -> torch.Tensor:
    """Returns idx [batch, seq] plus exactly max_new_tokens new tokens. temperature=0 is greedy."""
    for _ in range(max_new_tokens):
        logits = model(idx[:, -model.config.max_seq_len :])[:, -1]
        if temperature == 0:
            next_token = torch.argmax(logits, dim=-1, keepdim=True)
        else:
            logits = logits / temperature
            if top_k is not None:
                kth_largest = torch.topk(logits, min(top_k, logits.size(-1))).values[:, -1:]
                logits = logits.masked_fill(logits < kth_largest, float("-inf"))
            next_token = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
        idx = torch.cat([idx, next_token], dim=1)
    return idx


def main() -> None:
    parser = argparse.ArgumentParser(description="Continue a prompt with a training checkpoint.")
    parser.add_argument("checkpoint", help="a .pt checkpoint saved by training")
    parser.add_argument("prompt")
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.8, help="0 is greedy")
    parser.add_argument("--top-k", type=int, default=50, help="0 turns it off")
    parser.add_argument("--samples", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    from transformers import AutoTokenizer

    from smallfry.convert import TOKENIZER_ID

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = Smallfry(ModelConfig(**checkpoint["config"]["model"]))
    model.load_state_dict(checkpoint["model"])
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_ID)
    prompt = tokenizer(args.prompt, add_special_tokens=False, return_tensors="pt").input_ids
    torch.manual_seed(args.seed)
    out = generate(
        model,
        prompt.repeat(args.samples, 1),
        args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k or None,
    )
    for i, row in enumerate(out.tolist()):
        new = row[prompt.shape[1] :]
        # A story ends at <|endoftext|>; anything after it starts a new, unrelated document.
        if END_OF_TEXT in new:
            new = new[: new.index(END_OF_TEXT)]
        if i:
            print("\n---\n")
        print(tokenizer.decode(row[: prompt.shape[1]] + new))


if __name__ == "__main__":
    main()
