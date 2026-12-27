import torch
import torch.nn.functional as F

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
