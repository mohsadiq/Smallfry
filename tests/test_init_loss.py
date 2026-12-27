import math

import torch
import torch.nn.functional as F

from smallfry.config import ModelConfig
from smallfry.model import Smallfry


def test_loss_at_initialisation():
    torch.manual_seed(0)
    cfg = ModelConfig.smollm2_135m()
    model = Smallfry(cfg).eval()
    idx = torch.randint(0, cfg.vocab_size, (4, 128))
    targets = torch.randint(0, cfg.vocab_size, (4, 128))
    with torch.no_grad():
        logits = model(idx)
    loss = F.cross_entropy(logits.reshape(-1, cfg.vocab_size), targets.reshape(-1)).item()
    # Tied embeddings with std 1/sqrt(576) give logits a standard deviation of about 1,
    # so the loss starts near ln(49,152) + 1/2 = 11.3, not ln(49,152) = 10.80.
    assert 0.9 < logits.std().item() < 1.1
    assert abs(loss - (math.log(cfg.vocab_size) + 0.5)) < 0.15
