import torch

from smallfry.config import ModelConfig
from smallfry.model import Smallfry


def test_output_shape():
    model = Smallfry(ModelConfig.tiny())
    idx = torch.randint(0, 49152, (2, 16))
    assert model(idx).shape == (2, 16, 49152)


def test_future_tokens_do_not_change_earlier_logits():
    torch.manual_seed(0)
    model = Smallfry(ModelConfig.tiny()).eval()
    a = torch.randint(0, 49152, (1, 16))
    b = a.clone()
    b[0, 8:] = torch.randint(0, 49152, (8,))
    with torch.no_grad():
        la, lb = model(a), model(b)
    torch.testing.assert_close(la[0, :8], lb[0, :8])
    assert not torch.allclose(la[0, 8:], lb[0, 8:])
