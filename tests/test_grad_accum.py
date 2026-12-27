import torch

from smallfry.config import ModelConfig
from smallfry.model import Smallfry
from smallfry.train import accumulate_gradients


def test_accumulated_gradients_match_one_big_batch():
    torch.manual_seed(0)
    model = Smallfry(ModelConfig.tiny())
    x = torch.randint(0, 49152, (8, 32))
    y = torch.randint(0, 49152, (8, 32))

    def run(micro_batch_size):
        model.zero_grad(set_to_none=True)
        loss = accumulate_gradients(model, x, y, micro_batch_size=micro_batch_size)
        return loss, [p.grad.clone() for p in model.parameters()]

    loss_big, grads_big = run(8)
    loss_small, grads_small = run(2)
    assert abs(loss_big - loss_small) < 1e-5
    for big, small in zip(grads_big, grads_small, strict=True):
        torch.testing.assert_close(big, small, atol=1e-6, rtol=1e-4)
