import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from smallfry.convert import load_from_hf
from smallfry.generate import generate

MODEL_ID = "HuggingFaceTB/SmolLM2-135M"
pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def models():
    hf = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32).eval()
    ours = load_from_hf(MODEL_ID).eval()
    return hf, ours


def test_parameter_count(models):
    _, ours = models
    assert sum(p.numel() for p in ours.parameters()) == 134_515_008


def test_logits_match(models):
    hf, ours = models
    idx = torch.randint(0, 49152, (2, 64), generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        expected, actual = hf(idx).logits, ours(idx)
    assert (actual - expected).abs().max().item() < 1e-4


def test_greedy_continuation_matches(models):
    hf, ours = models
    idx = AutoTokenizer.from_pretrained(MODEL_ID)("Gravity is", return_tensors="pt").input_ids
    with torch.no_grad():
        expected = hf.generate(idx, max_new_tokens=50, do_sample=False)
        actual = generate(ours, idx, max_new_tokens=50, temperature=0.0)
    assert torch.equal(actual[:, : expected.shape[1]], expected)
