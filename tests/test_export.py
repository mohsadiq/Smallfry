import json

import pytest
import torch
from transformers import AutoModelForCausalLM

from smallfry.config import ModelConfig
from smallfry.convert import load_from_hf, save_hf
from smallfry.model import Smallfry

pytestmark = pytest.mark.slow


def test_round_trip_keeps_logits(tmp_path):
    torch.manual_seed(0)
    model = Smallfry(ModelConfig.tiny()).eval()
    save_hf(model, tmp_path)
    idx = torch.randint(0, 49152, (2, 32))
    hf = AutoModelForCausalLM.from_pretrained(tmp_path, dtype=torch.float32).eval()
    back = load_from_hf(tmp_path).eval()
    with torch.no_grad():
        expected = model(idx)
        torch.testing.assert_close(hf(idx).logits, expected)
        torch.testing.assert_close(back(idx), expected)


def test_exported_files(tmp_path):
    model = Smallfry(ModelConfig.tiny())
    save_hf(model, tmp_path)
    config = json.loads((tmp_path / "config.json").read_text())
    assert config["architectures"] == ["LlamaForCausalLM"]
    assert config["tie_word_embeddings"] is True
    assert config["max_position_embeddings"] == model.config.max_seq_len
    assert (tmp_path / "tokenizer.json").exists()
    tokenizer_config = json.loads((tmp_path / "tokenizer_config.json").read_text())
    assert tokenizer_config["add_bos_token"] is False
