import numpy as np
import pytest
import torch

from smallfry.data import ShardLoader, encode_documents, split_of


def write_tokens(path, tokens):
    np.asarray(tokens, dtype=np.uint16).tofile(path)


def test_targets_are_inputs_shifted_by_one(tmp_path):
    write_tokens(tmp_path / "train_000.bin", range(1000))
    loader = ShardLoader(str(tmp_path / "train_*.bin"), batch_size=2, seq_len=8)
    x, y = loader.next_batch()
    assert x.shape == y.shape == (2, 8)
    assert x.dtype == torch.long
    assert x[0].tolist() == list(range(0, 8))
    assert y[0].tolist() == list(range(1, 9))
    assert x[1].tolist() == list(range(8, 16))


def test_resuming_from_a_position_gives_the_same_batch(tmp_path):
    write_tokens(tmp_path / "train_000.bin", range(0, 500))
    write_tokens(tmp_path / "train_001.bin", range(500, 1000))
    first = ShardLoader(str(tmp_path / "train_*.bin"), batch_size=2, seq_len=8)
    for _ in range(40):  # 640 tokens, past the end of the first shard
        first.next_batch()
    position = first.position
    expected = first.next_batch()
    second = ShardLoader(str(tmp_path / "train_*.bin"), batch_size=2, seq_len=8, position=position)
    actual = second.next_batch()
    assert torch.equal(actual[0], expected[0]) and torch.equal(actual[1], expected[1])


def test_split_is_stable_and_about_one_in_300():
    texts = [f"document number {i}" for i in range(30_000)]
    held_out = [t for t in texts if split_of(t) == "heldout"]
    assert all(split_of(t) == "heldout" for t in held_out)
    assert 50 < len(held_out) < 150


@pytest.mark.slow
def test_documents_end_with_endoftext():
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M")
    docs = encode_documents(["Hello world.", "A second document."], tokenizer)
    assert [doc[-1] for doc in docs] == [0, 0]
    assert docs[0][0] != 0
    assert tokenizer.decode(docs[0][:-1]) == "Hello world."


@pytest.mark.slow
def test_no_documents_gives_an_empty_list():
    # About 1 batch of 1,000 documents in 30 holds no held-out document.
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M")
    assert encode_documents([], tokenizer) == []
