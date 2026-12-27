"""Token shards on disk, the held-out split, and batches for training."""

import glob
import hashlib
import warnings
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

END_OF_TEXT = 0  # <|endoftext|> in SmolLM2's tokenizer


def encode_documents(texts: Sequence[str], tokenizer: "PreTrainedTokenizerBase") -> list[list[int]]:
    """Token ids for each text, each followed by <|endoftext|>. Adds no start token."""
    if not texts:
        return []  # The tokenizer raises an IndexError on an empty list.
    ids = tokenizer(list(texts), add_special_tokens=False)["input_ids"]
    return [doc + [END_OF_TEXT] for doc in ids]


def split_of(text: str) -> str:
    """The side of the split a document belongs to: "heldout" for about 1 in 300, else "train".

    The choice comes from a hash of the text, so identical documents always land on the same
    side and nothing can leak from training into the held-out slice.
    """
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return "heldout" if int.from_bytes(digest[:8], "big") % 300 == 0 else "train"


class ShardLoader:
    """Batches from uint16 token shards, read in sorted order as one long stream.

    position counts tokens from the start of the stream, so a loader created at a saved
    position gives the same batches as the one that saved it.
    """

    def __init__(self, pattern: str, batch_size: int, seq_len: int, position: int = 0) -> None:
        paths = sorted(glob.glob(pattern))
        if not paths:
            raise FileNotFoundError(f"no shards match {pattern}")
        self.shards = [np.memmap(path, dtype=np.uint16, mode="r") for path in paths]
        # starts[i] is the position of shard i's first token; starts[-1] is the total.
        self.starts = np.cumsum([0] + [len(shard) for shard in self.shards])
        self.total_tokens = int(self.starts[-1])
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.position = position
        if batch_size * seq_len + 1 > self.total_tokens:
            raise ValueError(f"{self.total_tokens:,} tokens is less than one batch")

    def next_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Inputs x and targets y, each [batch_size, seq_len]; y is x shifted by one token."""
        B, T = self.batch_size, self.seq_len
        if self.position + B * T + 1 > self.total_tokens:
            warnings.warn(
                f"reached the end of the data at token {self.position:,}; starting again",
                stacklevel=2,
            )
            self.position = 0
        buf = torch.from_numpy(self._read(self.position, B * T + 1).astype(np.int64))
        self.position += B * T
        return buf[:-1].view(B, T), buf[1:].view(B, T)

    def _read(self, start: int, n: int) -> np.ndarray:
        """n tokens from the stream, starting at start, crossing shard boundaries as needed."""
        i = int(np.searchsorted(self.starts, start, side="right")) - 1
        pieces = []
        while n > 0:
            offset = start - int(self.starts[i])
            piece = self.shards[i][offset : offset + n]
            pieces.append(piece)
            start, n, i = start + len(piece), n - len(piece), i + 1
        return np.concatenate(pieces)
