"""Tokenize a Hugging Face dataset's "text" field into shards of uint16 token ids.

    uv run python scripts/prepare_data.py --dataset roneneldan/TinyStories --out data/tinystories \\
      --train-tokens 50_000_000 --heldout-tokens 200_000 --shard-tokens 10_000_000

Streams the dataset's train split at its current commit, reading its Parquet row groups (about
1,000 documents each) in a random order from all of its files, and sends about 1 document in 300
to the held-out side, chosen by a hash of its text. Writes to the output folder:

  train_000.bin, ...    each document's tokens, followed by <|endoftext|> (id 0)
  heldout_000.bin, ...  the same for the held-out documents
  heldout.jsonl         the held-out documents' text, in the same order as their tokens
  manifest.json         where the data came from, and how much there is

There's no resume: if a run stops early, delete the output folder and run it again.
"""

import argparse
import json
import random
import time
from datetime import UTC, datetime
from pathlib import Path

import datasets
import numpy as np
from datasets import load_dataset
from huggingface_hub import HfApi
from transformers import AutoTokenizer

from smallfry.convert import TOKENIZER_ID
from smallfry.data import encode_documents, split_of

SEED = 0
SHUFFLE_BUFFER = 10_000
DOCS_PER_BATCH = 1_000


class Side:
    """One side of the split: documents waiting to become a shard, and counts so far."""

    def __init__(
        self, name: str, out_dir: Path, target: int, shard_tokens: int, rng: random.Random
    ) -> None:
        self.name = name
        self.out_dir = out_dir
        self.target = target
        self.shard_tokens = shard_tokens
        self.rng = rng
        # uint16 arrays, because a list of Python ints takes about 36 bytes a token, not 2.
        self.docs: list[np.ndarray] = []
        self.texts: list[str] = []
        self.waiting = 0
        self.tokens = 0
        self.documents = 0
        self.shards = 0

    def needs_more(self) -> bool:
        return self.tokens < self.target

    def add(self, ids: list[int], text: str) -> None:
        self.docs.append(np.array(ids, dtype=np.uint16))
        if self.name == "heldout":
            self.texts.append(text)
        self.waiting += len(ids)
        self.tokens += len(ids)
        self.documents += 1
        if self.waiting >= self.shard_tokens:
            self.write_shard()

    def write_shard(self) -> None:
        """Shuffles the waiting documents and writes them as the next shard."""
        if not self.docs:
            return
        order = list(range(len(self.docs)))
        self.rng.shuffle(order)
        path = self.out_dir / f"{self.name}_{self.shards:03d}.bin"
        np.concatenate([self.docs[i] for i in order]).tofile(path)
        if self.name == "heldout":
            with open(self.out_dir / "heldout.jsonl", "a") as f:
                f.writelines(json.dumps({"text": self.texts[i]}) + "\n" for i in order)
        print(f"Wrote {path.name}: {self.waiting:,} tokens, {len(self.docs):,} documents")
        self.shards += 1
        self.docs, self.texts, self.waiting = [], [], 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dataset", required=True, help="a Hugging Face dataset with a text field")
    parser.add_argument("--config", help="the dataset's config (subset), if it has several")
    parser.add_argument("--out", required=True, help="the folder to write")
    parser.add_argument("--train-tokens", type=int, required=True)
    parser.add_argument("--heldout-tokens", type=int, required=True)
    parser.add_argument("--shard-tokens", type=int, required=True)
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    # Leftover shards from an earlier run would be read as part of this one.
    if any(out.glob("*.bin")) or (out / "heldout.jsonl").exists():
        raise SystemExit(f"{out} already holds shards. There's no resume: delete it and run again")

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_ID)
    rng = random.Random(SEED)
    sides = {
        "train": Side("train", out, args.train_tokens, args.shard_tokens, rng),
        "heldout": Side("heldout", out, args.heldout_tokens, args.shard_tokens, rng),
    }
    # The commit sha, so the dataset can't change during the run and the manifest can record it.
    revision = HfApi().dataset_info(args.dataset).sha
    stream = load_dataset(
        args.dataset,
        args.config,
        split="train",
        streaming=True,
        revision=revision,
        columns=["text"],
    )
    # Each row group becomes a shard of its own, so the shuffle mixes row groups from every file.
    # Shuffling whole files, it reads up to 10 at a time from their starts: 3B tokens of
    # FineWeb-Edu would come from 11 of its 14 files and miss 35 of its 95 crawls.
    stream = stream.reshard()
    row_groups = stream.num_shards
    stream = stream.shuffle(seed=SEED, buffer_size=SHUFFLE_BUFFER)

    start = time.time()
    documents_read = 0
    for batch in stream.iter(batch_size=DOCS_PER_BATCH):
        documents_read += len(batch["text"])
        texts = [text for text in batch["text"] if text.strip()]
        splits = [split_of(text) for text in texts]
        for name, side in sides.items():
            if not side.needs_more():
                continue
            mine = [text for text, split in zip(texts, splits, strict=True) if split == name]
            for ids, text in zip(encode_documents(mine, tokenizer), mine, strict=True):
                if not side.needs_more():
                    break
                side.add(ids, text)
        if not any(side.needs_more() for side in sides.values()):
            break
    else:
        print("Warning: the dataset ran out before both targets were met")
    for side in sides.values():
        side.write_shard()

    minutes = (time.time() - start) / 60
    manifest = {
        "dataset": args.dataset,
        "revision": revision,
        "config": args.config,
        "split": "train",
        "tokenizer": TOKENIZER_ID,
        "seed": SEED,
        "row_groups": row_groups,
        "shuffle_buffer": SHUFFLE_BUFFER,
        "datasets_version": datasets.__version__,  # the shuffle's order can change between versions
        "heldout_rule": "first 8 bytes of sha256(text), as a big-endian integer, divisible by 300",
        "shard_tokens": args.shard_tokens,
        "documents_read": documents_read,
        **{
            name: {"tokens": side.tokens, "documents": side.documents, "shards": side.shards}
            for name, side in sides.items()
        },
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
        "minutes": round(minutes, 1),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        f"Done in {minutes:.1f} minutes: {sides['train'].tokens:,} train tokens and "
        f"{sides['heldout'].tokens:,} held-out tokens from {documents_read:,} documents"
    )


if __name__ == "__main__":
    main()
