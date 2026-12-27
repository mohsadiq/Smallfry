"""Export a Smallfry checkpoint to a Hugging Face folder.

    uv run python scripts/export_hf.py <checkpoint.pt> <out_dir>

The checkpoint is a dict with the model's state dict under "model" and
dataclasses.asdict(TrainConfig) under "config", whose "model" entry is the ModelConfig.
"""

import argparse

import torch

from smallfry.config import ModelConfig
from smallfry.convert import save_hf
from smallfry.model import Smallfry


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("checkpoint", help="a .pt checkpoint saved by training")
    parser.add_argument("out_dir", help="the folder to write")
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = Smallfry(ModelConfig(**checkpoint["config"]["model"]))
    model.load_state_dict(checkpoint["model"])
    save_hf(model, args.out_dir)
    print(f"Wrote {args.out_dir}")


if __name__ == "__main__":
    main()
