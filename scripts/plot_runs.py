"""Plot loss against tokens seen for one or more training runs.

    uv run python scripts/plot_runs.py runs/tinystories [more runs ...] [--out reports/<name>.png]

Each argument is a run folder or its metrics.jsonl. Training loss is drawn as a thin line and
held-out loss as dots. The PNG goes to reports/<first run>-loss.png unless --out says otherwise.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files only; no window
import matplotlib.pyplot as plt


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("runs", nargs="+", help="run folders, or their metrics.jsonl files")
    parser.add_argument("--out", help="the PNG to write")
    parser.add_argument("--title", help="a title for the plot")
    args = parser.parse_args()

    fig, ax = plt.subplots(figsize=(8, 5))
    names = []
    for i, run in enumerate(args.runs):
        path = Path(run)
        if path.is_dir():
            path = path / "metrics.jsonl"
        name = path.parent.name
        names.append(name)
        records = [json.loads(line) for line in path.read_text().splitlines()]
        train = [r for r in records if "loss" in r]
        heldout = [r for r in records if "heldout_loss" in r]
        color = f"C{i}"
        ax.plot(
            [r["tokens"] for r in train],
            [r["loss"] for r in train],
            color=color,
            alpha=0.4,
            linewidth=1,
            label=f"{name}: training",
        )
        if heldout:
            label = f"{name}: held-out"
            final_path = path.parent / "final.json"
            if final_path.exists():
                label += f" (final {json.loads(final_path.read_text())['heldout_loss']:.3f})"
            ax.plot(
                [r["tokens"] for r in heldout],
                [r["heldout_loss"] for r in heldout],
                color=color,
                marker="o",
                markersize=4,
                linewidth=1.5,
                label=label,
            )

    ax.set_xscale("log")
    ax.set_xlabel("Tokens seen")
    ax.set_ylabel("Loss (nats per token)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    if args.title:
        ax.set_title(args.title)
    out = Path(args.out) if args.out else Path("reports") / f"{names[0]}-loss.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
