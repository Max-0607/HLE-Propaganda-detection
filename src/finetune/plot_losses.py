"""Plot training and validation loss over the epochs, for runs trained on en+es together.

Run from the repo root, after fetching outputs/ from the server:
    python -m src.finetune.plot_losses
    python -m src.finetune.plot_losses --langs en es en+es   # other training sets too

Writes results/loss_<run folder>.png per run and results/loss_<train languages>_<job ids>.png with
every model side by side (same y-axis, so the models can be compared). The job ids are in the file
names, so new runs get new files; a file that already exists is not written again.
Needs log_history.json, which runs save since train.py was changed to write it; older runs
are skipped with a message.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files only, no window
import matplotlib.pyplot as plt

from src.finetune.summarize import RUN_NAME

# Fixed colours per series (blue, orange, aqua) plus marker and line style, so the series
# can be told apart without colour too (colour-blind readers, black-and-white print)
SERIES = {
    "train": dict(color="#257de0", label="Training loss", linestyle="-", marker=None),
    "en": dict(color="#f47230", label="Validation loss, English", linestyle="--", marker="o"),
    "es": dict(color="#00b894", label="Validation loss, Spanish", linestyle="--", marker="s"),
}
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"


def read_losses(run_dir):
    """Training loss per logged step (x = fractional epoch) and validation loss per epoch and
    language. The last evaluation repeats the final epoch (best model reloaded): keep the first."""
    history = json.load(open(run_dir / "log_history.json", encoding="utf-8"))
    train = [(h["epoch"], h["loss"]) for h in history if "loss" in h]
    val = defaultdict(dict)
    for h in history:
        for lang in ("en", "es"):
            if f"eval_{lang}_loss" in h:
                val[lang].setdefault(h["epoch"], h[f"eval_{lang}_loss"])
    return train, {lang: sorted(points.items()) for lang, points in val.items()}


def draw(ax, train, val, title):
    ax.plot(*zip(*train), linewidth=2, **SERIES["train"])
    for lang, points in val.items():
        ax.plot(*zip(*points), linewidth=2, markersize=8, markeredgecolor="white", markeredgewidth=2,
                **SERIES[lang])
    ax.set_title(title, color=TEXT, fontsize=12, loc="left")
    ax.set_xlabel("Epoch", color=TEXT_2)
    n_epochs = max(e for points in val.values() for e, _ in points)
    ax.set_xticks(range(0, round(n_epochs) + 1))
    ax.set_xlim(0, n_epochs + 0.1)
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, length=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs", default="outputs")
    parser.add_argument("--out", default="results")
    parser.add_argument("--langs", nargs="+", default=["en+es"], help="training sets to plot")
    args = parser.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    runs = defaultdict(list)  # training set -> [(model, seed, train, val)]
    for run_dir in sorted(Path(args.outputs).glob("task1-*")):
        match = RUN_NAME.match(run_dir.name)
        if not match or match["langs"] not in args.langs:
            continue
        if not (run_dir / "log_history.json").exists():
            print(f"Skipped {run_dir.name}: no log_history.json (run from before it was saved)")
            continue
        runs[match["langs"]].append((match["model"], match["seed"], match["job"], run_dir.name, *read_losses(run_dir)))

    for langs, group in runs.items():
        # One file per run
        for model, seed, job, run_name, train, val in group:
            path = out_dir / f"loss_{run_name}.png"
            if path.exists():
                print(f"Exists, not overwritten: {path}")
                continue
            fig, ax = plt.subplots(figsize=(7, 4.2))
            draw(ax, train, val, f"{model}, trained on {langs} (seed {seed})")
            ax.set_ylabel("Cross-entropy loss", color=TEXT_2)
            ax.legend(frameon=False, labelcolor=TEXT)
            fig.tight_layout()
            fig.savefig(path, dpi=200)
            plt.close(fig)
            print(f"Wrote {path}")

        # All models side by side, same y-axis
        path = out_dir / f"loss_{langs}_{'_'.join(run[2] for run in group)}.png"
        if len(group) > 1 and path.exists():
            print(f"Exists, not overwritten: {path}")
        elif len(group) > 1:
            fig, axes = plt.subplots(1, len(group), figsize=(5.5 * len(group), 4.2), sharey=True)
            for ax, (model, seed, _, _, train, val) in zip(axes, group):
                draw(ax, train, val, f"{model} (seed {seed})")
            axes[0].set_ylabel("Cross-entropy loss", color=TEXT_2)
            handles, labels = axes[0].get_legend_handles_labels()
            fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, labelcolor=TEXT)
            fig.suptitle(f"Trained on {langs}", color=TEXT, x=0.01, ha="left", y=0.99)
            fig.tight_layout(rect=(0, 0, 1, 0.9))
            fig.savefig(path, dpi=200)
            plt.close(fig)
            print(f"Wrote {path}")

    if not runs:
        print("Nothing to plot.")


if __name__ == "__main__":
    main()
