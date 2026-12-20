"""Plot the result of each settings study (src/finetune/study.py) in outputs/study-*/.

Run from the repo root, after fetching outputs/ from the server:
    python -m src.finetune.plot_study

Writes per study, to results/:
  study_<model>-<languages>_ladder.png  mean macro-F1 of every run of the ladder, kept steps marked
  study_<model>-<languages>_loss.png    training and validation loss of the final runs (the chosen
                                        settings, one panel per seed)
A study that is still running is plotted as far as it got; the files are rewritten each time,
so they follow the study.
"""
import argparse
import ast
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml

from src.finetune.plot_losses import GRID, TEXT, TEXT_2, draw, read_losses

KEPT, REJECTED, FINAL = "#257de0", "#9c9c9c", "#f47230"


def variant_label(row):
    """'{'training.learning_rate': 8e-05}' -> 'learning_rate = 8e-05'"""
    if row["step"] in ("baseline", "final"):
        return row["step"] if row["variant"] == "-" else f"final: {row['variant']}"
    try:
        overrides = ast.literal_eval(row["variant"])
        # "loss.type" -> "loss", "training.learning_rate" -> "learning_rate"
        name = lambda k: k.split(".")[-2] if k.endswith(".type") else k.split(".")[-1]
        return ", ".join(f"{name(k)} = {v}" for k, v in overrides.items())
    except (ValueError, SyntaxError):
        return f"{row['step']}: {row['variant']}"


def plot_ladder(rows, title, path):
    labels = [variant_label(r) for r in rows]
    scores = [float(r["f1_mean"]) for r in rows]
    finals = [s for r, s in zip(rows, scores) if r["decision"] == "final"]
    # Keep the axis on the interesting range; a run far below (e.g. diverged) is marked at the edge
    good = [s for s in scores if s > 0.6] or scores
    lo, hi = min(good) - 0.01, max(scores) + 0.012

    fig, ax = plt.subplots(figsize=(8, 0.42 * len(rows) + 1.6))
    y = list(range(len(rows)))[::-1]
    for yi, r, s in zip(y, rows, scores):
        kind = r["decision"]
        color = {"KEPT": KEPT, "start": KEPT, "final": FINAL}.get(kind, REJECTED)
        marker = "D" if kind == "final" else "o"
        filled = kind != "rejected"
        x = max(s, lo + 0.002)
        ax.plot(x, yi, marker=marker, markersize=9, color=color, markerfacecolor=color if filled else "white",
                markeredgewidth=2, linestyle="none", zorder=3)
        note = f"{s:.3f}" + ("  KEPT" if kind == "KEPT" else "")
        if s < lo:
            note = f"{s:.3f}  (off the scale" + (", val loss NaN: diverged)" if r.get("val_loss") == "nan" else ")")
        ax.text(x + 0.0015, yi, note, va="center", fontsize=9, color=TEXT if kind != "rejected" else TEXT_2)

    baseline = scores[0]
    ax.axvline(baseline, color=GRID, linewidth=2, zorder=1)
    ax.text(baseline, len(rows) - 0.35, " baseline", color=TEXT_2, fontsize=9, va="bottom")
    if finals:
        mean = sum(finals) / len(finals)
        ax.axvline(mean, color=FINAL, linewidth=1.5, linestyle="--", zorder=1)
        ax.text(mean, len(rows) - 0.35, f" final mean {mean:.3f}", color=FINAL, fontsize=9, va="bottom")

    ax.set_yticks(y, labels, fontsize=9, color=TEXT)
    ax.set_xlim(lo, hi + 0.02)
    ax.set_ylim(-0.7, len(rows) - 0.1)
    ax.set_xlabel("Mean macro-F1 (en, es), validation set", color=TEXT_2)
    ax.set_title(title, color=TEXT, fontsize=12, loc="left", pad=22)
    ax.grid(axis="x", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=TEXT_2, length=0)
    fig.text(0.01, 0.01, "Filled blue: kept   Hollow grey: rejected (gain below the study's min_gain)   Orange diamond: final seeds",
             fontsize=8, color=TEXT_2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"Wrote {path}")


def plot_final_losses(final_dirs, title, path):
    fig, axes = plt.subplots(1, len(final_dirs), figsize=(5.5 * len(final_dirs), 4.2), sharey=True, squeeze=False)
    axes = axes[0]
    for ax, run_dir in zip(axes, final_dirs):
        train, val = read_losses(run_dir)
        draw(ax, train, val, run_dir.name.replace("final_", "").replace("seed", "seed "))
    axes[0].set_ylabel("Cross-entropy loss", color=TEXT_2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=3, frameon=False, labelcolor=TEXT, bbox_to_anchor=(1, 0.995))
    fig.suptitle(title, color=TEXT, x=0.01, ha="left", y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"Wrote {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs", default="outputs")
    parser.add_argument("--out", default="results")
    args = parser.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    studies = sorted(Path(args.outputs).glob("study-*/ladder.csv"))
    if not studies:
        print(f"No studies in {args.outputs}/")
    for ladder in studies:
        study_dir = ladder.parent
        name = study_dir.name.removeprefix("study-")
        rows = list(csv.DictReader(open(ladder, encoding="utf-8")))
        n_final = sum(r["decision"] == "final" for r in rows)
        status = f"{n_final} final seeds" if n_final else "still running"
        plot_ladder(rows, f"Settings study: {name} ({status})", out_dir / f"study_{name}_ladder.png")

        # final_seed* and final_cfg.yaml of an earlier study stay until this one reaches its final
        # runs: plot only finals the ladder lists, trained with the chosen settings
        final_dirs = sorted(d.parent for d in study_dir.glob("final_seed*/log_history.json")) if n_final else []
        if final_dirs:
            chosen = yaml.safe_load((study_dir / "final_cfg.yaml").read_text(encoding="utf-8"))
            final_dirs = [d for d in final_dirs
                          if {**yaml.safe_load((d / "config.yaml").read_text(encoding="utf-8")), "seed": None}
                          == {**chosen, "seed": None}]
        if final_dirs:
            plot_final_losses(final_dirs, f"{name}, chosen settings", out_dir / f"study_{name}_loss.png")
        else:
            print(f"{study_dir.name}: no final runs with the chosen settings yet, no loss plot")


if __name__ == "__main__":
    main()
