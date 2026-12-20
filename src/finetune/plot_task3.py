"""Plot the task 3 runs (outputs/task3-*/): the same numbers as src/finetune/task3_report.py.

Run from the repo root, after fetching outputs/:
    python -m src.finetune.plot_task3
Writes to results/ (rewritten on each run, so they follow new runs):
  task3_variants.png     macro-F1 of every variant for task 3, 2 and 1, one dot per seed
  task3_techniques.png   F1 per technique against how many validation tweets have it
  task3_epochs.png       task 3 macro-F1 per epoch (the score that picks the best epoch)
"""
import argparse
import json
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.finetune.data import TASK3_LABELS
from src.finetune.plot_losses import GRID, TEXT, TEXT_2
from src.finetune.task3_report import build_table, load_gate, load_variants, mean
from pathlib import Path

# Fixed colour and marker per variant, in this order (never cycled); a gated variant keeps its
# colour with a hollow marker
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
MARKERS = ["o", "s", "D", "^", "v", "P"]


def style_axis(ax, grid_axis="x"):
    ax.grid(axis=grid_axis, color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, length=0)


def short(name):
    """'mmBERT-base, en+es, bce, from task 1' -> 'bce, from task 1' when model and languages are shared."""
    return name.split(", ", 2)[-1]


def plot_variants(table, styles, path):
    tasks = [("task 3", "Task 3: 7 techniques"), ("task 2", "Task 2: 3 categories"), ("task 1", "Task 1: propaganda yes/no")]
    rows = [(f"{short(n)}{' + task 1 gate' if g else ''}", n, g, s) for n, g, s in table]
    fig, axes = plt.subplots(1, 3, figsize=(13, 0.45 * len(rows) + 1.8), sharey=True)
    y = list(range(len(rows)))[::-1]
    for ax, (key, title) in zip(axes, tasks):
        values = [x[key] for *_, s in rows for x in s]
        for yi, (_, name, gated, seeds) in zip(y, rows):
            color, marker = styles[name]
            scores = [x[key] for x in seeds]
            ax.plot(scores, [yi] * len(scores), linestyle="none", marker=marker, markersize=7, color=color,
                    markerfacecolor="white" if gated else color, markeredgewidth=1.5, alpha=0.85)
            ax.plot([mean(scores)] * 2, [yi - 0.3, yi + 0.3], color=TEXT, linewidth=2)
        pad = (max(values) - min(values)) * 0.15 or 0.01
        ax.set_xlim(min(values) - pad, max(values) + pad)
        ax.set_title(title, color=TEXT, fontsize=11, loc="left")
        ax.set_xlabel("Macro-F1, validation (en+es)", color=TEXT_2)
        style_axis(ax)
    axes[0].set_yticks(y, [r[0] for r in rows], color=TEXT, fontsize=9)
    fig.suptitle(f"{rows[0][1].rsplit(', ', 1)[0].split(', ')[0]}, task 3 variants trained on en+es",
                 color=TEXT, x=0.01, ha="left")
    fig.text(0.01, 0.01, "Each dot is one seed, the black line their mean. Hollow: with the task 1 gate. "
             "Task 2 and task 1 come from the task 3 predictions.", fontsize=8, color=TEXT_2)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"Wrote {path}")


def plot_techniques(table, styles, support, path):
    """Rows = techniques (most frequent first), one marker per variant (no gate) at its mean F1,
    with the seeds as small dots: the spread grows as the number of tweets shrinks."""
    variants = [(n, s) for n, g, s in table if not g]
    order = sorted(TASK3_LABELS, key=lambda t: -support[t])
    fig, ax = plt.subplots(figsize=(9, 0.62 * len(order) + 1.6))
    y = list(range(len(order)))[::-1]
    offsets = [(i - (len(variants) - 1) / 2) * 0.22 for i in range(len(variants))]
    for (name, seeds), dy in zip(variants, offsets):
        color, marker = styles[name]
        for yi, t in zip(y, order):
            f1s = [x["per_label"][t] for x in seeds]
            ax.plot(f1s, [yi + dy] * len(f1s), linestyle="none", marker=".", markersize=5, color=color, alpha=0.5)
            ax.plot(mean(f1s), yi + dy, marker=marker, markersize=8, color=color, markeredgecolor="white",
                    markeredgewidth=1.5, linestyle="none", label=short(name) if t == order[0] else None)
    labels = [f"{t.split(' - ')[-1].split(' ', 1)[-1] if ' - ' not in t else t.split(' - ')[-1]}  (n={support[t]})" for t in order]
    ax.set_yticks(y, labels, color=TEXT, fontsize=9)
    all_f1 = [x["per_label"][t] for _, s in variants for x in s for t in order]
    ax.set_xlim(max(0, min(all_f1) - 0.05), min(1, max(all_f1) + 0.05))
    ax.set_xlabel("F1 per technique, validation (en+es)", color=TEXT_2)
    ax.set_title("Task 3: F1 per technique", color=TEXT, fontsize=11, loc="left", pad=28)
    ax.legend(frameon=False, labelcolor=TEXT, loc="lower left", bbox_to_anchor=(0, 1), ncol=len(variants), fontsize=9,
              borderaxespad=0.2)
    style_axis(ax)
    fig.text(0.01, 0.01, "Big marker: mean over seeds; small dots: the seeds. n = validation tweets with the technique:\n"
             "below ~20, one tweet more or less moves the F1 by several points.",
             fontsize=8, color=TEXT_2)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"Wrote {path}")


def plot_epochs(variants, names, styles, path):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for key, runs in variants.items():
        color, marker = styles[names[key]]
        curves = []
        for *_, run in runs:
            scores = {}
            for h in json.loads((run / "log_history.json").read_text(encoding="utf-8")):
                if "eval_f1_macro_mean" in h:
                    scores.setdefault(round(h["epoch"]), h["eval_f1_macro_mean"])  # first = per epoch, not the final re-run
            curves.append([scores[e] for e in sorted(scores)])
            ax.plot(sorted(scores), curves[-1], color=color, linewidth=1, alpha=0.3)
        n = min(map(len, curves))
        ax.plot(range(1, n + 1), [mean([c[i] for c in curves]) for i in range(n)], color=color, linewidth=2,
                marker=marker, markersize=7, markeredgecolor="white", markeredgewidth=1.5, label=short(names[key]))
    ax.set_xlabel("Epoch", color=TEXT_2)
    ax.set_ylabel("Task 3 macro-F1 (mean of en, es)", color=TEXT_2)
    ax.set_title("Task 3 macro-F1 per epoch (thick = mean over seeds, thin = seeds)", color=TEXT, fontsize=11, loc="left")
    ax.legend(frameon=False, labelcolor=TEXT, loc="lower right")
    style_axis(ax, grid_axis="y")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"Wrote {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--outputs", default="outputs")
    parser.add_argument("--out", default="results")
    parser.add_argument("--gate", nargs="+", help="task 1 run folders (default: the mmBERT-base study's final seeds)")
    args = parser.parse_args()
    variants = load_variants(args.outputs)
    if not variants:
        print(f"No finished task 3 runs in {args.outputs}/")
        return
    gate, _ = load_gate(args.gate or [f"{args.outputs}/study-mmBERT-base-en+es/final_seed*"])
    table = build_table(variants, gate)
    # Colour per variant in a fixed order (config order), so a variant keeps its colour between figures
    names = {key: build_table({key: runs}, None)[0][0] for key, runs in variants.items()}
    styles = {name: (PALETTE[i % len(PALETTE)], MARKERS[i % len(MARKERS)]) for i, name in enumerate(sorted(set(names.values())))}
    rows = next(iter(variants.values()))[0][1]
    support = {t: sum(t in r["label"] for lang in rows for r in rows[lang]) for t in TASK3_LABELS}

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    plot_variants(table, styles, out / "task3_variants.png")
    plot_techniques(table, styles, support, out / "task3_techniques.png")
    plot_epochs(variants, names, styles, out / "task3_epochs.png")


if __name__ == "__main__":
    main()
