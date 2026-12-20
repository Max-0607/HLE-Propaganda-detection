"""Decision thresholds for task 3: does another threshold than 0.5 per technique help?

The models give a probability per technique; a technique is predicted when it reaches the
threshold. Compared, on the validation sets of the task 3 runs (en and es pooled):
  0.5             what training used
  global (CV)     one threshold for all 7 techniques
  per technique   one threshold per technique
  per technique, tuned on all of val   chosen and scored on the same tweets: too optimistic, shown
                  only to see how much that would flatter the result
"(CV)" = cross-validated within the validation set: it is split into 5 folds, the thresholds are
chosen on 4 and applied to the 5th, until every tweet was scored by thresholds not chosen on it.
This is repeated for 20 random splits and averaged, so the score is honest.

Run from the repo root, after fetching outputs/:
    python -m src.finetune.task3_thresholds
Writes results/task3_thresholds.md and, per variant, the thresholds chosen on the whole
validation set (mean over seeds) to results/task3_thresholds.json, for predicting the test set.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from src.finetune.data import TASK2_LABELS, TASK3_LABELS, to_task2
from src.finetune.task3_report import LANGS, build_table, load_variants

GRID = np.round(np.arange(0.05, 0.951, 0.05), 2)
# The grid tried closest to 0.5 first, so ties go to the threshold training used
GRID_ORDER = np.argsort(np.abs(GRID - 0.5), kind="stable")
PARENTS = [[i for i, n in enumerate(TASK3_LABELS) if to_task2(n) == p] for p in TASK2_LABELS]


def f1_columns(true, pred):
    """F1 per column of two boolean matrices (n tweets x k labels)."""
    tp = (true & pred).sum(0)
    wrong = (true != pred).sum(0)
    return np.where(tp > 0, 2 * tp / np.maximum(2 * tp + wrong, 1), 0.0)


def scores(pred, y3, y2):
    """Macro-F1 for task 3, and task 2 and 1 derived from the same predictions."""
    pred2 = np.stack([pred[:, c].any(1) for c in PARENTS], 1)
    yes, guess = y2.any(1), pred.any(1)
    return {
        "task 3": f1_columns(y3, pred).mean(),
        "task 2": f1_columns(y2, pred2).mean(),
        "task 1": f1_columns(np.stack([yes, ~yes], 1), np.stack([guess, ~guess], 1)).mean(),
        "per technique": f1_columns(y3, pred),
    }


def best_thresholds(probs, y3, per_technique):
    """Thresholds from GRID that maximise F1 per technique (per_technique) or macro-F1 (one for all)."""
    # f1[g, c]: F1 of technique c at threshold GRID[g]
    f1 = np.stack([f1_columns(y3, probs >= g) for g in GRID])
    if per_technique:
        return GRID[GRID_ORDER[np.argmax(f1[GRID_ORDER], axis=0)]]
    return np.full(y3.shape[1], GRID[GRID_ORDER[np.argmax(f1.mean(1)[GRID_ORDER])]])


def cross_validated(probs, y3, y2, per_technique, folds=5, repeats=20):
    """Mean scores over `repeats` random splits; thresholds always chosen on other folds."""
    results = []
    for r in range(repeats):
        fold = np.random.default_rng(r).permutation(len(probs)) % folds
        pred = np.zeros_like(y3)
        for k in range(folds):
            held_out = fold == k
            t = best_thresholds(probs[~held_out], y3[~held_out], per_technique)
            pred[held_out] = probs[held_out] >= t
        results.append(scores(pred, y3, y2))
    return {key: np.mean([s[key] for s in results], axis=0) for key in results[0]}


def arrays(rows):
    """Probabilities (n x 7) and true labels for tasks 3 and 2, en and es pooled."""
    flat = [r for lang in LANGS for r in rows[lang]]
    probs = np.array([[r["probs"][n] for n in TASK3_LABELS] for r in flat])
    y3 = np.array([[n in r["label"] for n in TASK3_LABELS] for r in flat])
    y2 = np.array([[n in r["label_task2"] for n in TASK2_LABELS] for r in flat])
    return probs, y3, y2


def fmt(xs):
    xs = np.asarray(xs)
    return f"{xs.mean():.3f} ± {xs.std():.3f}" if len(xs) > 1 else f"{xs.mean():.3f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--outputs", default="outputs")
    parser.add_argument("--out", default="results")
    args = parser.parse_args()
    variants = load_variants(args.outputs)
    if not variants:
        print(f"No finished task 3 runs in {args.outputs}/")
        return

    methods = ["0.5", "global (CV)", "per technique (CV)", "per technique, tuned on all of val"]
    results, chosen = [], {}
    for key, runs in variants.items():
        name = build_table({key: runs}, None)[0][0]
        per_seed = {m: [] for m in methods}
        thresholds = []
        for _, rows, _ in runs:
            probs, y3, y2 = arrays(rows)
            per_seed["0.5"].append(scores(probs >= 0.5, y3, y2))
            per_seed["global (CV)"].append(cross_validated(probs, y3, y2, per_technique=False))
            per_seed["per technique (CV)"].append(cross_validated(probs, y3, y2, per_technique=True))
            t = best_thresholds(probs, y3, per_technique=True)
            per_seed["per technique, tuned on all of val"].append(scores(probs >= t, y3, y2))
            thresholds.append(t)
        results.append((name, per_seed, np.mean(thresholds, axis=0)))
        chosen[name] = {
            "global": float(np.mean([best_thresholds(*arrays(rows)[:2], per_technique=False)[0] for _, rows, _ in runs])),
            "per technique": dict(zip(TASK3_LABELS, np.round(np.mean(thresholds, axis=0), 3).tolist())),
        }
    results.sort(key=lambda r: -np.mean([s["task 3"] for s in r[1]["per technique (CV)"]]))

    lines = [
        "# Task 3: decision thresholds",
        "",
        "Macro-F1 on the validation sets (en and es pooled), mean ± std over seeds. *CV*: thresholds",
        "chosen on other tweets than the ones scored (5-fold cross-validation within the validation set,",
        "20 random splits), so these are honest. The last column chooses and scores on the same tweets",
        "and is too optimistic: do not report it as a result.",
        "",
    ]
    for task in ("task 3", "task 2", "task 1"):
        lines += [f"## {task.capitalize()}", "", "| variant | " + " | ".join(methods) + " |",
                  "|---|" + "---:|" * len(methods)]
        lines += [f"| {name} | " + " | ".join(fmt([s[task] for s in per_seed[m]]) for m in methods) + " |"
                  for name, per_seed, _ in results]
        lines.append("")
    name, per_seed, mean_t = results[0]
    lines += [
        f"## Per technique: {name}",
        "",
        "F1 with 0.5 and with cross-validated thresholds per technique; the threshold is the one chosen on",
        "the whole validation set (mean over seeds), which `task3_thresholds.json` keeps for the test set.",
        "",
        "| technique | F1 at 0.5 | F1, per technique (CV) | threshold |",
        "|---|---:|---:|---:|",
    ]
    for i, n in enumerate(TASK3_LABELS):
        lines.append(f"| {n} | {fmt([s['per technique'][i] for s in per_seed['0.5']])} | "
                     f"{fmt([s['per technique'][i] for s in per_seed['per technique (CV)']])} | {mean_t[i]:.2f} |")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "task3_thresholds.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "task3_thresholds.json").write_text(json.dumps(chosen, indent=2), encoding="utf-8")
    print("\n".join(lines[7:]).replace("±", "+-"))
    print(f"\nWrote {out / 'task3_thresholds.md'} and {out / 'task3_thresholds.json'}")


if __name__ == "__main__":
    main()
