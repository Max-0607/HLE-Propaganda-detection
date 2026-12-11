"""Summarize all task 1 runs in outputs/ as one table. Standard library only.

Run from the repo root:
    python -m src.finetune.summarize
    python -m src.finetune.summarize --epochs     # also mean macro-F1 per epoch (overfitting check)
Also writes results/task1_summary.md (tables, incl. per epoch) and results/task1_summary.csv.
"""
import argparse
import csv
import glob
from datetime import date
import json
import re
from pathlib import Path

RUN_NAME = re.compile(r"task1-(?P<model>.+)-(?P<langs>(?:en|es)(?:\+(?:en|es))*)-seed(?P<seed>\d+)-(?P<job>\w+)$")
TFIDF_EN_F1 = 0.6254  # README: TF-IDF + logistic regression, English validation set


def per_epoch(run_dir):
    """Mean macro-F1 per epoch, from log_history.json (or, for older runs, the kept checkpoint,
    which may stop at the best epoch)."""
    if (run_dir / "log_history.json").exists():
        history = json.load(open(run_dir / "log_history.json", encoding="utf-8"))
    else:
        states = glob.glob(str(run_dir / "checkpoint-*" / "trainer_state.json"))
        if not states:
            return []
        last = max(states, key=lambda s: int(Path(s).parent.name.split("-")[1]))
        history = json.load(open(last, encoding="utf-8"))["log_history"]
    # The final evaluation of the reloaded best model repeats the last epoch number: keep the first
    scores = {}
    for h in history:
        if "eval_f1_macro_mean" in h:
            scores.setdefault(h["epoch"], h["eval_f1_macro_mean"])
    return sorted(scores.items())


LANGS = ("en", "es")
METRICS = [("macro-F1", "f1_macro"), ("F1 true", "f1_propaganda"), ("F1 false", "f1_not_propaganda")]


def add_f1_false(m):
    """Runs from before metrics.py saved f1_not_propaganda: with two classes macro-F1 is the mean
    of the two per-class F1s, so F1 false = 2 * macro-F1 - F1 true (exact)."""
    for lang in LANGS:
        macro, true = m.get(f"eval_{lang}_f1_macro"), m.get(f"eval_{lang}_f1_propaganda")
        if macro is not None and true is not None:
            m.setdefault(f"eval_{lang}_f1_not_propaganda", 2 * macro - true)
    return m


def results_per_test_language(runs):
    """One result per (run, test language). Every run is evaluated on en and es: a test language
    the model was trained on is a same-language result, the other one a cross-lingual result."""
    results = []
    for match, m, _ in runs:
        trained = match["langs"].split("+")
        for lang in LANGS:
            if f"eval_{lang}_f1_macro" not in m:
                continue
            results.append({
                "model": match["model"], "trained on": match["langs"], "tested on": lang,
                "seed": match["seed"], "cross-lingual": lang not in trained, "job": match["job"],
                **{name: m.get(f"eval_{lang}_{key}") for name, key in METRICS},
            })
    return results


def fmt(x):
    return f"{x:.3f}" if x is not None else "-"


def markdown_table(results, bold_best):
    lines = ["| model | trained on | tested on | seed | " + " | ".join(n for n, _ in METRICS) + " |",
             "|---|---|---|---:|" + "---:|" * len(METRICS)]
    # Best macro-F1 per test language in bold
    best = {lang: max((r["macro-F1"] for r in results if r["tested on"] == lang), default=None) for lang in LANGS}
    for r in sorted(results, key=lambda r: (r["tested on"], r["model"], r["trained on"], r["seed"])):
        cells = [fmt(r[n]) for n, _ in METRICS]
        if bold_best and r["macro-F1"] == best[r["tested on"]]:
            cells = [f"**{c}**" for c in cells]
        lines.append(f"| {r['model']} | {r['trained on']} | {r['tested on']} | {r['seed']} | " + " | ".join(cells) + " |")
    return lines


def print_table(title, results):
    header = f"{'model':<14} {'trained':<8} {'tested':<7} {'seed':>4}  " + " ".join(f"{n:>9}" for n, _ in METRICS)
    print(f"\n{title}\n{header}\n" + "-" * len(header))
    for r in sorted(results, key=lambda r: (r["tested on"], r["model"], r["trained on"], r["seed"])):
        print(f"{r['model']:<14} {r['trained on']:<8} {r['tested on']:<7} {r['seed']:>4}  "
              + " ".join(f"{fmt(r[n]):>9}" for n, _ in METRICS))


def write_files(runs, results, out_dir):
    """Write <out_dir>/task1_summary.md (tables to read) and task1_summary.csv (to analyse)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / "task1_summary.csv", "w", encoding="utf-8", newline="") as f:
        fields = ["model", "trained on", "tested on", "seed", *(n for n, _ in METRICS), "cross-lingual", "job"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in results:
            writer.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()})

    same = [r for r in results if not r["cross-lingual"]]
    cross = [r for r in results if r["cross-lingual"]]
    lines = [
        "# Task 1 results: binary propaganda detection",
        "",
        "Scores on the validation sets, for the best epoch of each run.",
        "F1 true = F1 of the propaganda class, F1 false = F1 of the not-propaganda class;",
        "macro-F1 is their mean.",
        f"TF-IDF + logistic regression baseline, English macro-F1: {TFIDF_EN_F1:.3f}.",
        f"Generated by `python -m src.finetune.summarize` on {date.today()}.",
        "",
        "## Tested on a training language",
        "",
        "Best macro-F1 per test language in bold.",
        "",
        *markdown_table(same, bold_best=True),
    ]
    if cross:
        lines += [
            "",
            "## Cross-lingual: tested on the language the model was not trained on",
            "",
            *markdown_table(cross, bold_best=False),
        ]

    epochs = {(match["model"], match["langs"], match["seed"]): per_epoch(run_dir) for match, _, run_dir in runs}
    n_epochs = max((len(e) for e in epochs.values()), default=0)
    if n_epochs:
        lines += [
            "",
            "## Training check: macro-F1 per epoch",
            "",
            "Mean of en and es macro-F1, the score used to pick the best epoch.",
            "Falling scores in later epochs mean the model overfits.",
            "",
            "| model | trained on | seed | " + " | ".join(f"epoch {i + 1}" for i in range(n_epochs)) + " |",
            "|---|---|---:|" + "---:|" * n_epochs,
        ]
        for (model, langs, seed), per in epochs.items():
            cells = [f"{f:.3f}" for _, f in per] + ["-"] * (n_epochs - len(per))
            lines.append(f"| {model} | {langs} | {seed} | " + " | ".join(cells) + " |")

    (out_dir / "task1_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nWrote {out_dir / 'task1_summary.md'} and {out_dir / 'task1_summary.csv'}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs", default="outputs")
    parser.add_argument("--epochs", action="store_true")
    parser.add_argument("--out", default="results", help="folder for task1_summary.md and .csv")
    args = parser.parse_args()

    runs = []
    for metrics_file in sorted(Path(args.outputs).glob("task1-*/val_metrics.json")):
        match = RUN_NAME.match(metrics_file.parent.name)
        if not match:
            continue
        m = add_f1_false(json.load(open(metrics_file, encoding="utf-8")))
        runs.append((match, m, metrics_file.parent))

    if not runs:
        print(f"No finished runs in {args.outputs}/")
        return
    runs.sort(key=lambda r: (r[0]["model"], r[0]["langs"], r[0]["seed"]))
    results = results_per_test_language(runs)

    print_table("Tested on a training language", [r for r in results if not r["cross-lingual"]])
    print_table("Cross-lingual (tested on the other language)", [r for r in results if r["cross-lingual"]])
    if args.epochs:
        print("\nMean macro-F1 per epoch")
        for match, _, run_dir in runs:
            print(f"{match['model']:<14} {match['langs']:<6} "
                  + ", ".join(f"{e:.0f}: {f:.3f}" for e, f in per_epoch(run_dir)))
    print(f"\nValidation set. F1 true/false = F1 of the propaganda/not-propaganda class. "
          f"TF-IDF baseline, English: {TFIDF_EN_F1:.3f}")
    write_files(runs, results, args.out)


if __name__ == "__main__":
    main()
