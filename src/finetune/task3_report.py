"""Compare the task 3 runs in outputs/task3-*/ on the validation sets.

Runs that differ only in seed are one variant (mean ± std). From the same predictions it scores
task 3 (7 techniques), task 2 (their 3 categories) and task 1 (any technique at all).

If task 1 models have validation predictions (src/finetune/predict.py), every variant is also scored
with a gate, which uses the task 1 answer (mean probability over the models given with --gate):
  task 1 says no  -> no technique
  task 1 says yes -> the predicted techniques, or the most probable one if none reached 0.5

Run from the repo root, after fetching outputs/:
    python -m src.finetune.task3_report
Writes results/task3_summary.md.
"""
import argparse
import glob
import json
from collections import defaultdict
from pathlib import Path

import yaml

from src.finetune.data import TASK2_LABELS, TASK3_LABELS, to_task2

LANGS = ("en", "es")


def f1(true, pred):
    tp = sum(t and p for t, p in zip(true, pred))
    wrong = sum(t != p for t, p in zip(true, pred))
    return 2 * tp / (2 * tp + wrong) if tp else 0.0


def label_f1s(true_sets, pred_sets, names):
    return {n: f1([n in t for t in true_sets], [n in p for p in pred_sets]) for n in names}


def mean(xs):
    return sum(xs) / len(xs)


def fmt(xs):
    m = mean(xs)
    return f"{m:.3f} ± {mean([(x - m) ** 2 for x in xs]) ** 0.5:.3f}" if len(xs) > 1 else f"{m:.3f}"


def score(rows, gate=None):
    """rows: {lang: [prediction rows]}; gate: {(lang, tweet_id): task 1 probability} or None."""
    def predicted(lang, r):
        if gate is None:
            return set(r["prediction"])
        if gate[lang, r["tweet_id"]] < 0.5:
            return set()
        return set(r["prediction"]) or {max(r["probs"], key=r["probs"].get)}

    true3, pred3, true2 = {}, {}, {}
    for lang, lang_rows in rows.items():
        true3[lang] = [set(r["label"]) for r in lang_rows]
        true2[lang] = [set(r["label_task2"]) for r in lang_rows]
        pred3[lang] = [predicted(lang, r) for r in lang_rows]
    pool = lambda d: [x for lang in rows for x in d[lang]]
    pred2 = [{to_task2(n) for n in p} for p in pool(pred3)]
    per_label = label_f1s(pool(true3), pool(pred3), TASK3_LABELS)
    yes, guess = [bool(t) for t in pool(true2)], [bool(p) for p in pool(pred3)]
    return {
        "per_label": per_label,
        "task 3": mean(list(per_label.values())),
        **{f"task 3 {lang}": mean(list(label_f1s(true3[lang], pred3[lang], TASK3_LABELS).values())) for lang in rows},
        "task 2": mean(list(label_f1s(pool(true2), pred2, TASK2_LABELS).values())),
        "task 1": mean([f1(yes, guess), f1([not y for y in yes], [not g for g in guess])]),
    }


def variant_name(cfg):
    parts = [cfg["model"]["name"].split("/")[-1], "+".join(cfg["data"]["train_languages"]), cfg["loss"]["type"]]
    if cfg["model"].get("init_from"):
        parts.append("from task 1")
    return ", ".join(parts)


def load_gate(patterns):
    """Mean task 1 probability per (lang, tweet_id) over the runs that have validation predictions."""
    runs = [Path(d) for p in patterns for d in sorted(glob.glob(p))]
    runs = [r for r in runs if all((r / f"val_predictions_{lang}.json").exists() for lang in LANGS)]
    if not runs:
        return None, []
    probs = defaultdict(list)
    for run in runs:
        for lang in LANGS:
            for r in json.loads((run / f"val_predictions_{lang}.json").read_text(encoding="utf-8")):
                probs[lang, r["tweet_id"]].append(r["prob_propaganda"])
    return {k: mean(v) for k, v in probs.items()}, runs


def load_variants(outputs):
    """{config without seed: [(cfg, {lang: validation prediction rows}, run folder)]}"""
    variants = defaultdict(list)
    for run in sorted(Path(outputs).glob("task3-*")):
        files = {lang: run / f"val_predictions_{lang}.json" for lang in LANGS}
        if not (run / "config.yaml").exists() or not all(f.exists() for f in files.values()):
            print(f"Skipped {run.name}: not finished")
            continue
        cfg = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
        key = json.dumps({k: v for k, v in cfg.items() if k not in ("seed", "run_name", "save_model")}, sort_keys=True)
        variants[key].append((cfg, {lang: json.loads(f.read_text(encoding="utf-8")) for lang, f in files.items()}, run))
    return variants


def build_table(variants, gate):
    """[(variant name, gated?, [scores of each seed])], best task 3 score first."""
    table = []
    for runs in variants.values():
        name = variant_name(runs[0][0])
        if name in [t[0] for t in table]:  # same headline settings, other details: see config.yaml
            name += f" ({sum(t[0].startswith(name) for t in table) + 1})"
        table.append((name, False, [score(rows) for _, rows, _ in runs]))
        if gate is not None:
            table.append((name, True, [score(rows, gate) for _, rows, _ in runs]))
    table.sort(key=lambda t: -mean([s["task 3"] for s in t[2]]))
    return table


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
    gate, gate_runs = load_gate(args.gate or [f"{args.outputs}/study-mmBERT-base-en+es/final_seed*"])
    table = [(name + (" + task 1 gate" if gated else ""), s) for name, gated, s in build_table(variants, gate)]

    columns = ["task 3", "task 3 en", "task 3 es", "task 2", "task 1"]
    lines = [
        "# Task 3 results: propaganda techniques",
        "",
        "Macro-F1 on the validation sets, en and es pooled unless the column says otherwise. Task 2 and",
        "task 1 are derived from the same task 3 predictions. Best task 3 score first.",
        "",
        "| variant | seeds | " + " | ".join(columns) + " |",
        "|---|---:|" + "---:|" * len(columns),
        *(f"| {name} | {len(s)} | " + " | ".join(fmt([x[c] for x in s]) for c in columns) + " |" for name, s in table),
        "",
    ]
    if gate is not None:
        lines += ["Gate: mean task 1 probability of " + ", ".join(r.as_posix() for r in gate_runs) + ".", ""]
    else:
        lines += ["No gate: the task 1 runs have no val_predictions_*.json (run src/finetune/predict.py on them).", ""]
    rows = next(iter(variants.values()))[0][1]
    support = {n: sum(n in r["label"] for lang in rows for r in rows[lang]) for n in TASK3_LABELS}
    lines += [
        "## F1 per technique",
        "",
        "Mean over seeds. *n* = validation tweets with the technique: below ~20, one tweet more or less",
        "moves the F1 by several points.",
        "",
        "| technique | n | " + " | ".join(name for name, _ in table) + " |",
        "|---|---:|" + "---:|" * len(table),
        *(f"| {n} | {support[n]} | " + " | ".join(f"{mean([x['per_label'][n] for x in s]):.3f}" for _, s in table) + " |"
          for n in sorted(TASK3_LABELS, key=lambda n: -support[n])),
    ]
    Path(args.out).mkdir(parents=True, exist_ok=True)
    path = Path(args.out) / "task3_summary.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[5:]).replace("±", "+-"))
    print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
