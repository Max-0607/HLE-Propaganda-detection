"""Combine several trained models by voting, and measure on the validation set whether it helps.

Groups (each needs val_predictions_<lang>.json in its runs; see src/finetune/predict.py):
  - each study's final seeds:    outputs/study-<model>-<languages>/final_seed*
  - train.py runs with the same settings and different seeds: outputs/task1-<model>-<languages>-seed*
  - all of them together (models of different kinds) when there is more than one study
Two ways to vote:
  - soft:     mean probability of propaganda >= 0.5
  - majority: more than half of the models say propaganda
Run from the repo root, after fetching outputs/:
    python -m src.finetune.ensemble
Writes results/ensemble_summary.md, and the soft-vote test predictions of each group to
outputs/ensemble-<group>/test_predictions_<lang>.json (same format as a single run).
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import yaml

from src.finetune.summarize import RUN_NAME


def macro_f1(labels, preds):
    """Mean of the F1 of both classes (as sklearn's f1_score(average="macro") for two classes)."""
    f1s = []
    for cls in (True, False):
        tp = sum(l == cls and p == cls for l, p in zip(labels, preds))
        fp = sum(l != cls and p == cls for l, p in zip(labels, preds))
        fn = sum(l == cls and p != cls for l, p in zip(labels, preds))
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0)
    return sum(f1s) / 2


def load(path):
    """{tweet_id: row}"""
    return {row["tweet_id"]: row for row in json.loads(Path(path).read_text(encoding="utf-8"))}


def vote(runs_rows, ids):
    """Soft and majority votes over runs (lists of {tweet_id: row}), for the tweets in ids."""
    n = len(runs_rows)
    soft = [sum(r[i]["prob_propaganda"] for r in runs_rows) / n >= 0.5 for i in ids]
    majority = [sum(r[i]["prediction"] for r in runs_rows) > n / 2 for i in ids]
    return soft, majority


def evaluate_group(name, runs, langs, out_root):
    """Rows of the summary table for one group; writes the group's test predictions."""
    lines = []
    for lang in langs:
        val = [load(run / f"val_predictions_{lang}.json") for run in runs]
        ids = sorted(set.intersection(*(set(v) for v in val)))
        labels = [val[0][i]["label"] for i in ids]
        singles = [macro_f1(labels, [v[i]["prediction"] for i in ids]) for v in val]
        soft, majority = vote(val, ids)
        mean = sum(singles) / len(singles)
        std = (sum((s - mean) ** 2 for s in singles) / len(singles)) ** 0.5
        lines.append(f"| {name} | {len(runs)} | {lang} | {mean:.3f} ± {std:.3f} | {max(singles):.3f} | "
                     f"{macro_f1(labels, soft):.3f} | {macro_f1(labels, majority):.3f} |")

        test_files = [run / f"test_predictions_{lang}.json" for run in runs]
        if all(f.exists() for f in test_files) and all("prob_propaganda" in next(iter(load(f).values())) for f in test_files):
            test = [load(f) for f in test_files]
            test_ids = sorted(set.intersection(*(set(t) for t in test)))
            soft_test, _ = vote(test, test_ids)
            out = out_root / f"ensemble-{name}"
            out.mkdir(parents=True, exist_ok=True)
            rows = [{"tweet_id": i, "prediction": p} for i, p in zip(test_ids, soft_test)]
            (out / f"test_predictions_{lang}.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
            (out / "members.txt").write_text("\n".join(str(r) for r in runs) + "\n", encoding="utf-8")
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--outputs", default="outputs")
    parser.add_argument("--out", default="results")
    args = parser.parse_args()
    outputs = Path(args.outputs)

    groups = {}
    for study in sorted(outputs.glob("study-*")):
        runs = sorted(d for d in study.glob("final_seed*") if list(d.glob("val_predictions_*.json")))
        if runs and yaml.safe_load((runs[0] / "config.yaml").read_text(encoding="utf-8")).get("task", 1) != 1:
            continue  # task 3: several labels per tweet, not this kind of vote
        if runs:
            groups[study.name.removeprefix("study-")] = runs
        elif list(study.glob("final_seed*")):
            print(f"{study.name}: final runs have no val_predictions_*.json yet: run src/finetune/predict.py on them")
    # train.py runs: same config apart from the seed = one group (members.txt lists them)
    by_config = defaultdict(list)
    for run in sorted(outputs.glob("task1-*")):
        match = RUN_NAME.match(run.name)
        if match and list(run.glob("val_predictions_*.json")) and (run / "config.yaml").exists():
            cfg = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
            cfg.pop("seed", None)
            cfg.pop("run_name", None)
            by_config[(match["model"], match["langs"], json.dumps(cfg, sort_keys=True))].append(run)
    names = defaultdict(int)
    for (model, langs, _), runs in by_config.items():
        if len(runs) > 1:
            names[(model, langs)] += 1
            n = names[(model, langs)]
            groups[f"runs-{model}-{langs}" + (f"-{n}" if n > 1 else "")] = runs
    if len(groups) > 1:
        groups["all-models"] = [run for runs in groups.values() for run in runs]
    if not groups:
        print("Nothing to combine.")
        return

    langs = sorted({p.stem.split("_")[-1] for runs in groups.values() for r in runs for p in r.glob("val_predictions_*.json")})
    lines = [
        "# Ensembles: voting between trained models",
        "",
        "Macro-F1 on the validation sets. *Single models* is the mean ± std (and the best) of the",
        "models alone; *soft vote* averages their probabilities of propaganda, *majority* counts their",
        "yes/no answers. The soft-vote test predictions are in `outputs/ensemble-<group>/`.",
        "",
        "| group | models | lang | single models | best single | soft vote | majority |",
        "|---|---:|---|---:|---:|---:|---:|",
    ]
    for name, runs in groups.items():
        lines += evaluate_group(name, runs, langs, outputs)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    path = Path(args.out) / "ensemble_summary.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[6:]).replace("±", "+-"))
    print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
