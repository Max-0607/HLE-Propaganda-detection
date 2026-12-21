"""Search for good training settings for one model and training set, in one job.

Task 1 (configs/task1.yaml). The ladder, run in order on top of the config:
  1. baseline        the config as it is
  2. lr screen       successive halving over learning rates; the winner is kept only if a full
                     run with it beats the current score
  3. greedy steps    one change at a time (dropout, loss, label smoothing, weight decay, epochs); the
                     best alternative is kept only if it beats the current score by > min_gain
  4. final           the chosen settings retrained with several seeds: mean +- std

Score = mean macro-F1 over the evaluation languages at the best epoch (as in train.py).
A run of MrBERT on en+es takes ~5 minutes on one H100, so the whole ladder takes ~2 hours.

Task 3 (configs/task3.yaml, `task: 3`): its scores vary ~3x more between seeds, so every step is
trained with 3 seeds (--step-seeds) and compared on their mean, and a change must gain > 0.01:
  baseline, epochs (12), learning rate (2e-5, 5e-5), strength of the loss weights (0.25, 1),
  then final: the chosen settings with 3 NEW seeds (3, 4, 5), so the final score is not inflated
  by having picked the winner on the same runs. ~21 runs of ~5 minutes: ~2.5 hours.
    sbatch -A <account> -q <queue> launch.sh -m src.finetune.study --config configs/task3.yaml

Run from the repo root:
    python -m src.finetune.study --config configs/task1.yaml --set model.name=BSC-LT/MrBERT --quick
On MareNostrum 5:
    sbatch -A <account> -q <queue> launch.sh -m src.finetune.study --config configs/task1.yaml \\
        --set model.name=BSC-LT/MrBERT --set "data.train_languages=[en,es]"

Results in outputs/study-<model>-<train languages>/ (task 3: study-task3-<model>-<languages>/): ladder.csv and ladder.md (every run and
whether its change was kept), final_cfg.yaml, study.log, one folder per run.
Finished runs are not repeated: if the job hits its time limit, submit it again and it continues
(--force runs everything again).
"""
import argparse
import copy
import csv
import json
import logging
import math
import time
from collections import defaultdict
from pathlib import Path

import yaml

from src.finetune.train import load_config, run_training

LOG = logging.getLogger("study")


def apply_overrides(cfg, overrides):
    """Copy of cfg with {"training.learning_rate": 5e-5, ...} applied."""
    cfg = copy.deepcopy(cfg)
    for key, value in overrides.items():
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = value
    return cfg


def summarize_run(val_metrics, log_history, seconds):
    """The numbers of one run that the ladder compares."""
    # Trainer logs each evaluation in several entries (one per language + the mean); merge them
    # per epoch. The final evaluation of the reloaded best model repeats the last epoch: keep the first.
    per_epoch = defaultdict(dict)
    for h in log_history:
        if any(k.startswith("eval_") for k in h):
            for k, v in h.items():
                per_epoch[h["epoch"]].setdefault(k, v)
    scored = {e: m for e, m in per_epoch.items() if "eval_f1_macro_mean" in m}
    best_epoch = max(scored, key=lambda e: scored[e]["eval_f1_macro_mean"])
    langs = sorted(k[len("eval_"):-len("_f1_macro")] for k in val_metrics if k.endswith("_f1_macro"))
    train_losses = [h["loss"] for h in log_history if "loss" in h and best_epoch - 1 < h["epoch"] <= best_epoch]
    return {
        "f1_mean": val_metrics["eval_f1_macro_mean"],
        **{f"{lang}_f1": val_metrics[f"eval_{lang}_f1_macro"] for lang in langs},
        "val_loss": sum(val_metrics[f"eval_{lang}_loss"] for lang in langs) / len(langs),
        "train_loss": sum(train_losses) / len(train_losses) if train_losses else float("nan"),
        "best_epoch": round(best_epoch),
        "epochs_run": round(max(per_epoch)),
        "seconds": seconds,
    }


class Study:
    """Refinement of one model: LR screening + greedy ladder + final seeds."""

    def __init__(self, name, base_cfg, args, min_gain=0.005, step_seeds=None):
        self.dir = Path(args.outputs) / name
        self.dir.mkdir(parents=True, exist_ok=True)
        self.args = args
        self.min_gain = min_gain  # below this gain in macro-F1 a change is not kept
        self.step_seeds = step_seeds  # None: one run per step, with the config's seed
        self.cfg = base_cfg
        self.rows = []
        self.n_step = 0
        self.summary = self._run_seeds("s00_baseline", self.cfg)
        self._add_row("baseline", "-", self.summary, "start")

    def _run(self, run_name, cfg, keep_model=False):
        run_dir = self.dir / run_name
        done = run_dir / "summary.json"
        if done.exists() and not self.args.force:
            # Reuse only a run with exactly this config: the same run name can mean other settings
            # after a step was added or changed (e.g. final_seed0 after a new step was kept)
            saved = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
            if saved == cfg:
                LOG.info(f"{run_name}: already done, reusing")
                return json.loads(done.read_text(encoding="utf-8"))
            LOG.info(f"{run_name}: done before with other settings, training again")
        else:
            LOG.info(f"{run_name}: training")
        start = time.time()
        val_metrics, log_history = run_training(cfg, run_dir, keep_model=keep_model)
        summary = summarize_run(val_metrics, log_history, time.time() - start)
        done.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        LOG.info(f"{run_name}: mean macro-F1 {summary['f1_mean']:.4f} at epoch {summary['best_epoch']}")
        return summary

    def _run_seeds(self, run_name, cfg):
        """One run, or with step_seeds one run per seed (run_name/seed<s>) and their mean."""
        if not self.step_seeds:
            return self._run(run_name, cfg)
        runs = [self._run(f"{run_name}/seed{s}", apply_overrides(cfg, {"seed": s})) for s in self.step_seeds]
        mean = {k: sum(r[k] for r in runs) / len(runs) for k in runs[0]}
        mean["f1_std"] = math.sqrt(sum((r["f1_mean"] - mean["f1_mean"]) ** 2 for r in runs) / len(runs))
        mean["best_epoch"] = round(mean["best_epoch"], 1)
        mean["seconds"] = sum(r["seconds"] for r in runs)
        LOG.info(f"{run_name}: mean macro-F1 over seeds {self.step_seeds}: {mean['f1_mean']:.4f} +- {mean['f1_std']:.4f}")
        return mean

    def _add_row(self, step, variant, summary, decision):
        row = {"step": step, "variant": variant}
        row.update({k: round(v, 4) if isinstance(v, float) else v for k, v in summary.items() if k != "seconds"})
        row["minutes"] = round(summary["seconds"] / 60, 1)
        row["decision"] = decision
        self.rows.append(row)
        self._save_ladder()

    def _save_ladder(self):
        fields = list(dict.fromkeys(k for row in self.rows for k in row))
        with open(self.dir / "ladder.csv", "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(self.rows)
        lines = ["| " + " | ".join(fields) + " |", "|" + "---|" * len(fields)]
        for row in self.rows:
            cells = [str(row.get(k, "")) for k in fields]
            if row["decision"] == "KEPT":
                cells = [f"**{c}**" for c in cells]
            lines.append("| " + " | ".join(cells) + " |")
        (self.dir / "ladder.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    def lr_screen(self, lrs, rungs=(1, 3)):
        """Successive halving over learning rates.

        `rungs` are epoch budgets: all candidates train for rungs[0] epochs, the best half for
        rungs[1], and so on. The screen uses a constant learning rate, so the candidates differ in
        nothing else. With a constant rate and the same seed, the first epochs of a longer run are
        the same as the shorter run, so each rung starts from scratch instead of keeping
        checkpoints (which would need several GB per candidate).
        """
        self.n_step += 1
        alive = list(lrs)
        for rung in rungs:
            scores = {}
            for lr in alive:
                screen = {"training.learning_rate": lr, "training.lr_scheduler_type": "constant",
                          "training.num_train_epochs": rung}
                if "warmup_ratio" in self.cfg["training"]:
                    screen["training.warmup_ratio"] = 0.0
                cfg = apply_overrides(self.cfg, screen)
                summary = self._run(f"s{self.n_step:02d}_lr_screen/lr_{lr:g}_epochs_{rung}", cfg)
                scores[lr] = summary["f1_mean"]
            alive.sort(key=lambda lr: -scores[lr])
            keep = max(1, math.ceil(len(alive) / 2))
            LOG.info(f"LR SCREEN {rung} epochs: { {lr: round(scores[lr], 4) for lr in alive} } -> keep the best {keep}")
            alive = alive[:keep]
        best_lr = alive[0]
        LOG.info(f"LR SCREEN -> learning rate {best_lr}")
        if best_lr != self.cfg["training"]["learning_rate"]:
            # The new rate replaces the old one only if a full run (normal schedule) confirms it
            self.step("lr", [{"training.learning_rate": best_lr}], count=False)
        return best_lr

    def step(self, name, alternatives, count=True):
        """Try the alternatives of ONE change on top of the current config.

        The best alternative is kept only if it beats the current mean macro-F1 by more than
        min_gain; otherwise the config stays as it is.
        """
        if count:
            self.n_step += 1
        ref = self.summary["f1_mean"]
        results = []
        for overrides in alternatives:
            cfg = apply_overrides(self.cfg, overrides)
            tag = "_".join(f"{k.split('.')[-1]}-{v:g}" if isinstance(v, (int, float)) else f"{k.split('.')[-1]}-{v}"
                           for k, v in overrides.items())
            results.append((cfg, self._run_seeds(f"s{self.n_step:02d}_{name}_{tag}", cfg), overrides))
        best = max(range(len(results)), key=lambda i: results[i][1]["f1_mean"])
        accept = results[best][1]["f1_mean"] > ref + self.min_gain
        for i, (_, summary, overrides) in enumerate(results):
            self._add_row(name, str(overrides), summary, "KEPT" if accept and i == best else "rejected")
        if accept:
            self.cfg, self.summary = results[best][0], results[best][1]
        LOG.info(f"STEP {name}: best {results[best][2]} macro-F1 {results[best][1]['f1_mean']:.4f} "
                 f"vs current {ref:.4f} -> {'KEPT' if accept else 'rejected'}")
        return accept

    def final(self, seeds):
        """Retrain the chosen configuration with several seeds; these runs keep their model
        and test predictions."""
        with open(self.dir / "final_cfg.yaml", "w", encoding="utf-8") as f:
            yaml.safe_dump(self.cfg, f, sort_keys=False)
        # configs/task3.yaml has save_model: false, meant for single runs; final models are needed later
        save = {} if self.cfg.get("save_model", True) else {"save_model": True}
        scores = []
        for seed in seeds:
            summary = self._run(f"final_seed{seed}", apply_overrides(self.cfg, {"seed": seed, **save}), keep_model=True)
            self._add_row("final", f"seed {seed}", summary, "final")
            scores.append(summary["f1_mean"])
        mean = sum(scores) / len(scores)
        std = math.sqrt(sum((s - mean) ** 2 for s in scores) / len(scores))
        LOG.info(f"FINAL config: {self.cfg}")
        LOG.info(f"FINAL mean macro-F1 over {len(seeds)} seeds: {mean:.4f} +- {std:.4f}")
        return mean, std


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--outputs", default="outputs")
    parser.add_argument("--seeds", type=int, nargs="+", help="seeds of the final runs (task 1: 0 1 2, task 3: 3 4 5)")
    parser.add_argument("--step-seeds", type=int, nargs="+", default=[0, 1, 2], help="task 3: seeds of every step")
    parser.add_argument("--min-gain", type=float, help="gain needed to keep a change (task 1: 0.005, task 3: 0.01)")
    parser.add_argument("--force", action="store_true", help="run everything again")
    parser.add_argument("--quick", action="store_true", help="tiny data and epochs: checks the pipeline")
    args = parser.parse_args()

    cfg = load_config(args.config, args.set)
    task = cfg.get("task", 1)
    if task not in (1, 3):
        parser.error(f"no study for task {task}")
    cfg.setdefault("seed", 42)
    if task == 1:
        cfg["training"].setdefault("label_smoothing_factor", 0.0)
    lrs, rungs = [1e-5, 2e-5, 3e-5, 5e-5, 8e-5], (1, 3)
    seeds = args.seeds or ([0, 1, 2] if task == 1 else [3, 4, 5])
    step_seeds = args.step_seeds if task == 3 else None
    name = f"study-{'task3-' if task == 3 else ''}{cfg['model']['name'].split('/')[-1]}-{'+'.join(cfg['data']['train_languages'])}"
    if args.quick:
        cfg = apply_overrides(cfg, {"data.max_train_samples": 64, "data.max_eval_samples": 32,
                                    "data.max_length": 64, "training.num_train_epochs": 1,
                                    "training.per_device_train_batch_size": 8, "training.logging_steps": 2,
                                    "training.bf16": False})
        lrs, rungs, seeds = [2e-5, 5e-5, 8e-5], (1, 2), seeds[:1]
        step_seeds = step_seeds[:2] if step_seeds else None
        name += "-quick"

    Path(args.outputs, name).mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S",
                        handlers=[logging.StreamHandler(), logging.FileHandler(Path(args.outputs, name, "study.log"))])

    if task == 3:
        study = Study(name, cfg, args, min_gain=args.min_gain or 0.01, step_seeds=step_seeds)
        # Weighted loss was still improving at epoch 8
        study.step("epochs", [{"training.num_train_epochs": 12}])
        study.step("lr", [{"training.learning_rate": 2e-5}, {"training.learning_rate": 5e-5}])
        # Weights = (tweets without / tweets with the technique) ** power; 0.5 (square root) so far
        study.step("loss_weights", [{"loss.weight_power": 0.25}, {"loss.weight_power": 1.0}])
        study.final(seeds)
        LOG.info(f"Ladder: {study.dir / 'ladder.md'}")
        return

    study = Study(name, cfg, args, min_gain=args.min_gain or 0.005)
    study.lr_screen(lrs, rungs)
    # ModernBERT ships with dropout 0.0 everywhere
    study.step("dropout", [{"model.dropout": 0.1}, {"model.dropout": 0.2}])
    # ~22% of the training tweets are propaganda: give that class more weight
    study.step("loss", [{"loss.type": "weighted_ce"}, {"loss.type": "focal"}])
    # Penalises over-confident predictions: what the rising validation loss shows
    study.step("label_smoothing", [{"training.label_smoothing_factor": 0.1}])
    study.step("weight_decay", [{"training.weight_decay": 0.1}])
    study.step("epochs", [{"training.num_train_epochs": 3}, {"training.num_train_epochs": 8}])
    study.final(seeds)
    LOG.info(f"Ladder: {study.dir / 'ladder.md'}")


if __name__ == "__main__":
    main()
