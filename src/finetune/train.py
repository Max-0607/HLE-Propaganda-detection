"""Fine-tune an encoder (mmBERT / MrBERT) for DIPROMATS task 1 (propaganda yes/no) or task 3
(which of 7 techniques; `task: 3` in the config, see configs/task3.yaml).

Trains on the languages in data.train_languages (merged into one training set) and evaluates
each language in data.eval_languages separately. The best epoch is the one with the highest
mean macro-F1 over the evaluation languages, so each language counts equally.

Run from the repo root:
    python -m src.finetune.train --config configs/smoke_test.yaml
    python -m src.finetune.train --config configs/task1.yaml --set model.name=BSC-LT/MrBERT
    python -m src.finetune.train --config configs/task1.yaml --set "data.train_languages=[es]"
    python -m src.finetune.train --config configs/task3.yaml
On MareNostrum 5, submit through launch.sh or cluster/submit_all.sh.
Override any config value from the command line:
    ... --set training.learning_rate=5e-5 --set seed=1
"""
import argparse
import gc
import json
import os
import shutil
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from transformers import DataCollatorWithPadding, Trainer, TrainingArguments, set_seed

from src.finetune.data import TASK3_LABELS, TASK_LABELS, build_dataset, data_path
from src.finetune.losses import make_loss_fn, make_multilabel_loss_fn
from src.finetune.metrics import compute_metrics, compute_metrics_task3
from src.finetune.model import load_model, load_tokenizer


class MultiLanguageTrainer(Trainer):
    """Adds eval_f1_macro_mean, the mean macro-F1 over the evaluation languages, and trains with
    the loss from the config's `loss` section (src/finetune/losses.py)."""

    def __init__(self, *args, loss_fn=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.loss_fn = loss_fn

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        if model.training:
            loss = self.loss_fn(outputs.logits, labels)
        else:
            # Validation loss is always plain cross-entropy, so it can be compared between losses
            # (float labels = task 3: one yes/no question per technique)
            plain = F.binary_cross_entropy_with_logits if labels.is_floating_point() else F.cross_entropy
            loss = plain(outputs.logits.float(), labels)
        return (loss, outputs) if return_outputs else loss

    def evaluate(self, eval_dataset=None, **kwargs):
        metrics = super().evaluate(eval_dataset=eval_dataset, **kwargs)
        # Trainer evaluates each language with a separate inner call that passes eval_dataset;
        # only the outer call (eval_dataset=None) sees all languages.
        if eval_dataset is None:
            f1s = [v for k, v in metrics.items() if k.endswith("_f1_macro")]
            metrics["eval_f1_macro_mean"] = sum(f1s) / len(f1s)
            self.log({"eval_f1_macro_mean": metrics["eval_f1_macro_mean"]})
        return metrics


def load_config(path, overrides):
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for override in overrides:
        key, value = override.split("=", 1)
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = yaml.safe_load(value)  # "1e-4" -> float, "[en,es]" -> list, ...
    return cfg


def make_run_name(cfg):
    if cfg.get("run_name"):
        return cfg["run_name"]
    model_short = cfg["model"]["name"].split("/")[-1]
    langs = "+".join(cfg["data"]["train_languages"])
    job_id = os.environ.get("SLURM_JOB_ID", "local")
    return f"task{cfg.get('task', 1)}-{model_short}-{langs}-seed{cfg['seed']}-{job_id}"


def save_predictions(logits, tweets, path):
    """One row per tweet: prediction, probability of propaganda and, if known, the true label."""
    probs = torch.softmax(torch.as_tensor(logits, dtype=torch.float32), dim=-1)[:, 1].tolist()
    rows = []
    for t, p in zip(tweets, probs):
        row = {"tweet_id": t["tweet_id"], "prediction": p >= 0.5, "prob_propaganda": round(p, 5)}
        if "label_task1" in t:
            row["label"] = bool(t["label_task1"])
        rows.append(row)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)


def save_predictions_task3(logits, tweets, path):
    """One row per tweet: predicted techniques, all 7 probabilities and, if known, the true labels
    (tasks 2 and 3: two tweets have a task 2 label but no task 3 label)."""
    rows = []
    for t, probs in zip(tweets, torch.sigmoid(torch.as_tensor(logits, dtype=torch.float32)).tolist()):
        row = {"tweet_id": t["tweet_id"], "prediction": [n for n, p in zip(TASK3_LABELS, probs) if p >= 0.5],
               "probs": {n: round(p, 5) for n, p in zip(TASK3_LABELS, probs)}}
        if "label_task3" in t:
            row["label"], row["label_task2"] = t["label_task3"], t["label_task2"]
        rows.append(row)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)


def write_predictions(trainer, out_dir, dcfg, tokenizer, test=True, task=1):
    """val_predictions_<lang>.json and (test=True) test_predictions_<lang>.json in out_dir."""
    data_dir, max_length = dcfg.get("dir", "data"), dcfg["max_length"]
    splits = ["val", "test"] if test else ["val"]
    for lang in dcfg["eval_languages"]:
        for split in splits:
            ds, tweets = build_dataset(data_path(data_dir, split, lang), tokenizer, max_length, task=task)
            save = save_predictions if task == 1 else save_predictions_task3
            save(trainer.predict(ds).predictions, tweets, Path(out_dir) / f"{split}_predictions_{lang}.json")


def run_training(cfg, out_dir, keep_model=True):
    """Train one model as cfg describes and write its results to out_dir.

    Returns (val_metrics of the best epoch, log_history). Checkpoints are always deleted at the end.
    keep_model=False is for screening (src/finetune/study.py): no final model and no test
    predictions either, so that many runs fit on disk.
    """
    out_dir = Path(out_dir)
    task = cfg.get("task", 1)
    if task not in TASK_LABELS:
        raise ValueError(f"task must be one of {list(TASK_LABELS)}, got {task!r} (task 2 follows from a task 3 model)")
    set_seed(cfg["seed"])
    model_name = cfg["model"]["name"]
    dcfg = cfg["data"]
    data_dir = dcfg.get("dir", "data")
    max_length = dcfg["max_length"]
    tokenizer = load_tokenizer(model_name)

    train_files = [data_path(data_dir, "train", lang) for lang in dcfg["train_languages"]]
    train_ds, _ = build_dataset(train_files, tokenizer, max_length, dcfg.get("max_train_samples"), task)
    # A dict of datasets: Trainer reports eval_en_f1_macro, eval_es_f1_macro, ...
    val_ds = {
        lang: build_dataset(data_path(data_dir, "val", lang), tokenizer, max_length, dcfg.get("max_eval_samples"), task)[0]
        for lang in dcfg["eval_languages"]
    }
    print(f"Train: {len(train_ds)} tweets from {[str(f) for f in train_files]}")
    print("Val:", {lang: len(ds) for lang, ds in val_ds.items()})

    model = load_model(model_name, cfg["model"].get("attn_implementation", "sdpa"), cfg["model"].get("dropout"),
                       label_names=TASK_LABELS[task], init_from=cfg["model"].get("init_from"))

    # cfg["training"] maps directly onto TrainingArguments; these are the defaults
    targs = dict(cfg["training"])
    targs.setdefault("eval_strategy", "epoch")
    targs.setdefault("save_strategy", "epoch")
    targs.setdefault("load_best_model_at_end", True)
    targs.setdefault("metric_for_best_model", "f1_macro_mean")
    targs.setdefault("save_total_limit", 1)
    targs.setdefault("logging_steps", 20)
    targs.setdefault("report_to", "none")
    # Checkpoints are only needed to reload the best epoch at the end: without optimizer state they
    # are 1/3 the size, and they are deleted after training (the model is kept in final/)
    targs.setdefault("save_only_model", True)
    training_args = TrainingArguments(output_dir=str(out_dir), run_name=out_dir.name, seed=cfg["seed"], **targs)
    train_labels, smoothing = [ex["labels"] for ex in train_ds], targs.get("label_smoothing_factor", 0.0)
    if task == 1:
        loss_fn, loss_desc = make_loss_fn(cfg.get("loss"), train_labels, len(TASK_LABELS[task]), smoothing)
    else:
        loss_fn, loss_desc = make_multilabel_loss_fn(cfg.get("loss"), train_labels, smoothing)
    print(f"Loss: {loss_desc}")

    trainer = MultiLanguageTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=DataCollatorWithPadding(tokenizer),
        processing_class=tokenizer,
        compute_metrics=compute_metrics if task == 1 else compute_metrics_task3,
        loss_fn=loss_fn,
    )
    trainer.train()
    val_metrics = trainer.evaluate()

    if keep_model:
        # Validation predictions with probabilities (for ensembles: src/finetune/ensemble.py)
        write_predictions(trainer, out_dir, dcfg, tokenizer, test=dcfg.get("predict_test", False), task=task)

    if keep_model and cfg.get("save_model", True):
        trainer.save_model(str(out_dir / "final"))
    # Each checkpoint is ~1 GB; left behind they filled the home quota on MareNostrum 5
    for checkpoint in out_dir.glob("checkpoint-*"):
        shutil.rmtree(checkpoint)
    with open(out_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    with open(out_dir / "val_metrics.json", "w", encoding="utf-8") as f:
        json.dump(val_metrics, f, indent=2)
    # Metrics of every epoch (checkpoints are deleted, so this is the only full record)
    with open(out_dir / "log_history.json", "w", encoding="utf-8") as f:
        json.dump(trainer.state.log_history, f, indent=2)
    log_history = trainer.state.log_history

    # Free the GPU for the next run in the same process (study.py)
    del trainer, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return val_metrics, log_history


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()

    cfg = load_config(args.config, args.set)
    cfg.setdefault("seed", 42)
    out_dir = Path(cfg.get("output_root", "outputs")) / make_run_name(cfg)
    val_metrics, _ = run_training(cfg, out_dir)
    print(f"Done. Results in {out_dir}")
    print(json.dumps(val_metrics, indent=2))


if __name__ == "__main__":
    main()
