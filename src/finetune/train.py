"""Fine-tune an encoder (mmBERT / MrBERT) for DIPROMATS task 1 (propaganda yes/no).

Trains on the languages in data.train_languages (merged into one training set) and evaluates
each language in data.eval_languages separately. The best epoch is the one with the highest
mean macro-F1 over the evaluation languages, so each language counts equally.

Run from the repo root:
    python -m src.finetune.train --config configs/smoke_test.yaml
    python -m src.finetune.train --config configs/task1.yaml --set model.name=BSC-LT/MrBERT
    python -m src.finetune.train --config configs/task1.yaml --set "data.train_languages=[es]"
On MareNostrum 5, submit through launch.sh or cluster/submit_all.sh.
Override any config value from the command line:
    ... --set training.learning_rate=5e-5 --set seed=1
"""
import argparse
import json
import os
from pathlib import Path

import yaml
from transformers import DataCollatorWithPadding, Trainer, TrainingArguments, set_seed

from src.finetune.data import build_dataset, data_path
from src.finetune.metrics import compute_metrics
from src.finetune.model import load_model, load_tokenizer


class MultiLanguageTrainer(Trainer):
    """Adds eval_f1_macro_mean, the mean macro-F1 over the evaluation languages."""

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
    return f"task1-{model_short}-{langs}-seed{cfg['seed']}-{job_id}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()

    cfg = load_config(args.config, args.set)
    cfg.setdefault("seed", 42)
    set_seed(cfg["seed"])
    run_name = make_run_name(cfg)
    out_dir = Path(cfg.get("output_root", "outputs")) / run_name

    model_name = cfg["model"]["name"]
    dcfg = cfg["data"]
    data_dir = dcfg.get("dir", "data")
    max_length = dcfg["max_length"]
    tokenizer = load_tokenizer(model_name)

    train_files = [data_path(data_dir, "train", lang) for lang in dcfg["train_languages"]]
    train_ds, _ = build_dataset(train_files, tokenizer, max_length, dcfg.get("max_train_samples"))
    # A dict of datasets: Trainer reports eval_en_f1_macro, eval_es_f1_macro, ...
    val_ds = {
        lang: build_dataset(data_path(data_dir, "val", lang), tokenizer, max_length, dcfg.get("max_eval_samples"))[0]
        for lang in dcfg["eval_languages"]
    }
    print(f"Train: {len(train_ds)} tweets from {[str(f) for f in train_files]}")
    print("Val:", {lang: len(ds) for lang, ds in val_ds.items()})

    model = load_model(model_name, cfg["model"].get("attn_implementation", "sdpa"))

    # cfg["training"] maps directly onto TrainingArguments; these are the defaults
    targs = dict(cfg["training"])
    targs.setdefault("eval_strategy", "epoch")
    targs.setdefault("save_strategy", "epoch")
    targs.setdefault("load_best_model_at_end", True)
    targs.setdefault("metric_for_best_model", "f1_macro_mean")
    targs.setdefault("save_total_limit", 1)
    targs.setdefault("logging_steps", 20)
    targs.setdefault("report_to", "none")
    training_args = TrainingArguments(output_dir=str(out_dir), run_name=run_name, seed=cfg["seed"], **targs)

    trainer = MultiLanguageTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=DataCollatorWithPadding(tokenizer),
        processing_class=tokenizer,
        compute_metrics=compute_metrics,
    )
    trainer.train()
    val_metrics = trainer.evaluate()

    if dcfg.get("predict_test", False):
        for lang in dcfg["eval_languages"]:
            test_ds, test_tweets = build_dataset(data_path(data_dir, "test", lang), tokenizer, max_length)
            preds = trainer.predict(test_ds).predictions.argmax(axis=-1)
            rows = [{"tweet_id": t["tweet_id"], "prediction": bool(p)} for t, p in zip(test_tweets, preds)]
            with open(out_dir / f"test_predictions_{lang}.json", "w", encoding="utf-8") as f:
                json.dump(rows, f, ensure_ascii=False, indent=2)

    trainer.save_model(str(out_dir / "final"))
    with open(out_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    with open(out_dir / "val_metrics.json", "w", encoding="utf-8") as f:
        json.dump(val_metrics, f, indent=2)
    # Metrics of every epoch (checkpoints are deleted, so this is the only full record)
    with open(out_dir / "log_history.json", "w", encoding="utf-8") as f:
        json.dump(trainer.state.log_history, f, indent=2)
    print(f"Done. Results in {out_dir}")
    print(json.dumps(val_metrics, indent=2))


if __name__ == "__main__":
    main()
