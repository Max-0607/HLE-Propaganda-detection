"""Fine-tune an encoder (mmBERT / MrBERT) for DIPROMATS task 1 (propaganda yes/no).

Run from the repo root:
    python -m src.finetune.train --config configs/smoke_test.yaml
    python -m src.finetune.train --config configs/task1.yaml --set model.name=BSC-LT/MrBERT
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

from src.finetune.data import build_dataset
from src.finetune.metrics import compute_metrics
from src.finetune.model import load_model, load_tokenizer


def load_config(path, overrides):
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for override in overrides:
        key, value = override.split("=", 1)
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = yaml.safe_load(value)  # "1e-4" -> float, "true" -> bool, ...
    return cfg


def make_run_name(cfg):
    if cfg.get("run_name"):
        return cfg["run_name"]
    model_short = cfg["model"]["name"].split("/")[-1]
    job_id = os.environ.get("SLURM_JOB_ID", "local")
    return f"task1-{model_short}-seed{cfg['seed']}-{job_id}"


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
    tokenizer = load_tokenizer(model_name)
    train_ds, _ = build_dataset(dcfg["train"], tokenizer, dcfg["max_length"], dcfg.get("max_train_samples"))
    val_ds, _ = build_dataset(dcfg["val"], tokenizer, dcfg["max_length"], dcfg.get("max_eval_samples"))
    model = load_model(model_name, cfg["model"].get("attn_implementation", "sdpa"))

    # cfg["training"] maps directly onto TrainingArguments; these are the defaults
    targs = dict(cfg["training"])
    targs.setdefault("eval_strategy", "epoch")
    targs.setdefault("save_strategy", "epoch")
    targs.setdefault("load_best_model_at_end", True)
    targs.setdefault("metric_for_best_model", "f1_macro")
    targs.setdefault("save_total_limit", 1)
    targs.setdefault("logging_steps", 20)
    targs.setdefault("report_to", "none")
    training_args = TrainingArguments(output_dir=str(out_dir), run_name=run_name, seed=cfg["seed"], **targs)

    trainer = Trainer(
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

    if dcfg.get("test"):
        test_ds, test_tweets = build_dataset(dcfg["test"], tokenizer, dcfg["max_length"])
        preds = trainer.predict(test_ds).predictions.argmax(axis=-1)
        rows = [{"tweet_id": t["tweet_id"], "prediction": bool(p)} for t, p in zip(test_tweets, preds)]
        with open(out_dir / "test_predictions.json", "w", encoding="utf-8") as f:
            json.dump(rows, f, ensure_ascii=False, indent=2)

    trainer.save_model(str(out_dir / "final"))
    with open(out_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    with open(out_dir / "val_metrics.json", "w", encoding="utf-8") as f:
        json.dump(val_metrics, f, indent=2)
    print(f"Done. Results in {out_dir}")
    print(json.dumps(val_metrics, indent=2))


if __name__ == "__main__":
    main()
