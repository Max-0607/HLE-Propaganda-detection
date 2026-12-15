"""Run trained models (the final/ folder of a run) on the validation and test sets again.

For runs from before train.py saved validation predictions with probabilities, which
src/finetune/ensemble.py needs. Writes val_predictions_<lang>.json and test_predictions_<lang>.json
(now with prob_propaganda) into each run folder; runs that already have them are skipped.

On MareNostrum 5 (a few minutes for all six final runs of the two studies):
    sbatch -A <account> -q <queue> launch.sh -m src.finetune.predict outputs/study-*/final_seed*
"""
import argparse
import tempfile
from pathlib import Path

import torch
import yaml
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding, Trainer, TrainingArguments

from src.finetune.train import write_predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", help="run folders, each with config.yaml and final/")
    parser.add_argument("--force", action="store_true", help="predict again even if the files exist")
    args = parser.parse_args()

    for run in map(Path, args.runs):
        if not (run / "final").is_dir():
            print(f"{run}: no final/ model, skipped")
            continue
        cfg = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
        langs = cfg["data"]["eval_languages"]
        if all((run / f"val_predictions_{lang}.json").exists() for lang in langs) and not args.force:
            print(f"{run}: already has predictions, skipped")
            continue
        print(f"{run}: predicting")
        tokenizer = AutoTokenizer.from_pretrained(run / "final")
        model = AutoModelForSequenceClassification.from_pretrained(run / "final")
        with tempfile.TemporaryDirectory() as tmp:
            targs = TrainingArguments(output_dir=tmp, report_to="none", bf16=torch.cuda.is_available(),
                                      per_device_eval_batch_size=cfg["training"].get("per_device_eval_batch_size", 64))
            trainer = Trainer(model=model, args=targs, data_collator=DataCollatorWithPadding(tokenizer),
                              processing_class=tokenizer)
            write_predictions(trainer, run, cfg["data"], tokenizer, test=True, task=cfg.get("task", 1))
        del trainer, model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
