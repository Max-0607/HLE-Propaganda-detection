"""Run our trained classifiers on the original tweets, the rewrites and the neutral tweets.

src/rewrite/generate.py calls this. To judge existing rewrites again (e.g. with other judges):
    sbatch -A <account> -q <queue> launch.sh -m src.rewrite.judge outputs/rewrite-Qwen3-8B
Writes judged.json: per run and text set {tweet_id: probabilities}; one number for a task 1 model,
7 (one per technique) for a task 3 model.
"""
import argparse
import glob
from pathlib import Path

import torch
import yaml
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.data_io import load_json_file, save_json_file
from src.finetune.data import data_path


def text_sets(out_dir, dcfg):
    """{set name: {tweet_id: text}}. A tweet without a rewrite is left out of that mode's set."""
    sets = {"neutral": {}, "original": {}}
    for lang in dcfg["languages"]:
        neutral = [t for t in load_json_file(data_path(dcfg["dir"], dcfg["split"], lang)) if not t["label_task1"]]
        # 1000 per language is all of val and plenty of train
        sets["neutral"].update({str(t["tweet_id"]): t["text"] for t in neutral[:1000]})
    for path in sorted(Path(out_dir).glob("rewrites_*.json")):
        rows = load_json_file(path)
        sets["original"].update({str(r["tweet_id"]): r["text"] for r in rows})
        sets[path.stem.removeprefix("rewrites_")] = {str(r["tweet_id"]): r["rewrite"] for r in rows if r["rewrite"]}
    return sets


def predict(texts, model, tokenizer, max_length, batch_size=64):
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    probs = [None] * len(texts)
    for start in range(0, len(order), batch_size):
        ids = order[start:start + batch_size]
        batch = tokenizer([texts[i] for i in ids], truncation=True, max_length=max_length, padding=True,
                          return_tensors="pt").to(model.device)
        with torch.no_grad(), torch.autocast(model.device.type, dtype=torch.bfloat16, enabled=model.device.type == "cuda"):
            logits = model(**batch).logits.float()
        out = logits.softmax(-1)[:, 1] if logits.shape[1] == 2 else logits.sigmoid()
        for i, p in zip(ids, out.tolist()):
            probs[i] = p
    return probs


def judge(out_dir, cfg):
    sets = text_sets(out_dir, cfg["data"])
    runs = [Path(r) for pattern in cfg["judges"] for r in sorted(glob.glob(pattern)) if (Path(r) / "final").is_dir()]
    if not runs:
        raise FileNotFoundError(f"judges: no final/ model matches {cfg['judges']}")
    judged = {}
    for run in runs:
        print(f"judge {run}")
        run_cfg = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
        tokenizer = AutoTokenizer.from_pretrained(run / "final")
        model = AutoModelForSequenceClassification.from_pretrained(run / "final").float()
        model = model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
        judged[run.as_posix()] = {
            name: dict(zip(texts, predict(list(texts.values()), model, tokenizer, run_cfg["data"]["max_length"])))
            for name, texts in sets.items()}
        del model
    # A dict, so not through load_json_file (made for lists of tweets)
    save_json_file(judged, Path(out_dir) / "judged.json")
    print(f"Wrote {Path(out_dir) / 'judged.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", help="outputs/rewrite-<model>")
    parser.add_argument("--judges", nargs="+", help="run folders or patterns instead of those in the run's config")
    args = parser.parse_args()
    cfg = yaml.safe_load((Path(args.run) / "config.yaml").read_text(encoding="utf-8"))
    if args.judges:
        cfg["judges"] = args.judges
    judge(args.run, cfg)


if __name__ == "__main__":
    main()
