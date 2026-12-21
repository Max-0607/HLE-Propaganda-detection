"""Rewrite the propaganda tweets of the validation set with an LLM, then run our classifiers on them.

    sbatch -A <account> -q <queue> launch.sh -m src.rewrite.generate --config configs/rewrite.yaml

Writes outputs/rewrite-<model>-<tag>/rewrites_<mode>.json (modes: see configs/rewrite.yaml) and, through
src/rewrite/judge.py, judged.json. src/rewrite/report.py turns them into tables.
Links are taken out before the LLM sees the tweet (it would garble them) and put back at the end.
"""
import argparse
import gc
import glob
import html
import json
import re
from pathlib import Path

import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from src.data_io import load_json_file, save_json_file
from src.finetune.data import TASK3_LABELS, data_path
from src.finetune.model import resolve_model_path
from src.finetune.train import load_config
from src.rewrite.judge import judge
from src.rewrite.prompts import DECLINE, build_messages, describe_sender

URL = re.compile(r"https?://\S+")
TRIES = 3  # with thinking on: answers that are unusable or in the wrong language are drawn again
COMMON = {"en": set("the of and to in is that for with on are was by from this has have be we our its it as at an".split()),
          "es": set("el la los las de del y en que es por con para una un se su al lo como más ha han nuestra nuestro".split())}


def run_folder(cfg):
    n = cfg["data"].get("max_samples")
    split = cfg["data"]["split"]
    parts = ["rewrite", cfg["model"]["name"].split("/")[-1], cfg.get("tag"), split if split != "val" else None,
             f"n{n}" if n else None]
    return Path(cfg["output_root"]) / "-".join(p for p in parts if p)


def load_propaganda(dcfg):
    """Tweets with at least one technique."""
    tweets = []
    for lang in dcfg["languages"]:
        rows = [t for t in load_json_file(data_path(dcfg["dir"], dcfg["split"], lang)) if t["label_task3"]]
        tweets += [{"lang": lang, **{k: t[k] for k in ("tweet_id", "username", "country", "tweet_type", "text", "label_task3")}}
                   for t in rows[:dcfg.get("max_samples")]]
    return tweets


def predicted_labels(pattern, split, languages):
    """{tweet_id: techniques}: mean probability over the runs >= 0.5."""
    runs = sorted(glob.glob(pattern))
    if not runs:
        raise FileNotFoundError(f"predicted_from: no runs match {pattern}")
    labels = {}
    for lang in languages:
        files = [json.loads((Path(r) / f"{split}_predictions_{lang}.json").read_text(encoding="utf-8")) for r in runs]
        for rows in zip(*files):
            assert len({r["tweet_id"] for r in rows}) == 1, "runs list the tweets in different order"
            labels[rows[0]["tweet_id"]] = [n for n in TASK3_LABELS
                                           if sum(r["probs"][n] for r in rows) / len(rows) >= 0.5]
    return labels


def split_links(text):
    """(text without links and HTML codes such as &amp;, links)"""
    body = re.sub(r"[ \t]{2,}", " ", URL.sub("", text))
    return html.unescape(body).strip(), URL.findall(text)


def split_thoughts(answer):
    """(reasoning, answer). The answer is None if the tokens ran out during the reasoning."""
    thoughts, end, rest = answer.rpartition("</think>")
    if end:
        return thoughts.replace("<think>", "").strip(), rest.strip()
    return (answer.replace("<think>", "").strip(), None) if "<think>" in answer else ("", answer.strip())


def clean(answer, links):
    """(status, tweet): the LLM's answer in the same form as the data set's tweets."""
    if answer is None:
        return "unfinished", None
    answer = re.sub(r"^(rewritten tweet|tweet)\s*:\s*", "", answer, flags=re.I).strip()
    if len(answer) > 1 and answer[0] + answer[-1] in ('""', "“”", "«»"):
        answer = answer[1:-1].strip()
    if DECLINE in answer:
        return "declined", None
    if not answer:
        return "empty", None
    return "rewritten", " ".join([html.escape(URL.sub("", answer).strip(), quote=False)] + links)


def other_language(text, lang):
    """True if the text clearly has more common words of the other language."""
    words = re.findall(r"[^\W\d_]+", re.sub(r"[@#]\w+", "", URL.sub("", text)).lower())
    counts = {k: sum(w in common for w in words) for k, common in COMMON.items()}
    other = max(n for k, n in counts.items() if k != lang)
    return other >= 3 and other > 2 * counts[lang]


def generate(prompts, model, tokenizer, batch_size, max_new_tokens, sample):
    """Answers in the order of the prompts. sample: draw tokens with the model's own temperature etc.
    (generation_config.json); otherwise greedy, so the same prompt gives the same answer."""
    how = {"do_sample": True} if sample else {"do_sample": False, "temperature": None, "top_p": None, "top_k": None}
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))  # similar lengths together
    answers = [None] * len(prompts)
    for start in range(0, len(order), batch_size):
        ids = order[start:start + batch_size]
        batch = tokenizer([prompts[i] for i in ids], return_tensors="pt", padding=True,
                          add_special_tokens=False).to(model.device)
        with torch.no_grad():
            out = model.generate(**batch, **how, max_new_tokens=max_new_tokens, pad_token_id=tokenizer.pad_token_id)
        for i, text in zip(ids, tokenizer.batch_decode(out[:, batch["input_ids"].shape[1]:], skip_special_tokens=True)):
            answers[i] = text
        print(f"  {min(start + batch_size, len(order))}/{len(order)}", flush=True)
    return answers


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/rewrite.yaml")
    parser.add_argument("--set", nargs="*", action="extend", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()
    cfg = load_config(args.config, args.set)
    dcfg, mcfg = cfg["data"], cfg["model"]
    thinking = bool(mcfg.get("thinking"))
    if dcfg["split"] != "val" and "predicted" in cfg["modes"]:
        print(f"No 'predicted' on {dcfg['split']}: our models' predictions are only saved for val")
        cfg["modes"] = [m for m in cfg["modes"] if m != "predicted"]

    # Everything that can be missing is checked before the LLM is loaded
    tweets = load_propaganda(dcfg)
    predicted = predicted_labels(cfg["predicted_from"], dcfg["split"], dcfg["languages"]) if "predicted" in cfg["modes"] else {}
    for pattern in cfg["judges"]:
        if not glob.glob(f"{pattern}/final/config.json"):
            raise FileNotFoundError(f"judges: no final/ model matches {pattern}")
    out_dir = run_folder(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in [*out_dir.glob("rewrites_*.json"), out_dir / "judged.json"]:
        old.unlink(missing_ok=True)  # never mix rewrites of two settings
    (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    path = resolve_model_path(mcfg["name"])
    print(f"{len(tweets)} tweets, LLM from {path}")
    tokenizer = AutoTokenizer.from_pretrained(path, padding_side="left")
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    gpu = torch.cuda.is_available()
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16 if gpu else torch.float32)
    model = model.to("cuda" if gpu else "cpu").eval()

    for mode in cfg["modes"]:
        print(f"{mode}:")
        rows, prompts = [], []
        for t in tweets:
            told = {"gold": t["label_task3"], "predicted": predicted.get(t["tweet_id"], [])}.get(mode, [])
            row = {**t, "labels_in_prompt": told, "status": "not_flagged", "rewrite": None}
            rows.append(row)
            if mode == "predicted" and not told:
                continue  # the pipeline saw no propaganda
            body, row["links"] = split_links(t["text"])
            # enable_thinking: for Qwen3; other chat templates ignore it
            prompts.append((row, tokenizer.apply_chat_template(
                build_messages(body, t["lang"], mode, describe_sender(t), told, thinking), tokenize=False,
                add_generation_prompt=True, enable_thinking=thinking)))
        set_seed(cfg["seed"])  # per mode, so each gives the same result whichever modes are run
        todo = prompts
        for attempt in range(1, (TRIES if thinking else 1) + 1):  # greedy would give the same answer again
            answers = generate([p for _, p in todo], model, tokenizer, mcfg["batch_size"], mcfg["max_new_tokens"], thinking)
            for (row, _), answer in zip(todo, answers):
                row["thoughts"], answer = split_thoughts(answer)
                row["status"], row["rewrite"] = clean(answer, row["links"])
                row["tries"] = attempt
                if row["rewrite"] and other_language(row["rewrite"], row["lang"]):
                    row["status"], row["rewrite"] = "wrong_language", None
            todo = [(row, p) for row, p in todo if row["status"] not in ("rewritten", "declined")]
            if not todo:
                break
            print(f"  {len(todo)} without a usable answer after try {attempt}")
        for row, _ in prompts:
            del row["links"]
        save_json_file(rows, out_dir / f"rewrites_{mode}.json")

    del model
    gc.collect()
    if gpu:
        torch.cuda.empty_cache()
    judge(out_dir, cfg)


if __name__ == "__main__":
    main()
