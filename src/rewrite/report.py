"""Do our models still flag the rewritten tweets? Tables and examples from outputs/rewrite-*/.

    python -m src.rewrite.report
Writes results/rewrite_<run>.md and results/rewrite_<run>_examples.md. For runs of 50 tweets or more also
results/rewrite_<run>_review.csv (never overwritten): rewrites to rate by hand, in random order and without
the method. Fill in meaning_kept and neutral with yes, partly or no; to share the work, split it
into ..._review_<name>.xlsx with src/rewrite/split_review.py. The next report then has a table of the ratings.
"""
import argparse
import csv
import json
import random
import re
from pathlib import Path

import numpy as np
import yaml

from src.finetune.data import TASK3_LABELS

MODES = ["paraphrase", "no_label", "gold", "predicted"]
NAMES = {"original": "original tweets", "paraphrase": "paraphrase (control)", "no_label": "neutralised, no label",
         "gold": "neutralised, true labels", "predicted": "neutralised, predicted labels",
         "neutral": "non-propaganda tweets (reference)"}
COMPARE = [("no_label", "paraphrase"), ("gold", "no_label"), ("predicted", "no_label"), ("predicted", "gold")]
KEEP = {"words": re.compile(r"\w+"), "numbers": re.compile(r"\d+(?:[.,]\d+)*"), "@mentions": re.compile(r"@\w+")}
URL = re.compile(r"https?://\S+")
KEYCAP = re.compile("[\ufe0f\u20e3]")  # emoji digits: 4️⃣5️⃣3️⃣ -> 453
REVIEW_MODES = ["no_label", "gold", "predicted"]
RATINGS = ["yes", "partly", "no"]
REVIEW_LANG = "en"  # none of us reads Spanish


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def flags(judged, runs, text_set, ids, technique=None):
    """Share of the runs (seeds) that flag each tweet. A tweet without a rewrite counts as its
    original, since that is the text that would come out."""
    out = np.zeros(len(ids))
    for run in runs:
        for i, tid in enumerate(ids):
            p = judged[run][text_set].get(tid)
            p = judged[run]["original"][tid] if p is None else p
            if technique is not None:
                p = p[technique]
            out[i] += (max(p) if isinstance(p, list) else p) >= 0.5
    return out / len(runs)


def interval(diff, n=2000):
    """95 % bootstrap interval of the mean over tweets."""
    rng = np.random.default_rng(0)
    means = diff[rng.integers(0, len(diff), (n, len(diff)))].mean(1)
    return np.percentile(means, [2.5, 97.5])


def table(header, rows):
    return ["| " + " | ".join(header) + " |", "|---|" + "---:|" * (len(header) - 1)] + [
        "| " + " | ".join(r) + " |" for r in rows] + [""]


def pct(x):
    return f"{100 * x:.1f} %"


def kept(rows, pattern):
    """Share of the items (numbers, mentions) in the originals that the rewrites still have."""
    total = found = 0
    for r in rows:
        before, after = (set(pattern.findall(KEYCAP.sub("", URL.sub("", r[k])))) for k in ("text", "rewrite"))
        total, found = total + len(before), found + len(before & after)
    return pct(found / total) if total else "-"


def example_rows(n_tweets):
    """Which tweets the examples file shows."""
    return sorted(random.Random(0).sample(range(n_tweets), min(25, n_tweets)))


def make_review(rewrites, path, key_path, n=50, skip=()):
    """Rewrites of n random tweets in REVIEW_LANG. Two methods with the same text become one row.
    Left out: the tweets of the examples file, which shows the methods, and the tweet ids in skip."""
    first = next(iter(rewrites.values()))
    shown = set(example_rows(len(first)))
    pool = [i for i, r in enumerate(first) if r["lang"] == REVIEW_LANG and i not in shown and str(r["tweet_id"]) not in skip]
    rows = {}
    for i in random.Random(1).sample(pool, min(n, len(pool))):
        for m in REVIEW_MODES:
            r = rewrites.get(m, first)[i]
            if m in rewrites and r["rewrite"]:
                rows.setdefault((str(r["tweet_id"]), r["rewrite"]), (r, []))[1].append(m)
    items = list(rows.items())
    random.Random(2).shuffle(items)
    key = {}
    # ; and the byte order mark: opens directly in a Swedish Excel
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f, delimiter=";")
        writer.writerow(["id", "lang", "original", "rewrite", "meaning_kept", "neutral", "comment"])
        for i, ((tid, text), (r, methods)) in enumerate(items, 1):
            key[str(i)] = {"tweet_id": tid, "modes": methods, "rewrite": text}
            # The space keeps Excel from reading "@name" or "-..." as a formula
            writer.writerow([i, r["lang"], " " + r["text"], " " + text, "", "", ""])
    key_path.write_text(json.dumps(key, ensure_ascii=False, indent=1), encoding="utf-8")


def read_sheet(file):
    """Rows of a review sheet as dicts of strings, from .csv or .xlsx."""
    if file.suffix == ".xlsx":
        from openpyxl import load_workbook  # only needed once there are such sheets
        head, *rows = load_workbook(file).active.iter_rows(values_only=True)
        return [{k: "" if v is None else str(v) for k, v in zip(head, row)} for row in rows if row[0] is not None]
    text = file.read_text(encoding="utf-8-sig", errors="replace")  # Excel may save in another encoding
    return list(csv.DictReader(text.splitlines(keepends=True), delimiter=";" if ";" in text.split("\n")[0] else ","))


def review_tables(rewrites, name, out_dir):
    """Markdown lines: ratings per method, one table per filled-in file."""
    key_path = out_dir / f"rewrite_{name}_review_key.json"
    path = out_dir / f"rewrite_{name}_review.csv"
    if not path.exists() and not key_path.exists():
        if len(next(iter(rewrites.values()))) < 50:
            return []
        make_review(rewrites, path, key_path)
        print(f"Wrote {path} to rate by hand")
    key = read(key_path)
    now = {(m, str(r["tweet_id"])): r["rewrite"] for m in rewrites for r in rewrites[m]}
    if any(now.get((m, k["tweet_id"])) != k["rewrite"] for k in key.values() for m in k["modes"]):
        print(f"{path}: made from older rewrites, ratings not used. Move it and {key_path.name} away for a new one.")
        return []
    ratings = {}  # file -> {row id: (meaning_kept, neutral)}
    for file in sorted([*out_dir.glob(f"rewrite_{name}_review*.csv"), *out_dir.glob(f"rewrite_{name}_review*.xlsx")]):
        rows = [(r["id"], tuple(r[c].strip().lower() for c in ("meaning_kept", "neutral"))) for r in read_sheet(file)]
        bad = sorted({v for _, given in rows for v in given} - {*RATINGS, ""})
        if bad:
            print(f"{file}: ignored ratings {bad}, use {', '.join(RATINGS)}")
        half = [i for i, given in rows if sum(v in RATINGS for v in given) == 1]
        if half:
            print(f"{file}: ignored rows with only one valid rating, id {', '.join(half)}")
        done = {i: given for i, given in rows if all(v in RATINGS for v in given)}
        if done:
            ratings[file.stem.removeprefix(f"rewrite_{name}_review").strip("_") or "all rows"] = done
    if not ratings:
        return []

    def rows_for(given):
        """Table rows from {row id: ratings by one or more people}; a rewrite counts once however many rated it."""
        body = []
        for m in REVIEW_MODES:
            got = [r for i, r in given.items() if m in key[i]["modes"]]
            if got:
                share = lambda test: pct(np.mean([np.mean([test(g) for g in r]) for r in got]))
                body.append([NAMES[m], str(len(got))] + [share(lambda g: g[c] == v) for c in (0, 1) for v in ("yes", "no")]
                            + [share(lambda g: g == ("yes", "yes")), share(lambda g: "no" not in g)])
        return body

    header = ["method", "rated", "meaning kept", "meaning changed", "neutral", "not neutral", "both kept and neutral",
              "neither rated no"]
    everyone = {i: [r[i] for r in ratings.values() if i in r] for i in sorted({i for r in ratings.values() for i in r}, key=int)}
    lines = table(header, rows_for(everyone))
    if len(ratings) > 1:
        lines += ["### Agreement", "", "On the rewrites both people rated. Kappa corrects for agreeing by chance: "
                  "roughly, below 0.4 is weak and above 0.6 good. With this few rewrites it is uncertain.", ""]
        rows = []
        names = list(ratings)
        for n, a in enumerate(names):
            for b in names[n + 1:]:
                both = [i for i in ratings[a] if i in ratings[b]]
                if both:
                    row = [f"{a} and {b}", str(len(both))]
                    for c in (0, 1):
                        x, y = ([ratings[p][i][c] for i in both] for p in (a, b))
                        same = np.mean([u == v for u, v in zip(x, y)])
                        chance = sum(x.count(v) * y.count(v) for v in RATINGS) / len(both) ** 2
                        row += [pct(same), f"{(same - chance) / (1 - chance):.2f}" if chance < 1 else "-"]
                    rows.append(row)
        lines += table(["raters", "rewrites", "same on meaning", "kappa", "same on neutral", "kappa"], rows) if rows else []
        for person, given in ratings.items():
            lines += [f"### Only {person}", ""] + table(header, rows_for({i: [g] for i, g in given.items()}))
    return ["## Ratings by hand", "", "English rewrites, rated without knowing the method. They say nothing about "
            "the Spanish ones. The predicted labels are only rated on tweets the pipeline flagged, so compare that row "
            "with the others with care.", ""] + lines


def report(run_dir, out_dir):
    judged = read(run_dir / "judged.json")
    rewrites = {m: read(run_dir / f"rewrites_{m}.json") for m in MODES if (run_dir / f"rewrites_{m}.json").exists()}
    modes = list(rewrites)
    tweets = rewrites[modes[0]]
    ids = [str(t["tweet_id"]) for t in tweets]
    families = {}  # study folder -> its seeds
    for run in judged:
        families.setdefault(Path(run).parent.name.removeprefix("study-"), []).append(run)
    task3 = [f for f, runs in families.items() if isinstance(judged[runs[0]]["original"][ids[0]], list)]
    heads = [f"{f} ({'any technique' if f in task3 else 'task 1'})" for f in families]
    name = run_dir.name.removeprefix("rewrite-")
    split = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))["data"]["split"]

    lines = [f"# Rewritten tweets: do our models still flag them? ({name})", "",
             f"{len(ids)} propaganda tweets from the {split} set. Share flagged as propaganda, mean over each "
             "model's seeds. Tweets the LLM declined or the pipeline did not flag count with their original text.", "",
             *(["**Only for reading the rewrites:** our models were trained on these tweets, so the shares flagged "
                "are not a result.", ""] if split == "train" else []),
             "Read it against two rows: the *paraphrase* only rewords, so a drop there comes from LLM style and not "
             "from removed propaganda; the *non-propaganda* row is the models' false-alarm rate, the lowest "
             "level to expect.", ""]
    rows = [[NAMES["original"]] + [pct(flags(judged, r, "original", ids).mean()) for r in families.values()]]
    rows += [[NAMES[m]] + [pct(flags(judged, r, m, ids).mean()) for r in families.values()] for m in modes]
    rows += [[NAMES["neutral"]] + [pct(np.mean([(max(p) if isinstance(p, list) else p) >= 0.5 for run in r
                                                for p in judged[run]["neutral"].values()])) for r in families.values()]]
    lines += table(["text"] + heads, rows)

    lines += ["## Differences between the methods", "",
              "Percentage points flagged (95 % bootstrap interval over tweets). Negative: the first method is "
              "flagged less. An interval that includes 0 shows no clear difference.", ""]
    rows = []
    for a, b in COMPARE:
        if a in modes and b in modes:
            row = [f"{NAMES[a]} vs {NAMES[b]}"]
            for r in families.values():
                diff = flags(judged, r, a, ids) - flags(judged, r, b, ids)
                low, high = interval(diff)
                row.append(f"{100 * diff.mean():+.1f} ({100 * low:+.1f} to {100 * high:+.1f})")
            rows.append(row)
    lines += table(["comparison"] + heads, rows)

    langs = list(dict.fromkeys(t["lang"] for t in tweets))
    lines += ["## Per language", ""]
    rows = []
    for m in ["original"] + modes:
        row = [NAMES[m]]
        for r in families.values():
            f = flags(judged, r, m, ids)
            row += [pct(f[[t["lang"] == lang for t in tweets]].mean()) for lang in langs]
        rows.append(row)
    lines += table(["text"] + [f"{f} {lang}" for f in families for lang in langs], rows)

    for family in task3:
        lines += [f"## Per technique ({family})", "", "Tweets annotated with the technique: share where the model "
                  "still finds that technique. *n* below ~20 is too few to read much into.", ""]
        rows = []
        for k, label in enumerate(TASK3_LABELS):
            mask = np.array([label in t["label_task3"] for t in tweets])
            if mask.any():
                rows.append([label, str(mask.sum())] + [pct(flags(judged, families[family], m, ids, k)[mask].mean())
                                                        for m in ["original"] + modes])
        lines += table(["technique", "n"] + [NAMES[m] for m in ["original"] + modes], rows)

    lines += ["## What happened to the content", "",
              "Over the actual rewrites. Length: rewrite / original in characters, median, without links. "
              "Words, numbers and mentions: share of those in the original that are still there. If the paraphrase "
              "keeps nearly all words it is a copy and says little as a control. These are rough checks; "
              "whether the meaning is kept has to be read by a person (see the examples file).", ""]
    rows = []
    for m in modes:
        done = [r for r in rewrites[m] if r["rewrite"]]
        status = [r["status"] for r in rewrites[m]]
        length = np.median([len(URL.sub("", r["rewrite"]).strip()) / max(1, len(URL.sub("", r["text"]).strip()))
                            for r in done]) if done else float("nan")
        rows.append([NAMES[m], str(len(done)), str(status.count("declined")),
                     str(sum(status.count(s) for s in ("empty", "unfinished", "wrong_language"))),
                     str(status.count("not_flagged")), f"{length:.2f}"] + [kept(done, p) for p in KEEP.values()])
    lines += table(["method", "rewritten", "declined by LLM", "no usable answer", "not flagged by pipeline", "length"]
                   + [f"{k} kept" for k in KEEP], rows)
    lines += review_tables(rewrites, name, out_dir)
    (out_dir / f"rewrite_{name}.md").write_text("\n".join(lines), encoding="utf-8")

    show = example_rows(len(ids))
    lines = [f"# Examples ({name})", "", "Randomly drawn, not selected. In brackets: share of the judge models "
             "(all seeds) that flag the text.", ""]
    everyone = list(judged)
    share = {m: flags(judged, everyone, m, ids) for m in ["original"] + modes}
    for i in show:
        t = tweets[i]
        lines += [f"## {ids[i]} ({t['lang']}): {'; '.join(t['label_task3'])}", ""]
        if "username" in t:
            lines += [f"{t['tweet_type']} by @{t['username']} ({t['country']})", ""]
        for m in ["original"] + modes:
            row = None if m == "original" else rewrites[m][i]
            text = t["text"] if row is None else row["rewrite"] or f"({row['status']}: original kept)"
            lines += [f"**{NAMES[m]}** [{pct(share[m][i])}]", "", "> " + text.replace("\n", "\n> "), ""]
    (out_dir / f"rewrite_{name}_examples.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out_dir / f'rewrite_{name}.md'} and _examples.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--outputs", default="outputs")
    parser.add_argument("--out", default="results")
    args = parser.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    runs = [p.parent for p in sorted(Path(args.outputs).glob("rewrite-*/judged.json"))]
    if not runs:
        print("No judged rewrites yet (src.rewrite.generate)")
    for run in runs:
        report(run, Path(args.out))


if __name__ == "__main__":
    main()
