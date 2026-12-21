"""Split a review sheet between several people: some tweets are rated by everyone, the rest are shared out.

    python -m src.rewrite.split_review results/rewrite_Qwen3-8B-v4_review.csv ebba max --shared 14
Writes ..._review_<name>.xlsx per person, never over an existing file. The tweets everyone rates come first
(part = all). Links are left out: they are the same in both texts. A person gets every rewrite of a tweet, so the methods are compared by the same eyes.
"""
import argparse
import csv
import html
import json
import math
import random
import re
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.worksheet.datavalidation import DataValidation

from src.rewrite.report import RATINGS

WIDTHS = {"id": 5, "part": 5, "original": 45, "rewrite": 45, "meaning_kept": 14, "neutral": 10, "comment": 20}


def readable(text):
    text = html.unescape(re.sub(r"https?://\S+", "", text))
    return re.sub(r"\n\s*\n+", "\n", text).strip()


def write_sheet(rows, file):
    """Narrow columns with wrapped text and a drop-down list for the ratings."""
    book = Workbook()
    sheet = book.active
    sheet.title = "review"
    sheet.append(list(WIDTHS))
    line = Side(style="thin", color="BFBFBF")
    for r in rows:
        sheet.append([int(r["id"]), r["part"], None, None, r["meaning_kept"] or None, r["neutral"] or None, r["comment"] or None])
        n = sheet.max_row
        height = 1
        for column, name in ((3, "original"), (4, "rewrite")):
            cell = sheet.cell(n, column, readable(r[name]))
            cell.data_type = "s"  # never a formula, whatever the tweet starts with
            # Room for ~42 characters per line; one spare line because words wrap
            height = max(height, 1 + sum(max(1, math.ceil(len(part) / 42)) for part in cell.value.split("\n")))
        sheet.row_dimensions[n].height = 15 * height
    for row in sheet.iter_rows():
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
            cell.border = Border(bottom=line)
    for column, (name, width) in zip("ABCDEFG", WIDTHS.items()):
        sheet.column_dimensions[column].width = width
        sheet[f"{column}1"].font = Font(bold=True)
        if name in ("meaning_kept", "neutral"):
            choice = DataValidation(type="list", formula1=f'"{",".join(RATINGS)}"', allow_blank=True, showErrorMessage=True,
                                    errorTitle="Rating", error=f"Use {', '.join(RATINGS)}")
            choice.add(f"{column}2:{column}{sheet.max_row}")
            sheet.add_data_validation(choice)
            for n in range(2, sheet.max_row + 1):
                sheet[f"{column}{n}"].fill = PatternFill("solid", fgColor="FFF8E1")
    sheet.freeze_panes = "A2"
    sheet.page_setup.orientation = "landscape"
    book.save(file)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sheet", type=Path)
    parser.add_argument("names", nargs="+")
    parser.add_argument("--shared", type=int, default=14, help="tweets that everyone rates")
    parser.add_argument("--outputs", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    files = [args.sheet.with_name(f"{args.sheet.stem}_{name}.xlsx") for name in args.names]
    for file in files:
        if file.exists():
            parser.error(f"{file} exists already")

    with open(args.sheet, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f, delimiter=";"))
    key = json.loads(args.sheet.with_name(f"{args.sheet.stem}_key.json").read_text(encoding="utf-8"))
    # Who posted it, to judge whether the rewrite keeps the right speaker
    run = args.outputs / args.sheet.stem.replace("rewrite_", "rewrite-", 1).removesuffix("_review")
    posted = {str(t["tweet_id"]): t for t in json.loads((run / "rewrites_gold.json").read_text(encoding="utf-8"))}
    for r in rows:
        t = posted[key[r["id"]]["tweet_id"]]
        shared_by = "shared by " if t["tweet_type"] == "Retweet" else ""
        r["original"] = f"[{shared_by}@{t['username']}, {t['country']}]\n{r['original'].strip()}"
    tweets = sorted({k["tweet_id"] for k in key.values()})
    random.Random(3).shuffle(tweets)
    shared, rest = set(tweets[:args.shared]), tweets[args.shared:]
    for n, file in enumerate(files):
        own = set(rest[n::len(files)])
        mine = [{"part": part, **r} for part, ids in (("all", shared), ("own", own))
                for r in rows if key[r["id"]]["tweet_id"] in ids]
        write_sheet(mine, file)
        print(f"{file}: {len(shared)} shared + {len(own)} own tweets, {len(mine)} rewrites "
              f"({sum(r['part'] == 'all' for r in mine)} shared)")


if __name__ == "__main__":
    main()
