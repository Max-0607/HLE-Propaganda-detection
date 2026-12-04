"""Turn DIPROMATS tweets into tokenized Hugging Face datasets (task 1: propaganda yes/no)."""
from datasets import Dataset

from src.data_io import load_json_file

LABEL_NAMES = ["not_propaganda", "propaganda"]


def build_dataset(path, tokenizer, max_length, max_samples=None):
    """Return (tokenized_dataset, raw_tweets). raw_tweets keeps tweet_id for the predictions file.

    Tweets without a label (the test set) get no 'labels' column.
    """
    tweets = load_json_file(path)
    if max_samples:
        tweets = tweets[:max_samples]

    records = []
    for t in tweets:
        row = {"text": t["text"]}
        if "label_task1" in t:
            row["labels"] = int(t["label_task1"])
        records.append(row)

    ds = Dataset.from_list(records)
    ds = ds.map(
        lambda batch: tokenizer(batch["text"], truncation=True, max_length=max_length),
        batched=True,
        remove_columns=["text"],
    )
    return ds, tweets
