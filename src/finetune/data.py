"""Turn DIPROMATS tweets into tokenized examples (task 1: propaganda yes/no).

Uses a plain Python list instead of the `datasets` library: Trainer accepts any object with
__len__ and __getitem__, and the deepLearning environment on MareNostrum 5 has no `datasets`.
"""
from pathlib import Path

from src.data_io import load_json_file

LABEL_NAMES = ["not_propaganda", "propaganda"]
FILE_NAMES = {"train": "train_split_{lang}.json", "val": "val_split_{lang}.json", "test": "test_{lang}.json"}


def data_path(data_dir, split, lang):
    """E.g. data_path("data", "val", "es") -> data/val_split_es.json"""
    return Path(data_dir) / FILE_NAMES[split].format(lang=lang)


def build_dataset(paths, tokenizer, max_length, max_samples=None):
    """Load and tokenize one or more JSON files into one list of examples.

    Returns (examples, raw_tweets); raw_tweets keeps tweet_id for the predictions file.
    max_samples applies per file. Order does not matter: Trainer shuffles the training set.
    Each example is a dict with input_ids, attention_mask and (if the tweet has one) labels.
    Padding is done per batch by DataCollatorWithPadding.
    """
    if isinstance(paths, (str, Path)):
        paths = [paths]
    tweets = []
    for path in paths:
        tweets += load_json_file(path)[:max_samples]  # [:None] keeps all

    encoded = tokenizer([t["text"] for t in tweets], truncation=True, max_length=max_length)
    examples = []
    for i, t in enumerate(tweets):
        example = {key: values[i] for key, values in encoded.items()}
        if "label_task1" in t:  # the test set has no labels
            example["labels"] = int(t["label_task1"])
        examples.append(example)
    return examples, tweets
