"""Turn DIPROMATS tweets into tokenized examples.

Task 1: propaganda yes/no (one class index per tweet). Task 3: which of 7 techniques (multi-label, a
0/1 vector per tweet; all zeros = no propaganda). The part of a task 3 label before " - " is its
task 2 label, so a task 3 model also answers task 2 (and task 1: any label at all).

Uses a plain Python list instead of the `datasets` library: Trainer accepts any object with
__len__ and __getitem__, and the deepLearning environment on MareNostrum 5 has no `datasets`.
"""
from pathlib import Path

from src.data_io import load_json_file

LABEL_NAMES = ["not_propaganda", "propaganda"]
TASK3_LABELS = [
    "1 appeal to commonality - ad populum",
    "1 appeal to commonality - flag waving",
    "2 discrediting the opponent - doubt",
    "2 discrediting the opponent - fear appeals (destructive)",
    "2 discrediting the opponent - name calling",
    "2 discrediting the opponent - undiplomatic assertiveness/whataboutism",
    "3 loaded language",
]
TASK2_LABELS = ["1 appeal to commonality", "2 discrediting the opponent", "3 loaded language"]
TASK_LABELS = {1: LABEL_NAMES, 3: TASK3_LABELS}
FILE_NAMES = {"train": "train_split_{lang}.json", "val": "val_split_{lang}.json", "test": "test_{lang}.json"}


def to_task2(task3_label):
    """'2 discrediting the opponent - doubt' -> '2 discrediting the opponent'"""
    return task3_label.split(" - ")[0]


def encode_label(tweet, task):
    """Task 1: 0 or 1. Task 3: list of 7 floats (the type binary cross-entropy needs)."""
    if task == 1:
        return int(tweet["label_task1"])
    unknown = set(tweet["label_task3"]) - set(TASK3_LABELS)
    if unknown:
        raise ValueError(f"Unknown task 3 label in tweet {tweet['tweet_id']}: {unknown}")
    return [float(name in tweet["label_task3"]) for name in TASK3_LABELS]


def data_path(data_dir, split, lang):
    """E.g. data_path("data", "val", "es") -> data/val_split_es.json"""
    return Path(data_dir) / FILE_NAMES[split].format(lang=lang)


def build_dataset(paths, tokenizer, max_length, max_samples=None, task=1):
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
        if f"label_task{task}" in t:  # the test set has no labels
            example["labels"] = encode_label(t, task)
        examples.append(example)
    return examples, tweets
