"""Turn DIPROMATS tweets into tokenized examples (task 1: propaganda yes/no).

Uses a plain Python list instead of the `datasets` library: Trainer accepts any object with
__len__ and __getitem__, and the deepLearning environment on MareNostrum 5 has no `datasets`.
"""
from src.data_io import load_json_file

LABEL_NAMES = ["not_propaganda", "propaganda"]


def build_dataset(path, tokenizer, max_length, max_samples=None):
    """Return (examples, raw_tweets). raw_tweets keeps tweet_id for the predictions file.

    Each example is a dict with input_ids, attention_mask and (if the tweet has one) labels.
    Padding is done per batch by DataCollatorWithPadding.
    """
    tweets = load_json_file(path)
    if max_samples:
        tweets = tweets[:max_samples]

    encoded = tokenizer([t["text"] for t in tweets], truncation=True, max_length=max_length)
    examples = []
    for i, t in enumerate(tweets):
        example = {key: values[i] for key, values in encoded.items()}
        if "label_task1" in t:  # the test set has no labels
            example["labels"] = int(t["label_task1"])
        examples.append(example)
    return examples, tweets
