"""Audit DIPROMATS datasets before exploratory analysis."""

import json
import unicodedata
from collections import Counter
from datetime import datetime, timedelta


FIELD_TYPES = {
    "test_case": str,
    "id": int,
    "country": str,
    "username": str,
    "tweet_type": str,
    "tweet_id": int,
    "UTC": str,
    "rts&fav": int,
    "language": str,
    "text": str,
}
LABEL_TYPES = {"label_task1": bool, "label_task2": list, "label_task3": list}
TWEET_TYPES = {"Tweet", "quoted", "Retweet", "Reply"}


def _is_utc_timestamp(value):
    try:
        return datetime.fromisoformat(value).utcoffset() == timedelta(0)
    except ValueError:
        return False


def _normalized_text(value):
    return " ".join(unicodedata.normalize("NFC", value).casefold().split())


def audit_tweets(tweets, language, *, labeled):
    """Return records with exact copies removed, a report, and blocking issues."""
    schema = FIELD_TYPES | (LABEL_TYPES if labeled else {})
    fields = sorted(set(schema).union(*(tweet.keys() for tweet in tweets)))
    missing = {}
    invalid_types = Counter()
    invalid_values = Counter()
    for field in fields:
        counts = Counter({"absent": 0, "null": 0, "blank": 0})
        for tweet in tweets:
            if field not in tweet:
                counts["absent"] += 1
            elif tweet[field] is None:
                counts["null"] += 1
            elif isinstance(tweet[field], str) and not tweet[field].strip():
                counts["blank"] += 1
            elif field in schema and type(tweet[field]) is not schema[field]:
                invalid_types[field] += 1
        missing[field] = dict(counts)

    kept = {}
    for tweet in tweets:
        kept.setdefault(json.dumps(tweet, sort_keys=True), tweet)
        for field in ("id", "tweet_id", "rts&fav"):
            value = tweet.get(field)
            if type(value) is int and (value < 0 or (field == "tweet_id" and value == 0)):
                invalid_values[field] += 1
        timestamp = tweet.get("UTC")
        if isinstance(timestamp, str) and timestamp.strip() and not _is_utc_timestamp(timestamp):
            invalid_values["UTC"] += 1
        tweet_type = tweet.get("tweet_type")
        if isinstance(tweet_type, str) and tweet_type.strip() and tweet_type not in TWEET_TYPES:
            invalid_values["tweet_type"] += 1
        actual_language = tweet.get("language")
        if isinstance(actual_language, str) and actual_language.strip() and actual_language != language:
            invalid_values["language"] += 1
        for field in ("label_task2", "label_task3"):
            labels = tweet.get(field)
            if isinstance(labels, list) and any(
                not isinstance(label, str) or not label.strip() for label in labels
            ):
                invalid_values[field] += 1

    cleaned = list(kept.values())
    conflicting_ids = {}
    for field in ("id", "tweet_id"):
        ids = Counter(tweet[field] for tweet in cleaned if type(tweet.get(field)) is int)
        conflicting_ids[field] = sorted(value for value, count in ids.items() if count > 1)

    texts = Counter(
        _normalized_text(tweet["text"])
        for tweet in cleaned
        if isinstance(tweet.get("text"), str) and tweet["text"].strip()
    )
    task1_counts = Counter(
        tweet["label_task1"] for tweet in cleaned if type(tweet.get("label_task1")) is bool
    )
    report = {
        "input_rows": len(tweets),
        "rows_after_exact_deduplication": len(cleaned),
        "exact_duplicates_removed": len(tweets) - len(cleaned),
        "repeated_ids_after_deduplication": {
            field: {"count": len(ids), "examples": ids[:5]}
            for field, ids in conflicting_ids.items()
        },
        "repeated_normalized_text_groups": sum(count > 1 for count in texts.values()),
        "extra_rows_with_repeated_normalized_text": sum(count - 1 for count in texts.values()),
        "invalid_types": dict(invalid_types),
        "invalid_values": dict(invalid_values),
        "unexpected_fields": sorted(set(fields) - schema.keys()),
    }
    if labeled:
        report["task1_class_counts_after_deduplication"] = dict(task1_counts)
        report["positive_rows_with_empty_label_lists"] = {
            field: sum(tweet.get("label_task1") is True and tweet.get(field) == [] for tweet in cleaned)
            for field in ("label_task2", "label_task3")
        }

    issues = []
    if not cleaned:
        issues.append("Dataset is empty")
    for field in schema:
        count = sum(missing[field].values())
        if count:
            issues.append(f"{field}: {count} missing values")
    if invalid_types or invalid_values:
        issues.append("Invalid field types or values")
    if any(conflicting_ids.values()):
        issues.append("Repeated IDs on distinct records")
    return cleaned, missing, report, issues


def split_overlap(train, test):
    """Count shared tweet IDs and normalized text across validated splits."""
    train_ids = {tweet["tweet_id"] for tweet in train}
    train_texts = {_normalized_text(tweet["text"]) for tweet in train}
    test_texts = [_normalized_text(tweet["text"]) for tweet in test]
    return {
        "shared_tweet_ids": len(train_ids & {tweet["tweet_id"] for tweet in test}),
        "shared_normalized_texts": len(train_texts.intersection(test_texts)),
        "test_rows_with_text_seen_in_train": sum(text in train_texts for text in test_texts),
    }
