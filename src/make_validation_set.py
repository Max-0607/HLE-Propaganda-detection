import argparse

from sklearn.model_selection import train_test_split

from src.data_io import load_json_file, save_json_file


def make_validation_split(tweets, val_size=0.15, seed=42):
    """Split tweets into (train, val), stratified on label_task1."""
    labels = [t["label_task1"] for t in tweets]
    train, val = train_test_split(
        tweets,
        test_size=val_size,
        stratify=labels,
        random_state=seed,
    )
    return train, val


def label_share(tweets):
    return sum(t["label_task1"] for t in tweets) / len(tweets)


def main():
    parser = argparse.ArgumentParser(description="Create a validation set from the train set.")
    parser.add_argument("--input", default="../data/original_train_en.json")
    parser.add_argument("--train-out", default="../data/train_split_en.json")
    parser.add_argument("--val-out", default="../data/val_split_en.json")
    parser.add_argument("--val-size", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    tweets = load_json_file(args.input)
    train, val = make_validation_split(tweets, args.val_size, args.seed)

    # Sanity checks
    assert len(train) + len(val) == len(tweets)
    assert not ({t["tweet_id"] for t in train} & {t["tweet_id"] for t in val}), \
        "Same tweet_id appears in both train and val"

    print(f"full train: n={len(tweets):>5}, propaganda share={label_share(tweets):.3f}")
    print(f"new train:  n={len(train):>5}, propaganda share={label_share(train):.3f}")
    print(f"val:        n={len(val):>5}, propaganda share={label_share(val):.3f}")

    # Text overlap (duplicates/retweets with identical text across the split)
    n_text_overlap = len({t["text"] for t in train} & {t["text"] for t in val})
    print(f"Identical texts in both train and val: {n_text_overlap}")

    save_json_file(train, args.train_out)
    save_json_file(val, args.val_out)


if __name__ == "__main__":
    main()