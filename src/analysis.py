import random
import textwrap
from collections import Counter
import matplotlib.pyplot as plt
import numpy as np


def summarize_tweets(tweets):
    """Return basic counts for a list of tweet dicts (labels optional)."""
    country_counts = Counter(t["country"] for t in tweets)
    type_counts = Counter(t["tweet_type"] for t in tweets)

    summary = {
        "n_tweets": len(tweets),
        "n_unique_tweet_ids": len({t["tweet_id"] for t in tweets}),
        "n_unique_users": len({t["username"] for t in tweets}),
        "countries": sorted(country_counts),
        "tweet_types": sorted(type_counts),
        "tweets_per_country": dict(country_counts),
        "tweets_per_type": dict(type_counts),
    }

    # Only compute label statistics if the labels exist
    if all("label_task1" in t for t in tweets):
        n_prop = sum(t["label_task1"] is True for t in tweets)
        summary["propaganda_tweets"] = n_prop
        summary["propaganda_share"] = n_prop / len(tweets)
    return summary


def show_examples(tweets, n=5, seed=42, width=80):
    """Print n random example tweets, wrapped to `width` characters."""
    rng = random.Random(seed)
    for tweet in rng.sample(tweets, k=min(n, len(tweets))):
        print(f"[{tweet['country']}] @{tweet['username']} ({tweet['tweet_type']})")
        print(textwrap.fill(tweet["text"], width=width))
        print("-" * width)

def propaganda_per_country(tweets):
    propaganda_tweets = [t for t in tweets if t["label_task1"] is True]
    country_counts = Counter(t["country"] for t in tweets)
    prop_per_country = Counter(t["country"] for t in propaganda_tweets)
    for country, n_prop in prop_per_country.most_common():
        share = n_prop / country_counts[country]
        print(f"{country}: {n_prop}/{country_counts[country]} ({share:.1%})")


def analyze_propaganda_by_account(tweets, top_n=15, min_tweets=1):
    """Print and plot how propaganda is distributed over accounts.

    Returns a list of (username, n_propaganda, n_total, share) sorted by
    n_propaganda in descending order.
    """
    total_per_user = Counter(t["username"] for t in tweets)
    prop_per_user = Counter(t["username"] for t in tweets if t["label_task1"] is True)
    n_prop_total = sum(prop_per_user.values())

    rows = []
    for user, n_prop in prop_per_user.items():
        n_total = total_per_user[user]
        if n_total >= min_tweets:
            rows.append((user, n_prop, n_total, n_prop / n_total))
    rows.sort(key=lambda r: r[1], reverse=True)

    # Top list 
    print(f"Accounts with at least one propaganda tweet: {len(rows)} "
          f"of {len(total_per_user)}")
    print(f"Total propaganda tweets: {n_prop_total}\n")
    print(f"{'username':<25}{'propaganda':>11}{'total':>8}{'share of own':>14}{'share of all prop.':>20}")
    for user, n_prop, n_total, share in rows[:top_n]:
        print(f"{user:<25}{n_prop:>11}{n_total:>8}{share:>14.1%}{n_prop / n_prop_total:>20.1%}")

   
    top = rows[:top_n]
    names = [r[0] for r in top]
    n_props = [r[1] for r in top]
    n_nonprops = [r[2] - r[1] for r in top]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # (1) Top accounts: propaganda vs non-propaganda tweets (stacked)
    axes[0].barh(names[::-1], n_props[::-1], label="propaganda")
    axes[0].barh(names[::-1], n_nonprops[::-1], left=n_props[::-1],
                 label="not propaganda", alpha=0.5)
    axes[0].set_xlabel("Number of tweets")
    axes[0].set_title(f"Top {len(top)} accounts by propaganda tweets")
    axes[0].legend()

    # (2) Cumulative share of propaganda covered by the k biggest accounts
    counts = np.array([r[1] for r in rows])
    cum_share = np.cumsum(counts) / counts.sum()
    axes[1].plot(np.arange(1, len(counts) + 1), cum_share)
    axes[1].set_xlabel("Number of accounts (ranked by propaganda count)")
    axes[1].set_ylabel("Cumulative share of all propaganda tweets")
    axes[1].set_title("Concentration of propaganda")
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.show()

    return rows