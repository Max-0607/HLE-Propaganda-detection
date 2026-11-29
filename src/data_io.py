import json
from pathlib import Path

FIELD_ALIASES = {
    "user_name": "username",
}

def normalize_tweet(tweet):
    """Return a copy of the tweet dict with canonical field names."""
    return {FIELD_ALIASES.get(key, key): value for key, value in tweet.items()}

def load_json_file(file_path):
    """Load a JSON file and return its contents as a Python object."""
    with open(file_path, 'r', encoding='utf-8') as file:
        data = json.load(file)
    return [normalize_tweet(tweet) for tweet in data]

def save_json_file(data, path):
    """Save data as JSON, creating parent directories if needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
