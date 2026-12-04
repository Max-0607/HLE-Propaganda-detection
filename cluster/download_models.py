"""Download the models on your OWN machine (MareNostrum 5 has no internet).

Run from the repo root:
    python cluster/download_models.py
    python cluster/download_models.py BSC-LT/MrBERT-es
Saves each model to models/<org>/<name>; cluster/sync_to_mn5.sh copies them to ~/HLE/models.
An interrupted download resumes where it stopped when you run the script again.
"""
import sys
from pathlib import Path

from huggingface_hub import list_repo_files, snapshot_download

DEFAULT_MODELS = [
    "jhu-clsp/mmBERT-small",  # used by configs/smoke_test.yaml
    "jhu-clsp/mmBERT-base",
    "BSC-LT/MrBERT",
]
ROOT = Path(__file__).resolve().parents[1]
SKIP = ["*.onnx", "onnx/*", "*.msgpack", "*.h5", "*.ot", "*.gguf"]


def main():
    models = sys.argv[1:] or DEFAULT_MODELS
    for repo_id in models:
        skip = list(SKIP)
        # Some repos hold the same weights twice; safetensors is enough
        if any(f.endswith(".safetensors") for f in list_repo_files(repo_id)):
            skip.append("*.bin")
        target = ROOT / "models" / repo_id
        print(f"Downloading {repo_id} -> {target}")
        snapshot_download(repo_id, local_dir=target, ignore_patterns=skip)


if __name__ == "__main__":
    main()
