#!/bin/bash
# Run on your OWN machine, from the repo root:  bash cluster/download_packages.sh
# Downloads the packages that the deepLearning env on MareNostrum 5 lacks (it has torch,
# numpy, scikit-learn, requests, fsspec, typing_extensions) as Linux wheels for its Python 3.12, into packages/.
# --no-deps so pip does not pull in torch; the versions below are known to fit together.
set -euo pipefail

# Start from an empty packages/, otherwise an older download of the same package stays beside
# the new one and pip install refuses both ("Cannot install regex X and regex Y")
rm -rf packages
python -m pip download --dest packages --no-deps --only-binary=:all: \
  --platform manylinux2014_x86_64 --platform manylinux_2_17_x86_64 --platform manylinux_2_28_x86_64 \
  --python-version 3.12 --implementation cp \
  "transformers==4.57.6" "tokenizers>=0.22,<0.23" "huggingface_hub>=0.34,<1.0" "hf-xet>=1.1.3,<2" \
  "safetensors>=0.4.3" "accelerate>=1.0,<2" regex tqdm pyyaml psutil   sentencepiece "protobuf>=7.36.1"  # MrBERT's Llama tokenizer is rebuilt from tokenizer.model
du -sh packages
echo "Next: BSC_USER=<user> bash cluster/sync_to_mn5.sh packages, then bash cluster/install_packages.sh on the server"
