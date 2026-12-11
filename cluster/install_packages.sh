#!/bin/bash
# Run ONCE on the MareNostrum 5 login node, from ~/HLE:  bash cluster/install_packages.sh
# Installs the wheels in packages/ into ~/HLE/pylibs, which launch.sh puts on PYTHONPATH.
# --no-deps: everything else (torch, numpy, ...) already comes from the deepLearning env.
set -euo pipefail
DL=/gpfs/apps/MN5/ACC/MINIFORGE/24.3.0-0/envs/deepLearning/bin/python

# Start from an empty pylibs: pip --target leaves old files behind in shared folders such as
# google/ (an old protobuf there breaks sentencepiece's tokenizer.model loading)
rm -rf "$HOME/HLE/pylibs"
$DL -m pip install --no-index --no-deps --target "$HOME/HLE/pylibs" packages/*.whl
PYTHONPATH="$HOME/HLE/pylibs" $DL -c \
  "import google.protobuf as p, sentencepiece as s; print('OK: protobuf', p.__version__, '| sentencepiece', s.__version__)"
# Same settings as launch.sh; importing Trainer is what pulled in the broken TensorFlow
PYTHONPATH="$HOME/HLE/pylibs" USE_TF=0 USE_FLAX=0 USE_TORCH=1 $DL -c \
  "import torch, transformers, accelerate, sklearn, yaml; from transformers import Trainer; print('OK: torch', torch.__version__, '| transformers', transformers.__version__)"

# Load every downloaded model's tokenizer, so a missing package shows up here and not in a job
cd "$HOME/HLE"
PYTHONPATH="$HOME/HLE/pylibs:$HOME/HLE" USE_TF=0 USE_FLAX=0 USE_TORCH=1 HF_HUB_OFFLINE=1 $DL -c "
import glob
from src.finetune.model import load_tokenizer
for path in sorted(glob.glob('models/*/*')):
    name = path.split('/', 1)[1]
    tok = load_tokenizer(name)
    print('OK tokenizer', name, type(tok).__name__, tok('Hola, hello world')['input_ids'])
"
