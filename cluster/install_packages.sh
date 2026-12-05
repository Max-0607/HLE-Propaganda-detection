#!/bin/bash
# Run ONCE on the MareNostrum 5 login node, from ~/HLE:  bash cluster/install_packages.sh
# Installs the wheels in packages/ into ~/HLE/pylibs, which launch.sh puts on PYTHONPATH.
# --no-deps: everything else (torch, numpy, ...) already comes from the deepLearning env.
set -euo pipefail
DL=/gpfs/apps/MN5/ACC/MINIFORGE/24.3.0-0/envs/deepLearning/bin/python

$DL -m pip install --no-index --no-deps --upgrade --target "$HOME/HLE/pylibs" packages/*.whl
# Same settings as launch.sh; importing Trainer is what pulled in the broken TensorFlow
PYTHONPATH="$HOME/HLE/pylibs" USE_TF=0 USE_FLAX=0 USE_TORCH=1 $DL -c \
  "import torch, transformers, accelerate, sklearn, yaml; from transformers import Trainer; print('OK: torch', torch.__version__, '| transformers', transformers.__version__)"
