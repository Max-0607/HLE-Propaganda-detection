#!/bin/bash
# One task 1 job per model. Run from ~/HLE, with your account and queue:
#   bash cluster/submit_all.sh -A <account> -q <queue>
MODELS="${MODELS:-jhu-clsp/mmBERT-base BSC-LT/MrBERT}"

for model in $MODELS; do
  sbatch --job-name="task1-${model##*/}" "$@" launch.sh \
    -m src.finetune.train --config configs/task1.yaml --set "model.name=$model"
done
