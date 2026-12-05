#!/bin/bash
# Task 1: one job per (model, training languages). Every job is evaluated on en and es separately.
# Run from ~/HLE, with your account and queue:
#   bash cluster/submit_all.sh -A <account> -q <queue>
#   TRAIN_SETS="en,es" bash cluster/submit_all.sh -A <account> -q <queue>   # only the merged runs
MODELS="${MODELS:-jhu-clsp/mmBERT-base BSC-LT/MrBERT}"
TRAIN_SETS="${TRAIN_SETS:-en es en,es}"

for model in $MODELS; do
  for langs in $TRAIN_SETS; do
    sbatch --job-name="task1-${model##*/}-${langs/,/+}" "$@" launch.sh \
      -m src.finetune.train --config configs/task1.yaml \
      --set "model.name=$model" --set "data.train_languages=[$langs]"
  done
done
