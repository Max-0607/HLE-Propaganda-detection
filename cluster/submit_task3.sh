#!/bin/bash
# Task 3: three variants x three seeds = 9 jobs, all trained on en+es.
#   bce            from the pretrained model
#   weighted_bce   the same, rare techniques count more
#   from task 1    bce, starting from a model already fine-tuned on task 1
# Run from ~/HLE, with your account and queue:
#   bash cluster/submit_task3.sh -A <account> -q <queue>
# Another model needs its own task 1 model:
#   MODEL=BSC-LT/MrBERT TASK1=outputs/study-MrBERT-en+es/final_seed0/final bash cluster/submit_task3.sh ...
set -euo pipefail
MODEL="${MODEL:-jhu-clsp/mmBERT-base}"
TASK1="${TASK1:-outputs/study-mmBERT-base-en+es/final_seed0/final}"
SEEDS="${SEEDS:-0 1 2}"

if [ ! -f "$TASK1/model.safetensors" ]; then
  echo "No task 1 model in $TASK1: set TASK1=<run folder>/final. Available:" >&2
  ls -d outputs/*/final outputs/*/*/final >&2 2>/dev/null || true
  exit 1
fi

for seed in $SEEDS; do
  run=(launch.sh -m src.finetune.train --config configs/task3.yaml --set "model.name=$MODEL" --set "seed=$seed")
  sbatch --job-name=task3-bce "$@" "${run[@]}" --set loss.type=bce
  sbatch --job-name=task3-weighted "$@" "${run[@]}" --set loss.type=weighted_bce
  sbatch --job-name=task3-from1 "$@" "${run[@]}" --set loss.type=bce --set "model.init_from=$TASK1"
done
