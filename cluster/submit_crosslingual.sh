#!/bin/bash
# Task 1 cross-lingual check on three seeds: train on one language, test on both.
# Each model uses the settings its study chose (outputs/study-<model>-en+es/final_cfg.yaml), so the
# en+es reference is the study's final_seed0-2. Runs go to outputs/crosslingual/ and keep no model.
# Run from ~/HLE, with your account and queue:
#   bash cluster/submit_crosslingual.sh -A <account> -q <queue>
#   SEEDS="0" MODELS="BSC-LT/MrBERT" bash cluster/submit_crosslingual.sh -A <account> -q <queue>
# Summary, locally after fetch_results.sh: python -m src.finetune.crosslingual
MODELS="${MODELS:-jhu-clsp/mmBERT-base BSC-LT/MrBERT}"
TRAIN_SETS="${TRAIN_SETS:-en es}"
SEEDS="${SEEDS:-0 1 2}"

for model in $MODELS; do
  cfg="outputs/study-${model##*/}-en+es/final_cfg.yaml"
  if [ ! -f "$cfg" ]; then
    echo "Missing $cfg: run that model's study first. Skipping ${model##*/}."
    continue
  fi
  for langs in $TRAIN_SETS; do
    # The best epoch is picked on the training language only (default: mean of en and es), so the
    # other language stays unseen, as in a real cross-lingual setting
    select=()
    [[ "$langs" != *,* ]] && select=(--set "training.metric_for_best_model=${langs}_f1_macro")
    for seed in $SEEDS; do
      sbatch --job-name="xling-${model##*/}-${langs/,/+}-s$seed" "$@" launch.sh \
        -m src.finetune.train --config "$cfg" \
        --set output_root=outputs/crosslingual --set save_model=false --set data.predict_test=false \
        --set "data.train_languages=[$langs]" --set seed=$seed "${select[@]}"
    done
  done
done
