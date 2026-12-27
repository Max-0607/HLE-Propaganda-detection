#!/bin/bash
# Fetch results and logs from ~/HLE on MareNostrum 5, then summarise them. Run from the repo root
# in Git Bash:
#   BSC_USER=<user> bash cluster/fetch_results.sh
# Fetches only small files (metrics, predictions, configs, ladders, logs) into outputs/ and logs/:
# no models (final/) and no checkpoints, which are GBs per run. Files already here are overwritten.
# For one trained model: scp -r <user>@transfer2.bsc.es:HLE/outputs/<run>/final outputs/<run>/
set -euo pipefail
# transfer1 sometimes stops answering (connection timed out): BSC_HOST=alogin1.bsc.es also works
HOST="${BSC_USER:?set BSC_USER}@${BSC_HOST:-transfer2.bsc.es}"

echo "Fetching results from $HOST:~/HLE ..."
ssh "$HOST" "cd HLE && find outputs logs -type f \
    \( -name '*.json' -o -name '*.md' -o -name '*.csv' -o -name '*.yaml' -o -name '*.log' -o -name '*.out' -o -name '*.err' \) \
    -not -path '*/checkpoint-*' -not -path '*/final/*' -print0 2>/dev/null | tar cf - --null -T -" | tar xf -
echo "Fetched $(find outputs -name val_metrics.json | wc -l) finished runs."

echo
python -m src.finetune.summarize          # -> results/task1_summary.md and .csv
python -m src.finetune.crosslingual       # -> results/task1_crosslingual.md (cluster/submit_crosslingual.sh)
echo
python -m src.finetune.plot_losses        # -> results/loss_*.png (new runs only, never overwrites)
echo
python -m src.finetune.plot_study         # -> results/study_*_ladder.png and _loss.png
echo
python -m src.finetune.ensemble           # -> results/ensemble_summary.md (voting between seeds/models)
echo
python -m src.finetune.task3_report       # -> results/task3_summary.md
python -m src.finetune.plot_task3         # -> results/task3_*.png
python -m src.finetune.task3_thresholds  # -> results/task3_thresholds.md (other decision thresholds than 0.5)

python -m src.rewrite.report             # -> results/rewrite_<model>.md and _examples.md

# Studies (src/finetune/study.py): where each ended
for log in outputs/study-*/study.log; do
  [ -f "$log" ] || continue
  echo
  echo "$(dirname "$log"):"
  # study.log is appended to by every (re)submission: finished only if its last line is "Ladder:"
  if tail -1 "$log" | grep -q "Ladder:"; then
    grep "FINAL mean" "$log" | tail -1 | sed 's/^[0-9:]* /  /'
  else
    echo "  still running, last line: $(tail -1 "$log" | sed 's/^[0-9:]* //')"
  fi
done
