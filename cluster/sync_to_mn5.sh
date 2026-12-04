#!/bin/bash
# Copy code, data and models from your machine to ~/HLE on MareNostrum 5.
# Run from the repo root (Git Bash on Windows works):
#   BSC_USER=<your BSC username> bash cluster/sync_to_mn5.sh          # code + data + models
#   BSC_USER=<your BSC username> bash cluster/sync_to_mn5.sh code     # only code + data
# Fetch results back with:
#   scp -r <user>@transfer1.bsc.es:HLE/outputs .
set -euo pipefail
HOST="${BSC_USER:?set BSC_USER}@transfer1.bsc.es"

tar czf - --exclude=__pycache__ --exclude='*.ipynb' \
    src configs cluster data launch.sh requirements-train.txt \
  | ssh "$HOST" "mkdir -p HLE/logs && tar xzf - -C HLE"

if [ "${1:-all}" = all ] && [ -d models ]; then
  tar cf - models | ssh "$HOST" "tar xf - -C HLE"
fi
echo "Done. Now: ssh $BSC_USER@alogin1.bsc.es, cd ~/HLE"
