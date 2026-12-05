#!/bin/bash
# Copy code and data (always) plus the extra folders you name to ~/HLE on MareNostrum 5.
# Run from the repo root in Git Bash:
#   BSC_USER=<user> bash cluster/sync_to_mn5.sh                    # code + data
#   BSC_USER=<user> bash cluster/sync_to_mn5.sh packages           # + packages/ (cluster/download_packages.sh)
#   BSC_USER=<user> bash cluster/sync_to_mn5.sh models packages    # + models/ (cluster/download_models.py)
# Fetch results back with:
#   scp -r <user>@transfer1.bsc.es:HLE/outputs .
set -euo pipefail
HOST="${BSC_USER:?set BSC_USER}@transfer1.bsc.es"

echo "Code + data -> ~/HLE"
tar czf - --exclude=__pycache__ --exclude='*.ipynb' \
    src configs cluster data launch.sh requirements-train.txt \
  | ssh "$HOST" "mkdir -p HLE/logs && tar xzf - -C HLE && sed -i 's/\r\$//' HLE/launch.sh HLE/cluster/*.sh"
# (the sed strips Windows line breaks, which sbatch and bash refuse)

for dir in "$@"; do
  echo "$dir/ -> ~/HLE/$dir"
  tar cf - --exclude=.cache "$dir" | ssh "$HOST" "tar xf - -C HLE"
done
echo "Done. Now: ssh $BSC_USER@alogin1.bsc.es, cd ~/HLE"
