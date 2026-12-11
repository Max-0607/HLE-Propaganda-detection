#!/bin/bash
# Copy code and data (always) plus the extra folders you name to ~/HLE on MareNostrum 5.
# Run from the repo root in Git Bash:
#   BSC_USER=<user> bash cluster/sync_to_mn5.sh                    # code + data
#   BSC_USER=<user> bash cluster/sync_to_mn5.sh packages           # + packages/ (cluster/download_packages.sh)
#   BSC_USER=<user> bash cluster/sync_to_mn5.sh models packages    # + models/ (cluster/download_models.py)
#   FULL=1 BSC_USER=<user> bash cluster/sync_to_mn5.sh models      # send everything again
# Only files that are new or changed since the last sync are sent (size + modification time
# are remembered in .sync_state/), and files deleted here are deleted there too.
# The first sync of an extra folder replaces the remote copy, so no old files (old wheels) stay.
# Fetch results back with:
#   scp -r <user>@transfer2.bsc.es:HLE/outputs .
set -euo pipefail
# transfer1 sometimes stops answering (connection timed out): BSC_HOST=transfer1.bsc.es or alogin1.bsc.es also work
HOST="${BSC_USER:?set BSC_USER}@${BSC_HOST:-transfer2.bsc.es}"
STATE=".sync_state/$BSC_USER"
mkdir -p "$STATE"
if [ "${FULL:-0}" = 1 ]; then rm -f "$STATE"/*.txt; fi

CODE=(src configs cluster data launch.sh requirements-train.txt)
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
: > "$TMP/send"
: > "$TMP/.sync_remove"
WIPE=""

for item in "${CODE[@]}" "$@"; do
  item=${item%/}
  key=${item//\//_}
  # One line per file: path, size, modification time
  find "$item" -type f -not -path '*/__pycache__/*' -not -path '*/.cache/*' -not -name '*.ipynb' \
    -printf '%p\t%s\t%T@\n' | LC_ALL=C sort > "$TMP/$key.now"
  old="$STATE/$key.txt"
  if [ ! -f "$old" ]; then
    : > "$TMP/$key.old"
    # An extra folder never synced from here: replace the remote copy
    [[ " ${CODE[*]} " == *" $item "* ]] || WIPE+=" 'HLE/$item'"
  else
    cp "$old" "$TMP/$key.old"
  fi
  LC_ALL=C comm -13 "$TMP/$key.old" "$TMP/$key.now" | cut -f1 >> "$TMP/send"
  LC_ALL=C comm -23 <(cut -f1 "$TMP/$key.old" | LC_ALL=C sort) <(cut -f1 "$TMP/$key.now" | LC_ALL=C sort) \
    >> "$TMP/.sync_remove"
done

n_send=$(wc -l < "$TMP/send")
n_remove=$(wc -l < "$TMP/.sync_remove")
if [ "$n_send" -eq 0 ] && [ "$n_remove" -eq 0 ] && [ -z "$WIPE" ]; then
  echo "Nothing changed since the last sync."
  exit 0
fi
size=$(tr '\n' '\0' < "$TMP/send" | xargs -0 -r du -cb 2>/dev/null | tail -1 | cut -f1)
echo "Sending $n_send changed files ($((${size:-0} / 1024 / 1024)) MB), deleting $n_remove${WIPE:+, replacing$WIPE}"

# gzip -1: fast, still shrinks code/data; model weights barely compress anyway
tar cf - -C "$TMP" .sync_remove -C "$PWD" -T "$TMP/send" | gzip -1 \
  | ssh "$HOST" "mkdir -p HLE/logs && rm -rf$WIPE && tar xzf - -C HLE && cd HLE \
      && while IFS= read -r f; do rm -f -- \"\$f\"; done < .sync_remove && rm -f .sync_remove \
      && sed -i 's/\r\$//' launch.sh cluster/*.sh"
# (the sed strips Windows line breaks, which sbatch and bash refuse)

# Remember what the server now has
for item in "${CODE[@]}" "$@"; do
  item=${item%/}
  key=${item//\//_}
  cp "$TMP/$key.now" "$STATE/$key.txt"
done
echo "Done. Now: ssh $BSC_USER@alogin1.bsc.es, cd ~/HLE"
