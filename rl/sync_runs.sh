#!/usr/bin/env bash
# Bring training runs from another machine (e.g. a cloud VM) into this rl/runs, where the community screen reads them.
#   bash sync_runs.sh user@host:/home/user/sheath-rally/rl         # once
#   bash sync_runs.sh user@host:/home/user/sheath-rally/rl 10      # every 10 minutes until Ctrl-C
# Only what the screen and the game need is copied (logs, curves, replays, policies); checkpoints stay on the VM
# unless you add --all.  The community cannot stop or resume a remote run; do that on the VM (touch runs/<name>/STOP).
set -euo pipefail
SRC=${1:?usage: sync_runs.sh user@host:/path/to/sheath-rally/rl [minutes] [--all]}
EVERY=${2:-0}
cd "$(dirname "$0")"; mkdir -p runs
EXCL=(--exclude '*.zip' --exclude '*.pkl' --exclude 'stdout.log')
[ "${3:-}" = "--all" ] && EXCL=()
while true; do
  rsync -az "${EXCL[@]}" "${SRC%/}/runs/" runs/
  rsync -az "${SRC%/}/baseline.json" . 2>/dev/null || true
  echo "$(date '+%H:%M') synced from $SRC"
  [ "$EVERY" = "0" ] && break
  sleep $(( EVERY * 60 ))
done
