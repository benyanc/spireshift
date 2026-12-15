#!/bin/bash
# Start main-v22 (docs/entity-learning-v22.md): first the short live check control-v22,
# then main-v22 in the background, only if the check passes. Run it after main-v21 has
# stopped (the Mac has no room for both) and after `git pull`. If control-v22 has already
# finished, its rounds are not played again; only the check runs. If the check fails,
# nothing is started. Detached, so closing the terminal is safe:
#   nohup caffeinate -i scripts/start-entity-v22.sh >> artifacts/entity-learning/start-v22.log 2>&1 &
# Progress: tail -f artifacts/entity-learning/start-v22.log, then
#           tail -f artifacts/entity-learning/main-v22/train.log
set -euo pipefail
cd "$(dirname "$0")/.."
PROCESSES="${PROCESSES:-10}"
V21="spireshift.entity_training train main-v21"
for _ in $(seq 1 60); do
  pgrep -f "$V21" >/dev/null || break
  echo "$(date '+%H:%M') waiting for main-v21 to stop"
  sleep 5
done
if pgrep -f "$V21" >/dev/null; then
  echo "main-v21 is still running; stop it first (pkill -TERM -g <its process group>)" >&2
  exit 1
fi
mkdir -p artifacts/entity-learning/control-v22 artifacts/entity-learning/main-v22
echo "$(date '+%H:%M') control-v22 starting (a few minutes)"
if ! scripts/run-entity-learning-v1.sh train control-v22 --processes "$PROCESSES" \
  2>&1 | tee -a artifacts/entity-learning/control-v22/train.log; then
  echo "$(date '+%H:%M') control-v22 did not finish; main-v22 was not started" >&2
  exit 1
fi
if ! scripts/run-entity-learning-v1.sh control-check control-v22; then
  echo "$(date '+%H:%M') control-v22 did not pass; main-v22 was not started" >&2
  exit 1
fi
nohup caffeinate -i scripts/run-entity-learning-v1.sh train main-v22 --processes "$PROCESSES" \
  >> artifacts/entity-learning/main-v22/train.log 2>&1 &
echo "$(date '+%H:%M') main-v22 started: pid $!, process group $(ps -o pgid= -p $! | tr -d ' ')"
echo "Stop it with: pkill -TERM -g $(ps -o pgid= -p $! | tr -d ' ')"
