#!/bin/bash
# Start main-v21 (docs/entity-learning-v21.md): first the short live check control-v21,
# then main-v21 in the background, only if the check passes. Run it after main-v20 has
# stopped (the Mac has no room for both) and after `git pull`. If control-v21 has already
# finished, its rounds are not played again; only the check runs. If the check fails,
# nothing is started. Detached, so closing the terminal is safe:
#   nohup caffeinate -i scripts/start-entity-v21.sh >> artifacts/entity-learning/start-v21.log 2>&1 &
# Progress: tail -f artifacts/entity-learning/start-v21.log, then
#           tail -f artifacts/entity-learning/main-v21/train.log
set -euo pipefail
cd "$(dirname "$0")/.."
PROCESSES="${PROCESSES:-10}"
V20="spireshift.entity_training train main-v20"
for _ in $(seq 1 60); do
  pgrep -f "$V20" >/dev/null || break
  echo "$(date '+%H:%M') waiting for main-v20 to stop"
  sleep 5
done
if pgrep -f "$V20" >/dev/null; then
  echo "main-v20 is still running; stop it first (pkill -TERM -g <its process group>)" >&2
  exit 1
fi
mkdir -p artifacts/entity-learning/control-v21 artifacts/entity-learning/main-v21
echo "$(date '+%H:%M') control-v21 starting (a few minutes)"
if ! scripts/run-entity-learning-v1.sh train control-v21 --processes "$PROCESSES" \
  2>&1 | tee -a artifacts/entity-learning/control-v21/train.log; then
  echo "$(date '+%H:%M') control-v21 did not finish; main-v21 was not started" >&2
  exit 1
fi
if ! scripts/run-entity-learning-v1.sh control-check control-v21; then
  echo "$(date '+%H:%M') control-v21 did not pass; main-v21 was not started" >&2
  exit 1
fi
nohup caffeinate -i scripts/run-entity-learning-v1.sh train main-v21 --processes "$PROCESSES" \
  >> artifacts/entity-learning/main-v21/train.log 2>&1 &
echo "$(date '+%H:%M') main-v21 started: pid $!, process group $(ps -o pgid= -p $! | tr -d ' ')"
echo "Stop it with: pkill -TERM -g $(ps -o pgid= -p $! | tr -d ' ')"
