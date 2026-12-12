#!/bin/bash
# Start main-v20 (docs/entity-learning-v20.md): first the short live check control-v20,
# then main-v20 in the background, only if the check passes. Run it after main-v19 has
# stopped (the Mac has no room for both) and after `git pull`. If control-v20 has already
# finished, its rounds are not played again; only the check runs. If the check fails,
# nothing is started. Detached, so closing the terminal is safe:
#   nohup caffeinate -i scripts/start-entity-v20.sh >> artifacts/entity-learning/start-v20.log 2>&1 &
# Progress: tail -f artifacts/entity-learning/start-v20.log, then
#           tail -f artifacts/entity-learning/main-v20/train.log
set -euo pipefail
cd "$(dirname "$0")/.."
PROCESSES="${PROCESSES:-10}"
V19="spireshift.entity_training train main-v19"
for _ in $(seq 1 60); do
  pgrep -f "$V19" >/dev/null || break
  echo "$(date '+%H:%M') waiting for main-v19 to stop"
  sleep 5
done
if pgrep -f "$V19" >/dev/null; then
  echo "main-v19 is still running; stop it first (pkill -TERM -g <its process group>)" >&2
  exit 1
fi
mkdir -p artifacts/entity-learning/control-v20 artifacts/entity-learning/main-v20
echo "$(date '+%H:%M') control-v20 starting (a few minutes)"
if ! scripts/run-entity-learning-v1.sh train control-v20 --processes "$PROCESSES" \
  2>&1 | tee -a artifacts/entity-learning/control-v20/train.log; then
  echo "$(date '+%H:%M') control-v20 did not finish; main-v20 was not started" >&2
  exit 1
fi
if ! scripts/run-entity-learning-v1.sh control-check control-v20; then
  echo "$(date '+%H:%M') control-v20 did not pass; main-v20 was not started" >&2
  exit 1
fi
nohup caffeinate -i scripts/run-entity-learning-v1.sh train main-v20 --processes "$PROCESSES" \
  >> artifacts/entity-learning/main-v20/train.log 2>&1 &
echo "$(date '+%H:%M') main-v20 started: pid $!, process group $(ps -o pgid= -p $! | tr -d ' ')"
echo "Stop it with: pkill -TERM -g $(ps -o pgid= -p $! | tr -d ' ')"
