#!/bin/bash
# Start main-v14 (docs/entity-learning-v14.md): first the short live check control-v14,
# then main-v14 in the background, only if the check passes. Run it after main-v13 has
# stopped (the Mac has no room for both), detached so closing the terminal is safe:
#   nohup caffeinate -i scripts/start-entity-v14.sh >> artifacts/entity-learning/start-v14.log 2>&1 &
# Progress: tail -f artifacts/entity-learning/start-v14.log, then
#           tail -f artifacts/entity-learning/main-v14/train.log
set -euo pipefail
cd "$(dirname "$0")/.."
PROCESSES="${PROCESSES:-10}"
for _ in $(seq 1 60); do
  pgrep -f "spireshift.entity_training train main-v13" >/dev/null || break
  echo "$(date '+%H:%M') waiting for main-v13 to stop"
  sleep 5
done
if pgrep -f "spireshift.entity_training train main-v13" >/dev/null; then
  echo "main-v13 is still running; stop it first (pkill -TERM -g <its process group>)" >&2
  exit 1
fi
mkdir -p artifacts/entity-learning/control-v14 artifacts/entity-learning/main-v14
echo "$(date '+%H:%M') control-v14 starting (about 15-25 minutes)"
scripts/run-entity-learning-v1.sh train control-v14 --processes "$PROCESSES" \
  2>&1 | tee -a artifacts/entity-learning/control-v14/train.log
scripts/run-entity-learning-v1.sh control-check control-v14
nohup caffeinate -i scripts/run-entity-learning-v1.sh train main-v14 --processes "$PROCESSES" \
  >> artifacts/entity-learning/main-v14/train.log 2>&1 &
echo "$(date '+%H:%M') main-v14 started: pid $!, process group $(ps -o pgid= -p $! | tr -d ' ')"
echo "Stop it with: pkill -TERM -g $(ps -o pgid= -p $! | tr -d ' ')"
