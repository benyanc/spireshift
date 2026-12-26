#!/bin/bash
# Start main-v31 (docs/entity-learning-v31.md): the short live check control-v31, then
# main-v31 in the background, only if the check passes. main-v31 starts from main-v29's
# latest finished round, as main-v30 did, so no other run may be training (the Mac has no
# room for two); main-v29 and main-v30 stay whole. Run it after `git pull`. Detached:
#   nohup caffeinate -i scripts/start-entity-v31.sh >> artifacts/entity-learning/start-v31.log 2>&1 &
# Progress: tail -f artifacts/entity-learning/start-v31.log, then
#           tail -f artifacts/entity-learning/main-v31/train.log
set -euo pipefail
cd "$(dirname "$0")/.."
PROCESSES="${PROCESSES:-10}"
if pgrep -f "spireshift.entity_training train" >/dev/null; then
  echo "$(date '+%F %H:%M') another entity run is still running; stop it first" >&2
  exit 1
fi
mkdir -p artifacts/entity-learning/control-v31 artifacts/entity-learning/main-v31
echo "$(date '+%F %H:%M') control-v31 starting (a few minutes)"
if ! scripts/run-entity-learning-v1.sh train control-v31 --processes "$PROCESSES" \
  2>&1 | tee -a artifacts/entity-learning/control-v31/train.log; then
  echo "$(date '+%F %H:%M') control-v31 did not finish; main-v31 was not started" >&2
  exit 1
fi
if ! scripts/run-entity-learning-v1.sh control-check control-v31; then
  echo "$(date '+%F %H:%M') control-v31 did not pass; main-v31 was not started" >&2
  exit 1
fi
nohup caffeinate -i scripts/run-entity-learning-v1.sh train main-v31 --processes "$PROCESSES" \
  >> artifacts/entity-learning/main-v31/train.log 2>&1 &
echo "$(date '+%F %H:%M') main-v31 started: pid $!, process group $(ps -o pgid= -p $! | tr -d ' ')"
echo "Stop it with: pkill -TERM -g $(ps -o pgid= -p $! | tr -d ' ')"
