#!/bin/bash
# Start main-v29 (docs/entity-learning-v29.md): the short live check control-v29, then
# main-v29 in the background, only if the check passes. main-v29 starts from main-v28's
# latest finished round, so main-v28 must have stopped (it is; the Mac has no room for two
# runs) and stays whole. Run it after `git pull`. Detached:
#   nohup caffeinate -i scripts/start-entity-v29.sh >> artifacts/entity-learning/start-v29.log 2>&1 &
# Progress: tail -f artifacts/entity-learning/start-v29.log, then
#           tail -f artifacts/entity-learning/main-v29/train.log
set -euo pipefail
cd "$(dirname "$0")/.."
PROCESSES="${PROCESSES:-10}"
if pgrep -f "spireshift.entity_training train" >/dev/null; then
  echo "$(date '+%F %H:%M') another entity run is still running; stop it first" >&2
  exit 1
fi
mkdir -p artifacts/entity-learning/control-v29 artifacts/entity-learning/main-v29
echo "$(date '+%F %H:%M') control-v29 starting (a few minutes)"
if ! scripts/run-entity-learning-v1.sh train control-v29 --processes "$PROCESSES" \
  2>&1 | tee -a artifacts/entity-learning/control-v29/train.log; then
  echo "$(date '+%F %H:%M') control-v29 did not finish; main-v29 was not started" >&2
  exit 1
fi
if ! scripts/run-entity-learning-v1.sh control-check control-v29; then
  echo "$(date '+%F %H:%M') control-v29 did not pass; main-v29 was not started" >&2
  exit 1
fi
nohup caffeinate -i scripts/run-entity-learning-v1.sh train main-v29 --processes "$PROCESSES" \
  >> artifacts/entity-learning/main-v29/train.log 2>&1 &
echo "$(date '+%F %H:%M') main-v29 started: pid $!, process group $(ps -o pgid= -p $! | tr -d ' ')"
echo "Stop it with: pkill -TERM -g $(ps -o pgid= -p $! | tr -d ' ')"
