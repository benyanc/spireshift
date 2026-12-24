#!/bin/bash
# Start main-v30 (docs/entity-learning-v30.md): the short live check control-v30, then
# main-v30 in the background, only if the check passes. main-v30 starts from main-v29's
# latest finished round, so main-v29 must have stopped (the Mac has no room for two
# runs) and stays whole. Run it after `git pull`. Detached:
#   nohup caffeinate -i scripts/start-entity-v30.sh >> artifacts/entity-learning/start-v30.log 2>&1 &
# Progress: tail -f artifacts/entity-learning/start-v30.log, then
#           tail -f artifacts/entity-learning/main-v30/train.log
set -euo pipefail
cd "$(dirname "$0")/.."
PROCESSES="${PROCESSES:-10}"
if pgrep -f "spireshift.entity_training train" >/dev/null; then
  echo "$(date '+%F %H:%M') another entity run is still running; stop it first" >&2
  exit 1
fi
mkdir -p artifacts/entity-learning/control-v30 artifacts/entity-learning/main-v30
echo "$(date '+%F %H:%M') control-v30 starting (a few minutes)"
if ! scripts/run-entity-learning-v1.sh train control-v30 --processes "$PROCESSES" \
  2>&1 | tee -a artifacts/entity-learning/control-v30/train.log; then
  echo "$(date '+%F %H:%M') control-v30 did not finish; main-v30 was not started" >&2
  exit 1
fi
if ! scripts/run-entity-learning-v1.sh control-check control-v30; then
  echo "$(date '+%F %H:%M') control-v30 did not pass; main-v30 was not started" >&2
  exit 1
fi
nohup caffeinate -i scripts/run-entity-learning-v1.sh train main-v30 --processes "$PROCESSES" \
  >> artifacts/entity-learning/main-v30/train.log 2>&1 &
echo "$(date '+%F %H:%M') main-v30 started: pid $!, process group $(ps -o pgid= -p $! | tr -d ' ')"
echo "Stop it with: pkill -TERM -g $(ps -o pgid= -p $! | tr -d ' ')"
