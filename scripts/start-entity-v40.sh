#!/bin/bash
# Start main-v40 (docs/entity-learning-v40.md): the short live check control-v40, then
# main-v40 in the background, only if the check passes. main-v40 starts from main-v39's
# latest finished round, and main-v39 must be stopped first (the Mac has no
# room for two); both stay whole. Run it after `git pull`. Detached:
#   nohup caffeinate -i scripts/start-entity-v40.sh >> artifacts/entity-learning/start-v40.log 2>&1 &
# Progress: tail -f artifacts/entity-learning/start-v40.log, then
#           tail -f artifacts/entity-learning/main-v40/train.log
set -euo pipefail
cd "$(dirname "$0")/.."
PROCESSES="${PROCESSES:-10}"
if pgrep -f "spireshift.entity_training train" >/dev/null; then
  echo "$(date '+%F %H:%M') another entity run is still running; stop it first" >&2
  exit 1
fi
mkdir -p artifacts/entity-learning/control-v40 artifacts/entity-learning/main-v40
echo "$(date '+%F %H:%M') control-v40 starting (a few minutes)"
if ! scripts/run-entity-learning-v1.sh train control-v40 --processes "$PROCESSES" \
  2>&1 | tee -a artifacts/entity-learning/control-v40/train.log; then
  echo "$(date '+%F %H:%M') control-v40 did not finish; main-v40 was not started" >&2
  exit 1
fi
if ! scripts/run-entity-learning-v1.sh control-check control-v40; then
  echo "$(date '+%F %H:%M') control-v40 did not pass; main-v40 was not started" >&2
  exit 1
fi
nohup caffeinate -i scripts/run-entity-learning-v1.sh train main-v40 --processes "$PROCESSES" \
  >> artifacts/entity-learning/main-v40/train.log 2>&1 &
echo "$(date '+%F %H:%M') main-v40 started: pid $!, process group $(ps -o pgid= -p $! | tr -d ' ')"
echo "Stop it with: pkill -TERM -g $(ps -o pgid= -p $! | tr -d ' ')"
