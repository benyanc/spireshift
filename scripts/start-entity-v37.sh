#!/bin/bash
# Start main-v37 (docs/entity-learning-v37.md): the short live check control-v37, then
# main-v37 in the background, only if the check passes. main-v37 starts from main-v36's
# latest finished round, so main-v36 must be stopped first (the Mac has no
# room for two); main-v36 stays whole. Run it after `git pull`. Detached:
#   nohup caffeinate -i scripts/start-entity-v37.sh >> artifacts/entity-learning/start-v37.log 2>&1 &
# Progress: tail -f artifacts/entity-learning/start-v37.log, then
#           tail -f artifacts/entity-learning/main-v37/train.log
set -euo pipefail
cd "$(dirname "$0")/.."
PROCESSES="${PROCESSES:-10}"
if pgrep -f "spireshift.entity_training train" >/dev/null; then
  echo "$(date '+%F %H:%M') another entity run is still running; stop it first" >&2
  exit 1
fi
mkdir -p artifacts/entity-learning/control-v37 artifacts/entity-learning/main-v37
echo "$(date '+%F %H:%M') control-v37 starting (a few minutes)"
if ! scripts/run-entity-learning-v1.sh train control-v37 --processes "$PROCESSES" \
  2>&1 | tee -a artifacts/entity-learning/control-v37/train.log; then
  echo "$(date '+%F %H:%M') control-v37 did not finish; main-v37 was not started" >&2
  exit 1
fi
if ! scripts/run-entity-learning-v1.sh control-check control-v37; then
  echo "$(date '+%F %H:%M') control-v37 did not pass; main-v37 was not started" >&2
  exit 1
fi
nohup caffeinate -i scripts/run-entity-learning-v1.sh train main-v37 --processes "$PROCESSES" \
  >> artifacts/entity-learning/main-v37/train.log 2>&1 &
echo "$(date '+%F %H:%M') main-v37 started: pid $!, process group $(ps -o pgid= -p $! | tr -d ' ')"
echo "Stop it with: pkill -TERM -g $(ps -o pgid= -p $! | tr -d ' ')"
