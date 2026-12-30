#!/bin/bash
# Start main-v36 (docs/entity-learning-v36.md): the short live check control-v36, then
# main-v36 in the background, only if the check passes. main-v36 starts from main-v35's
# latest finished round, so main-v35 must be stopped first (the Mac has no
# room for two); main-v35 stays whole. Run it after `git pull`. Detached:
#   nohup caffeinate -i scripts/start-entity-v36.sh >> artifacts/entity-learning/start-v36.log 2>&1 &
# Progress: tail -f artifacts/entity-learning/start-v36.log, then
#           tail -f artifacts/entity-learning/main-v36/train.log
set -euo pipefail
cd "$(dirname "$0")/.."
PROCESSES="${PROCESSES:-10}"
if pgrep -f "spireshift.entity_training train" >/dev/null; then
  echo "$(date '+%F %H:%M') another entity run is still running; stop it first" >&2
  exit 1
fi
mkdir -p artifacts/entity-learning/control-v36 artifacts/entity-learning/main-v36
echo "$(date '+%F %H:%M') control-v36 starting (a few minutes)"
if ! scripts/run-entity-learning-v1.sh train control-v36 --processes "$PROCESSES" \
  2>&1 | tee -a artifacts/entity-learning/control-v36/train.log; then
  echo "$(date '+%F %H:%M') control-v36 did not finish; main-v36 was not started" >&2
  exit 1
fi
if ! scripts/run-entity-learning-v1.sh control-check control-v36; then
  echo "$(date '+%F %H:%M') control-v36 did not pass; main-v36 was not started" >&2
  exit 1
fi
nohup caffeinate -i scripts/run-entity-learning-v1.sh train main-v36 --processes "$PROCESSES" \
  >> artifacts/entity-learning/main-v36/train.log 2>&1 &
echo "$(date '+%F %H:%M') main-v36 started: pid $!, process group $(ps -o pgid= -p $! | tr -d ' ')"
echo "Stop it with: pkill -TERM -g $(ps -o pgid= -p $! | tr -d ' ')"
