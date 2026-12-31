#!/bin/bash
# Start main-v38 (docs/entity-learning-v38.md): the short live check control-v38, then
# main-v38 in the background, only if the check passes. main-v38 starts from main-v36's
# latest finished round, and main-v37 must be stopped first (the Mac has no
# room for two); both stay whole. Run it after `git pull`. Detached:
#   nohup caffeinate -i scripts/start-entity-v38.sh >> artifacts/entity-learning/start-v38.log 2>&1 &
# Progress: tail -f artifacts/entity-learning/start-v38.log, then
#           tail -f artifacts/entity-learning/main-v38/train.log
set -euo pipefail
cd "$(dirname "$0")/.."
PROCESSES="${PROCESSES:-10}"
if pgrep -f "spireshift.entity_training train" >/dev/null; then
  echo "$(date '+%F %H:%M') another entity run is still running; stop it first" >&2
  exit 1
fi
mkdir -p artifacts/entity-learning/control-v38 artifacts/entity-learning/main-v38
echo "$(date '+%F %H:%M') control-v38 starting (a few minutes)"
if ! scripts/run-entity-learning-v1.sh train control-v38 --processes "$PROCESSES" \
  2>&1 | tee -a artifacts/entity-learning/control-v38/train.log; then
  echo "$(date '+%F %H:%M') control-v38 did not finish; main-v38 was not started" >&2
  exit 1
fi
if ! scripts/run-entity-learning-v1.sh control-check control-v38; then
  echo "$(date '+%F %H:%M') control-v38 did not pass; main-v38 was not started" >&2
  exit 1
fi
nohup caffeinate -i scripts/run-entity-learning-v1.sh train main-v38 --processes "$PROCESSES" \
  >> artifacts/entity-learning/main-v38/train.log 2>&1 &
echo "$(date '+%F %H:%M') main-v38 started: pid $!, process group $(ps -o pgid= -p $! | tr -d ' ')"
echo "Stop it with: pkill -TERM -g $(ps -o pgid= -p $! | tr -d ' ')"
