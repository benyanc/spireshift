#!/bin/bash
# Start main-v39 (docs/entity-learning-v39.md): the short live check control-v39, then
# main-v39 in the background, only if the check passes. main-v39 starts from main-v38's
# latest finished round, and main-v38 must be stopped first (the Mac has no
# room for two); both stay whole. Run it after `git pull`. Detached:
#   nohup caffeinate -i scripts/start-entity-v39.sh >> artifacts/entity-learning/start-v39.log 2>&1 &
# Progress: tail -f artifacts/entity-learning/start-v39.log, then
#           tail -f artifacts/entity-learning/main-v39/train.log
set -euo pipefail
cd "$(dirname "$0")/.."
PROCESSES="${PROCESSES:-10}"
if pgrep -f "spireshift.entity_training train" >/dev/null; then
  echo "$(date '+%F %H:%M') another entity run is still running; stop it first" >&2
  exit 1
fi
mkdir -p artifacts/entity-learning/control-v39 artifacts/entity-learning/main-v39
echo "$(date '+%F %H:%M') control-v39 starting (a few minutes)"
if ! scripts/run-entity-learning-v1.sh train control-v39 --processes "$PROCESSES" \
  2>&1 | tee -a artifacts/entity-learning/control-v39/train.log; then
  echo "$(date '+%F %H:%M') control-v39 did not finish; main-v39 was not started" >&2
  exit 1
fi
if ! scripts/run-entity-learning-v1.sh control-check control-v39; then
  echo "$(date '+%F %H:%M') control-v39 did not pass; main-v39 was not started" >&2
  exit 1
fi
nohup caffeinate -i scripts/run-entity-learning-v1.sh train main-v39 --processes "$PROCESSES" \
  >> artifacts/entity-learning/main-v39/train.log 2>&1 &
echo "$(date '+%F %H:%M') main-v39 started: pid $!, process group $(ps -o pgid= -p $! | tr -d ' ')"
echo "Stop it with: pkill -TERM -g $(ps -o pgid= -p $! | tr -d ' ')"
