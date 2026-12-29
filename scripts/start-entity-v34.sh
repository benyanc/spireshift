#!/bin/bash
# Start main-v34 (docs/entity-learning-v34.md): the short live check control-v34, then
# main-v34 in the background, only if the check passes. main-v34 starts from main-v33's
# latest finished round, so main-v33 must be stopped first (the Mac has no
# room for two); main-v33 stays whole. Run it after `git pull`. Detached:
#   nohup caffeinate -i scripts/start-entity-v34.sh >> artifacts/entity-learning/start-v34.log 2>&1 &
# Progress: tail -f artifacts/entity-learning/start-v34.log, then
#           tail -f artifacts/entity-learning/main-v34/train.log
set -euo pipefail
cd "$(dirname "$0")/.."
PROCESSES="${PROCESSES:-10}"
if pgrep -f "spireshift.entity_training train" >/dev/null; then
  echo "$(date '+%F %H:%M') another entity run is still running; stop it first" >&2
  exit 1
fi
mkdir -p artifacts/entity-learning/control-v34 artifacts/entity-learning/main-v34
echo "$(date '+%F %H:%M') control-v34 starting (a few minutes)"
if ! scripts/run-entity-learning-v1.sh train control-v34 --processes "$PROCESSES" \
  2>&1 | tee -a artifacts/entity-learning/control-v34/train.log; then
  echo "$(date '+%F %H:%M') control-v34 did not finish; main-v34 was not started" >&2
  exit 1
fi
if ! scripts/run-entity-learning-v1.sh control-check control-v34; then
  echo "$(date '+%F %H:%M') control-v34 did not pass; main-v34 was not started" >&2
  exit 1
fi
nohup caffeinate -i scripts/run-entity-learning-v1.sh train main-v34 --processes "$PROCESSES" \
  >> artifacts/entity-learning/main-v34/train.log 2>&1 &
echo "$(date '+%F %H:%M') main-v34 started: pid $!, process group $(ps -o pgid= -p $! | tr -d ' ')"
echo "Stop it with: pkill -TERM -g $(ps -o pgid= -p $! | tr -d ' ')"
