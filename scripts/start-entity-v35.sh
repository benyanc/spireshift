#!/bin/bash
# Start main-v35 (docs/entity-learning-v35.md): the short live check control-v35, then
# main-v35 in the background, only if the check passes. main-v35 starts from main-v34's
# latest finished round, so main-v34 must be stopped first (the Mac has no
# room for two); main-v34 stays whole. Run it after `git pull`. Detached:
#   nohup caffeinate -i scripts/start-entity-v35.sh >> artifacts/entity-learning/start-v35.log 2>&1 &
# Progress: tail -f artifacts/entity-learning/start-v35.log, then
#           tail -f artifacts/entity-learning/main-v35/train.log
set -euo pipefail
cd "$(dirname "$0")/.."
PROCESSES="${PROCESSES:-10}"
if pgrep -f "spireshift.entity_training train" >/dev/null; then
  echo "$(date '+%F %H:%M') another entity run is still running; stop it first" >&2
  exit 1
fi
mkdir -p artifacts/entity-learning/control-v35 artifacts/entity-learning/main-v35
echo "$(date '+%F %H:%M') control-v35 starting (a few minutes)"
if ! scripts/run-entity-learning-v1.sh train control-v35 --processes "$PROCESSES" \
  2>&1 | tee -a artifacts/entity-learning/control-v35/train.log; then
  echo "$(date '+%F %H:%M') control-v35 did not finish; main-v35 was not started" >&2
  exit 1
fi
if ! scripts/run-entity-learning-v1.sh control-check control-v35; then
  echo "$(date '+%F %H:%M') control-v35 did not pass; main-v35 was not started" >&2
  exit 1
fi
nohup caffeinate -i scripts/run-entity-learning-v1.sh train main-v35 --processes "$PROCESSES" \
  >> artifacts/entity-learning/main-v35/train.log 2>&1 &
echo "$(date '+%F %H:%M') main-v35 started: pid $!, process group $(ps -o pgid= -p $! | tr -d ' ')"
echo "Stop it with: pkill -TERM -g $(ps -o pgid= -p $! | tr -d ' ')"
