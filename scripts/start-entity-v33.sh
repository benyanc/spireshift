#!/bin/bash
# Start main-v33 (docs/entity-learning-v33.md): the short live check control-v33, then
# main-v33 in the background, only if the check passes. main-v33 starts from main-v32's
# latest finished round, so main-v32 must be stopped first (the Mac has no
# room for two); main-v32 stays whole. Run it after `git pull`. Detached:
#   nohup caffeinate -i scripts/start-entity-v33.sh >> artifacts/entity-learning/start-v33.log 2>&1 &
# Progress: tail -f artifacts/entity-learning/start-v33.log, then
#           tail -f artifacts/entity-learning/main-v33/train.log
set -euo pipefail
cd "$(dirname "$0")/.."
PROCESSES="${PROCESSES:-10}"
if pgrep -f "spireshift.entity_training train" >/dev/null; then
  echo "$(date '+%F %H:%M') another entity run is still running; stop it first" >&2
  exit 1
fi
mkdir -p artifacts/entity-learning/control-v33 artifacts/entity-learning/main-v33
echo "$(date '+%F %H:%M') control-v33 starting (a few minutes)"
if ! scripts/run-entity-learning-v1.sh train control-v33 --processes "$PROCESSES" \
  2>&1 | tee -a artifacts/entity-learning/control-v33/train.log; then
  echo "$(date '+%F %H:%M') control-v33 did not finish; main-v33 was not started" >&2
  exit 1
fi
if ! scripts/run-entity-learning-v1.sh control-check control-v33; then
  echo "$(date '+%F %H:%M') control-v33 did not pass; main-v33 was not started" >&2
  exit 1
fi
nohup caffeinate -i scripts/run-entity-learning-v1.sh train main-v33 --processes "$PROCESSES" \
  >> artifacts/entity-learning/main-v33/train.log 2>&1 &
echo "$(date '+%F %H:%M') main-v33 started: pid $!, process group $(ps -o pgid= -p $! | tr -d ' ')"
echo "Stop it with: pkill -TERM -g $(ps -o pgid= -p $! | tr -d ' ')"
