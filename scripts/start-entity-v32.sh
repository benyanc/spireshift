#!/bin/bash
# Start main-v32 (docs/entity-learning-v32.md): the short live check control-v32, then
# main-v32 in the background, only if the check passes. main-v32 starts from main-v31's
# latest finished round, so main-v31 must be stopped first (the Mac has no
# room for two); main-v31 stays whole. Run it after `git pull`. Detached:
#   nohup caffeinate -i scripts/start-entity-v32.sh >> artifacts/entity-learning/start-v32.log 2>&1 &
# Progress: tail -f artifacts/entity-learning/start-v32.log, then
#           tail -f artifacts/entity-learning/main-v32/train.log
set -euo pipefail
cd "$(dirname "$0")/.."
PROCESSES="${PROCESSES:-10}"
if pgrep -f "spireshift.entity_training train" >/dev/null; then
  echo "$(date '+%F %H:%M') another entity run is still running; stop it first" >&2
  exit 1
fi
mkdir -p artifacts/entity-learning/control-v32 artifacts/entity-learning/main-v32
echo "$(date '+%F %H:%M') control-v32 starting (a few minutes)"
if ! scripts/run-entity-learning-v1.sh train control-v32 --processes "$PROCESSES" \
  2>&1 | tee -a artifacts/entity-learning/control-v32/train.log; then
  echo "$(date '+%F %H:%M') control-v32 did not finish; main-v32 was not started" >&2
  exit 1
fi
if ! scripts/run-entity-learning-v1.sh control-check control-v32; then
  echo "$(date '+%F %H:%M') control-v32 did not pass; main-v32 was not started" >&2
  exit 1
fi
nohup caffeinate -i scripts/run-entity-learning-v1.sh train main-v32 --processes "$PROCESSES" \
  >> artifacts/entity-learning/main-v32/train.log 2>&1 &
echo "$(date '+%F %H:%M') main-v32 started: pid $!, process group $(ps -o pgid= -p $! | tr -d ' ')"
echo "Stop it with: pkill -TERM -g $(ps -o pgid= -p $! | tr -d ' ')"
