#!/bin/bash
# Start main-v28 (docs/entity-learning-v28.md): the short live check control-v28, then
# main-v28 in the background, only if the check passes. main-v28 starts from main-v24's
# round-40 weights files with main-v27's round-16 critic, so main-v27 must have stopped
# (it is; the Mac has no room for two runs). Run it after `git pull`. Detached:
#   nohup caffeinate -i scripts/start-entity-v28.sh >> artifacts/entity-learning/start-v28.log 2>&1 &
# Progress: tail -f artifacts/entity-learning/start-v28.log, then
#           tail -f artifacts/entity-learning/main-v28/train.log
set -euo pipefail
cd "$(dirname "$0")/.."
PROCESSES="${PROCESSES:-10}"
if pgrep -f "spireshift.entity_training train" >/dev/null; then
  echo "$(date '+%F %H:%M') another entity run is still running; stop it first" >&2
  exit 1
fi
mkdir -p artifacts/entity-learning/control-v28 artifacts/entity-learning/main-v28
echo "$(date '+%F %H:%M') control-v28 starting (a few minutes)"
if ! scripts/run-entity-learning-v1.sh train control-v28 --processes "$PROCESSES" \
  2>&1 | tee -a artifacts/entity-learning/control-v28/train.log; then
  echo "$(date '+%F %H:%M') control-v28 did not finish; main-v28 was not started" >&2
  exit 1
fi
if ! scripts/run-entity-learning-v1.sh control-check control-v28; then
  echo "$(date '+%F %H:%M') control-v28 did not pass; main-v28 was not started" >&2
  exit 1
fi
nohup caffeinate -i scripts/run-entity-learning-v1.sh train main-v28 --processes "$PROCESSES" \
  >> artifacts/entity-learning/main-v28/train.log 2>&1 &
echo "$(date '+%F %H:%M') main-v28 started: pid $!, process group $(ps -o pgid= -p $! | tr -d ' ')"
echo "Stop it with: pkill -TERM -g $(ps -o pgid= -p $! | tr -d ' ')"
