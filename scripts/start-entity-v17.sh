#!/bin/bash
# Start main-v17 (docs/entity-learning-v17.md): first the short live check control-v17,
# then main-v17 in the background, only if the check passes. Run it after main-v16 has
# stopped (the Mac has no room for both), and after `git pull` (not while main-v16 is
# running: its workers would load the new code). If the check fails, main-v16 resumes
# from its last saved round instead, so the Mac is not left idle. Detached, so closing
# the terminal is safe:
#   nohup caffeinate -i scripts/start-entity-v17.sh >> artifacts/entity-learning/start-v17.log 2>&1 &
# Progress: tail -f artifacts/entity-learning/start-v17.log, then
#           tail -f artifacts/entity-learning/main-v17/train.log
set -euo pipefail
cd "$(dirname "$0")/.."
PROCESSES="${PROCESSES:-10}"
V16="spireshift.entity_training train main-v16"
LOG=artifacts/entity-learning/main-v16/train.log
for _ in $(seq 1 60); do
  pgrep -f "$V16" >/dev/null || break
  echo "$(date '+%H:%M') waiting for main-v16 to stop"
  sleep 5
done
if pgrep -f "$V16" >/dev/null; then
  echo "main-v16 is still running; stop it first (pkill -TERM -g <its process group>)" >&2
  exit 1
fi
resume_v16() {
  echo "$(date '+%H:%M') control-v17 did not pass; main-v16 resumes from its last saved round"
  nohup caffeinate -i scripts/run-entity-learning-v1.sh train main-v16 --processes "$PROCESSES" \
    >> "$LOG" 2>&1 &
  exit 1
}
mkdir -p artifacts/entity-learning/control-v17 artifacts/entity-learning/main-v17
echo "$(date '+%H:%M') control-v17 starting (about 20-30 minutes)"
scripts/run-entity-learning-v1.sh train control-v17 --processes "$PROCESSES" \
  2>&1 | tee -a artifacts/entity-learning/control-v17/train.log || resume_v16
scripts/run-entity-learning-v1.sh control-check control-v17 || resume_v16
nohup caffeinate -i scripts/run-entity-learning-v1.sh train main-v17 --processes "$PROCESSES" \
  >> artifacts/entity-learning/main-v17/train.log 2>&1 &
echo "$(date '+%H:%M') main-v17 started: pid $!, process group $(ps -o pgid= -p $! | tr -d ' ')"
echo "Stop it with: pkill -TERM -g $(ps -o pgid= -p $! | tr -d ' ')"
