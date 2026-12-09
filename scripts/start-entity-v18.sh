#!/bin/bash
# Start main-v18 (docs/entity-learning-v18.md): first the short live check control-v18,
# then main-v18 in the background, only if the check passes. Run it after main-v17 has
# stopped (the Mac has no room for both), and after `git pull` (not while main-v17 is
# running: its workers would load the new code). If the check fails, main-v17 resumes
# from its last saved round instead, so the Mac is not left idle. Detached, so closing
# the terminal is safe:
#   nohup caffeinate -i scripts/start-entity-v18.sh >> artifacts/entity-learning/start-v18.log 2>&1 &
# Progress: tail -f artifacts/entity-learning/start-v18.log, then
#           tail -f artifacts/entity-learning/main-v18/train.log
set -euo pipefail
cd "$(dirname "$0")/.."
PROCESSES="${PROCESSES:-10}"
V17="spireshift.entity_training train main-v17"
LOG=artifacts/entity-learning/main-v17/train.log
for _ in $(seq 1 60); do
  pgrep -f "$V17" >/dev/null || break
  echo "$(date '+%H:%M') waiting for main-v17 to stop"
  sleep 5
done
if pgrep -f "$V17" >/dev/null; then
  echo "main-v17 is still running; stop it first (pkill -TERM -g <its process group>)" >&2
  exit 1
fi
resume_v17() {
  echo "$(date '+%H:%M') control-v18 did not pass; main-v17 resumes from its last saved round"
  nohup caffeinate -i scripts/run-entity-learning-v1.sh train main-v17 --processes "$PROCESSES" \
    >> "$LOG" 2>&1 &
  exit 1
}
mkdir -p artifacts/entity-learning/control-v18 artifacts/entity-learning/main-v18
echo "$(date '+%H:%M') control-v18 starting (about 20-30 minutes)"
scripts/run-entity-learning-v1.sh train control-v18 --processes "$PROCESSES" \
  2>&1 | tee -a artifacts/entity-learning/control-v18/train.log || resume_v17
scripts/run-entity-learning-v1.sh control-check control-v18 || resume_v17
nohup caffeinate -i scripts/run-entity-learning-v1.sh train main-v18 --processes "$PROCESSES" \
  >> artifacts/entity-learning/main-v18/train.log 2>&1 &
echo "$(date '+%H:%M') main-v18 started: pid $!, process group $(ps -o pgid= -p $! | tr -d ' ')"
echo "Stop it with: pkill -TERM -g $(ps -o pgid= -p $! | tr -d ' ')"
