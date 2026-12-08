#!/bin/bash
# Start main-v15 (docs/entity-learning-v15.md): first the short live check control-v15,
# then main-v15 in the background, only if the check passes. Run it after main-v14 has
# stopped (the Mac has no room for both), and after `git pull` (not while main-v14 is
# running: its workers would load the new code). If the check fails, main-v14 resumes
# from its last saved round instead, so the Mac is not left idle. Detached, so closing
# the terminal is safe:
#   nohup caffeinate -i scripts/start-entity-v15.sh >> artifacts/entity-learning/start-v15.log 2>&1 &
# Progress: tail -f artifacts/entity-learning/start-v15.log, then
#           tail -f artifacts/entity-learning/main-v15/train.log
set -euo pipefail
cd "$(dirname "$0")/.."
PROCESSES="${PROCESSES:-10}"
V14="spireshift.entity_training train main-v14"
LOG=artifacts/entity-learning/main-v14/train.log
for _ in $(seq 1 60); do
  pgrep -f "$V14" >/dev/null || break
  echo "$(date '+%H:%M') waiting for main-v14 to stop"
  sleep 5
done
if pgrep -f "$V14" >/dev/null; then
  echo "main-v14 is still running; stop it first (pkill -TERM -g <its process group>)" >&2
  exit 1
fi
resume_v14() {
  echo "$(date '+%H:%M') control-v15 did not pass; main-v14 resumes from its last saved round"
  nohup caffeinate -i scripts/run-entity-learning-v1.sh train main-v14 --processes "$PROCESSES" \
    >> "$LOG" 2>&1 &
  exit 1
}
mkdir -p artifacts/entity-learning/control-v15 artifacts/entity-learning/main-v15
echo "$(date '+%H:%M') control-v15 starting (about 15-25 minutes)"
scripts/run-entity-learning-v1.sh train control-v15 --processes "$PROCESSES" \
  2>&1 | tee -a artifacts/entity-learning/control-v15/train.log || resume_v14
scripts/run-entity-learning-v1.sh control-check control-v15 || resume_v14
nohup caffeinate -i scripts/run-entity-learning-v1.sh train main-v15 --processes "$PROCESSES" \
  >> artifacts/entity-learning/main-v15/train.log 2>&1 &
echo "$(date '+%H:%M') main-v15 started: pid $!, process group $(ps -o pgid= -p $! | tr -d ' ')"
echo "Stop it with: pkill -TERM -g $(ps -o pgid= -p $! | tr -d ' ')"
