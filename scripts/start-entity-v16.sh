#!/bin/bash
# Start main-v16 (docs/entity-learning-v16.md): first the short live check control-v16,
# then main-v16 in the background, only if the check passes. Run it after main-v15 has
# stopped (the Mac has no room for both), and after `git pull` (not while main-v15 is
# running: its workers would load the new code). If the check fails, main-v15 resumes
# from its last saved round instead, so the Mac is not left idle. Detached, so closing
# the terminal is safe:
#   nohup caffeinate -i scripts/start-entity-v16.sh >> artifacts/entity-learning/start-v16.log 2>&1 &
# Progress: tail -f artifacts/entity-learning/start-v16.log, then
#           tail -f artifacts/entity-learning/main-v16/train.log
set -euo pipefail
cd "$(dirname "$0")/.."
PROCESSES="${PROCESSES:-10}"
V15="spireshift.entity_training train main-v15"
LOG=artifacts/entity-learning/main-v15/train.log
for _ in $(seq 1 60); do
  pgrep -f "$V15" >/dev/null || break
  echo "$(date '+%H:%M') waiting for main-v15 to stop"
  sleep 5
done
if pgrep -f "$V15" >/dev/null; then
  echo "main-v15 is still running; stop it first (pkill -TERM -g <its process group>)" >&2
  exit 1
fi
resume_v15() {
  echo "$(date '+%H:%M') control-v16 did not pass; main-v15 resumes from its last saved round"
  nohup caffeinate -i scripts/run-entity-learning-v1.sh train main-v15 --processes "$PROCESSES" \
    >> "$LOG" 2>&1 &
  exit 1
}
mkdir -p artifacts/entity-learning/control-v16 artifacts/entity-learning/main-v16
echo "$(date '+%H:%M') control-v16 starting (about 15-25 minutes)"
scripts/run-entity-learning-v1.sh train control-v16 --processes "$PROCESSES" \
  2>&1 | tee -a artifacts/entity-learning/control-v16/train.log || resume_v15
scripts/run-entity-learning-v1.sh control-check control-v16 || resume_v15
nohup caffeinate -i scripts/run-entity-learning-v1.sh train main-v16 --processes "$PROCESSES" \
  >> artifacts/entity-learning/main-v16/train.log 2>&1 &
echo "$(date '+%H:%M') main-v16 started: pid $!, process group $(ps -o pgid= -p $! | tr -d ' ')"
echo "Stop it with: pkill -TERM -g $(ps -o pgid= -p $! | tr -d ' ')"
