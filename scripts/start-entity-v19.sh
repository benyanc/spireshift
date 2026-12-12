#!/bin/bash
# Start main-v19 (docs/entity-learning-v19.md): first the short live check control-v19,
# then main-v19 in the background, only if the check passes. Run it after main-v18 has
# stopped (the Mac has no room for both), and after `git pull` (not while main-v18 is
# running: its workers would load the new code). If the check fails, main-v18 resumes
# from its last saved round instead, so the Mac is not left idle. Detached, so closing
# the terminal is safe:
#   nohup caffeinate -i scripts/start-entity-v19.sh >> artifacts/entity-learning/start-v19.log 2>&1 &
# Progress: tail -f artifacts/entity-learning/start-v19.log, then
#           tail -f artifacts/entity-learning/main-v19/train.log
set -euo pipefail
cd "$(dirname "$0")/.."
PROCESSES="${PROCESSES:-10}"
V18="spireshift.entity_training train main-v18"
LOG=artifacts/entity-learning/main-v18/train.log
for _ in $(seq 1 60); do
  pgrep -f "$V18" >/dev/null || break
  echo "$(date '+%H:%M') waiting for main-v18 to stop"
  sleep 5
done
if pgrep -f "$V18" >/dev/null; then
  echo "main-v18 is still running; stop it first (pkill -TERM -g <its process group>)" >&2
  exit 1
fi
resume_v18() {
  echo "$(date '+%H:%M') control-v19 did not pass; main-v18 resumes from its last saved round"
  nohup caffeinate -i scripts/run-entity-learning-v1.sh train main-v18 --processes "$PROCESSES" \
    >> "$LOG" 2>&1 &
  exit 1
}
mkdir -p artifacts/entity-learning/control-v19 artifacts/entity-learning/main-v19
echo "$(date '+%H:%M') control-v19 starting (about 20-40 minutes)"
scripts/run-entity-learning-v1.sh train control-v19 --processes "$PROCESSES" \
  2>&1 | tee -a artifacts/entity-learning/control-v19/train.log || resume_v18
scripts/run-entity-learning-v1.sh control-check control-v19 || resume_v18
nohup caffeinate -i scripts/run-entity-learning-v1.sh train main-v19 --processes "$PROCESSES" \
  >> artifacts/entity-learning/main-v19/train.log 2>&1 &
echo "$(date '+%H:%M') main-v19 started: pid $!, process group $(ps -o pgid= -p $! | tr -d ' ')"
echo "Stop it with: pkill -TERM -g $(ps -o pgid= -p $! | tr -d ' ')"
