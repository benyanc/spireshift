#!/bin/bash
# Start main-v23 (docs/entity-learning-v23.md): first the short live check control-v23,
# then main-v23 in the background, only if the check passes. main-v23 continues from
# main-v22's latest saved round, so main-v22 must have stopped first (the Mac has no room
# for both). Run it after `git pull`. Detached, so closing the terminal is safe:
#   nohup caffeinate -i scripts/start-entity-v23.sh >> artifacts/entity-learning/start-v23.log 2>&1 &
# With AFTER_V22_ROUND=N it waits (without a time limit) for main-v22 to stop, and starts
# only if main-v22 stopped cleanly after exactly round N (tuning.json stop_after_round);
# any other stop starts nothing. In that mode, if control-v23 fails, main-v22 is resumed
# (it continues from its saved round 20) so the machine is not left idle.
# Progress: tail -f artifacts/entity-learning/start-v23.log, then
#           tail -f artifacts/entity-learning/main-v23/train.log
set -euo pipefail
cd "$(dirname "$0")/.."
PROCESSES="${PROCESSES:-10}"
V22="spireshift.entity_training train main-v22"
if [ -n "${AFTER_V22_ROUND:-}" ]; then
  echo "$(date '+%H:%M') waiting for main-v22 to stop after round $AFTER_V22_ROUND"
  # pgrep exits 1 only when it looked and found nothing; any other failure (e.g. it
  # could not read the process list during a logout) counts as still running.
  v22_running() { pgrep -f "$V22" >/dev/null; [ $? -ne 1 ]; }
  while v22_running; do sleep 60; done
  if ! python3 - "$AFTER_V22_ROUND" <<'PY'
import json, sys
p = json.load(open("artifacts/entity-learning/main-v22/progress.json"))
want = int(sys.argv[1])
stops = p.get("stops") or []
ok = len(p["rounds"]) == want and stops and stops[-1]["after_round"] == want
sys.exit(0 if ok else 1)
PY
  then
    echo "$(date '+%H:%M') main-v22 did not stop cleanly after round $AFTER_V22_ROUND; main-v23 was not started" >&2
    exit 1
  fi
fi
for _ in $(seq 1 60); do
  pgrep -f "$V22" >/dev/null || break
  echo "$(date '+%H:%M') waiting for main-v22 to stop"
  sleep 5
done
if pgrep -f "$V22" >/dev/null; then
  echo "main-v22 is still running; stop it first (pkill -TERM -g <its process group>)" >&2
  exit 1
fi
resume_v22() {
  if [ -n "${AFTER_V22_ROUND:-}" ]; then
    nohup caffeinate -i scripts/run-entity-learning-v1.sh train main-v22 --processes "$PROCESSES" \
      >> artifacts/entity-learning/main-v22/train.log 2>&1 &
    echo "$(date '+%H:%M') main-v22 resumed instead: process group $(ps -o pgid= -p $! | tr -d ' ')" >&2
  fi
}
mkdir -p artifacts/entity-learning/control-v23 artifacts/entity-learning/main-v23
echo "$(date '+%H:%M') control-v23 starting (a few minutes)"
if ! scripts/run-entity-learning-v1.sh train control-v23 --processes "$PROCESSES" \
  2>&1 | tee -a artifacts/entity-learning/control-v23/train.log; then
  echo "$(date '+%H:%M') control-v23 did not finish; main-v23 was not started" >&2
  resume_v22
  exit 1
fi
if ! scripts/run-entity-learning-v1.sh control-check control-v23; then
  echo "$(date '+%H:%M') control-v23 did not pass; main-v23 was not started" >&2
  resume_v22
  exit 1
fi
nohup caffeinate -i scripts/run-entity-learning-v1.sh train main-v23 --processes "$PROCESSES" \
  >> artifacts/entity-learning/main-v23/train.log 2>&1 &
echo "$(date '+%H:%M') main-v23 started: pid $!, process group $(ps -o pgid= -p $! | tr -d ' ')"
echo "Stop it with: pkill -TERM -g $(ps -o pgid= -p $! | tr -d ' ')"
