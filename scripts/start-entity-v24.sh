#!/bin/bash
# Start main-v24 (docs/entity-learning-v24.md): first the short live check control-v24,
# then main-v24 in the background, only if the check passes. main-v24 continues from
# main-v23's latest saved round, so main-v23 must have stopped first (the Mac has no room
# for both). Run it after `git pull`. Detached, so closing the terminal is safe:
#   nohup caffeinate -i scripts/start-entity-v24.sh >> artifacts/entity-learning/start-v24.log 2>&1 &
# With STOP_V23=1 it first asks main-v23 to stop after the round now playing (its
# tuning.json "stop_after_round": true), waits (without a time limit) for it to stop
# cleanly, and starts nothing after any other stop. In that mode, if control-v24 fails,
# main-v23 is resumed (it continues from its saved round) so the machine is not left idle.
# Progress: tail -f artifacts/entity-learning/start-v24.log, then
#           tail -f artifacts/entity-learning/main-v24/train.log
set -euo pipefail
cd "$(dirname "$0")/.."
PROCESSES="${PROCESSES:-10}"
V23="spireshift.entity_training train main-v23"
V23_AREA=artifacts/entity-learning/main-v23
if [ -n "${STOP_V23:-}" ]; then
  # pgrep exits 1 only when it looked and found nothing; any other failure (e.g. it
  # could not read the process list during a logout) counts as still running.
  v23_running() { pgrep -f "$V23" >/dev/null; [ $? -ne 1 ]; }
  before=$(python3 -c "import json; print(len(json.load(open('$V23_AREA/progress.json'))['rounds']))")
  if v23_running; then
    python3 - "$V23_AREA/tuning.json" <<'PY'
import json, os, sys
path = sys.argv[1]
doc = json.load(open(path))
doc["stop_after_round"] = True
tmp = path + ".v24.tmp"
with open(tmp, "w") as f:
    json.dump(doc, f, indent=1)
    f.write("\n")
os.replace(tmp, path)
PY
    echo "$(date '+%F %H:%M') asked main-v23 to stop after the round now playing (saved: $before)"
    while v23_running; do sleep 60; done
  fi
  if ! python3 - "$before" <<'PY'
import json, sys
p = json.load(open("artifacts/entity-learning/main-v23/progress.json"))
stops = p.get("stops") or []
n = len(p["rounds"])
ok = n >= int(sys.argv[1]) and stops and stops[-1]["after_round"] == n
sys.exit(0 if ok else 1)
PY
  then
    echo "$(date '+%F %H:%M') main-v23 did not stop cleanly after a round; main-v24 was not started" >&2
    exit 1
  fi
  echo "$(date '+%F %H:%M') main-v23 stopped after round $(python3 -c "import json; print(len(json.load(open('$V23_AREA/progress.json'))['rounds']))")"
fi
for _ in $(seq 1 60); do
  pgrep -f "$V23" >/dev/null || break
  echo "$(date '+%H:%M') waiting for main-v23 to stop"
  sleep 5
done
if pgrep -f "$V23" >/dev/null; then
  echo "main-v23 is still running; stop it first (pkill -TERM -g <its process group>)" >&2
  exit 1
fi
resume_v23() {
  if [ -n "${STOP_V23:-}" ]; then
    nohup caffeinate -i scripts/run-entity-learning-v1.sh train main-v23 --processes "$PROCESSES" \
      >> "$V23_AREA/train.log" 2>&1 &
    echo "$(date '+%H:%M') main-v23 resumed instead: process group $(ps -o pgid= -p $! | tr -d ' ')" >&2
  fi
}
mkdir -p artifacts/entity-learning/control-v24 artifacts/entity-learning/main-v24
echo "$(date '+%H:%M') control-v24 starting (a few minutes)"
if ! scripts/run-entity-learning-v1.sh train control-v24 --processes "$PROCESSES" \
  2>&1 | tee -a artifacts/entity-learning/control-v24/train.log; then
  echo "$(date '+%H:%M') control-v24 did not finish; main-v24 was not started" >&2
  resume_v23
  exit 1
fi
if ! scripts/run-entity-learning-v1.sh control-check control-v24; then
  echo "$(date '+%H:%M') control-v24 did not pass; main-v24 was not started" >&2
  resume_v23
  exit 1
fi
nohup caffeinate -i scripts/run-entity-learning-v1.sh train main-v24 --processes "$PROCESSES" \
  >> artifacts/entity-learning/main-v24/train.log 2>&1 &
echo "$(date '+%H:%M') main-v24 started: pid $!, process group $(ps -o pgid= -p $! | tr -d ' ')"
echo "Stop it with: pkill -TERM -g $(ps -o pgid= -p $! | tr -d ' ')"
