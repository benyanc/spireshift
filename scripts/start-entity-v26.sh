#!/bin/bash
# Start main-v26 (docs/entity-learning-v26.md): first the short live check control-v26,
# then main-v26 in the background, only if the check passes. main-v26 continues from
# main-v25's latest saved round, so main-v25 must have stopped first (the Mac has no room
# for both). Run it after `git pull`. Detached, so closing the terminal is safe:
#   nohup caffeinate -i scripts/start-entity-v26.sh >> artifacts/entity-learning/start-v26.log 2>&1 &
# With STOP_V25=1 it first asks main-v25 to stop after the round now playing (its
# tuning.json "stop_after_round": true), waits (without a time limit) for it to stop
# cleanly, and starts nothing after any other stop. In that mode, if control-v26 fails,
# main-v25 is resumed (it continues from its saved round) so the machine is not left idle.
# Progress: tail -f artifacts/entity-learning/start-v26.log, then
#           tail -f artifacts/entity-learning/main-v26/train.log
set -euo pipefail
cd "$(dirname "$0")/.."
PROCESSES="${PROCESSES:-10}"
V25="spireshift.entity_training train main-v25"
V25_AREA=artifacts/entity-learning/main-v25
if [ -n "${STOP_V25:-}" ]; then
  # pgrep exits 1 only when it looked and found nothing; any other failure (e.g. it
  # could not read the process list during a logout) counts as still running.
  v25_running() { pgrep -f "$V25" >/dev/null; [ $? -ne 1 ]; }
  before=$(python3 -c "import json; print(len(json.load(open('$V25_AREA/progress.json'))['rounds']))")
  if v25_running; then
    python3 - "$V25_AREA/tuning.json" <<'PY'
import json, os, sys
path = sys.argv[1]
doc = json.load(open(path))
doc["stop_after_round"] = True
tmp = path + ".v26.tmp"
with open(tmp, "w") as f:
    json.dump(doc, f, indent=1)
    f.write("\n")
os.replace(tmp, path)
PY
    echo "$(date '+%F %H:%M') asked main-v25 to stop after the round now playing (saved: $before)"
    # main-v25 exits by itself after a requested stop (PR 192's fix). As a safeguard, once
    # the stop is recorded, give it ten minutes to exit, then end its process group.
    pgid=$(ps -o pgid= -p "$(pgrep -f "$V25" | head -1)" | tr -d ' ')
    stopped_at=""
    while v25_running; do
      if python3 - "$before" <<'PY2'
import json, sys
p = json.load(open("artifacts/entity-learning/main-v25/progress.json"))
stops = p.get("stops") or []
n = len(p["rounds"])
sys.exit(0 if n > int(sys.argv[1]) and stops and stops[-1]["after_round"] == n else 1)
PY2
      then
        now=$(date +%s)
        stopped_at=${stopped_at:-$now}
        if [ $((now - stopped_at)) -ge 600 ] && [ -n "$pgid" ]; then
          echo "$(date '+%F %H:%M') main-v25 recorded its stop but did not exit; ending process group $pgid"
          pkill -TERM -g "$pgid" || true
          sleep 30
          pkill -KILL -g "$pgid" || true
        fi
      fi
      sleep 60
    done
  fi
  if ! python3 - "$before" <<'PY'
import json, sys
p = json.load(open("artifacts/entity-learning/main-v25/progress.json"))
stops = p.get("stops") or []
n = len(p["rounds"])
ok = n >= int(sys.argv[1]) and stops and stops[-1]["after_round"] == n
sys.exit(0 if ok else 1)
PY
  then
    echo "$(date '+%F %H:%M') main-v25 did not stop cleanly after a round; main-v26 was not started" >&2
    exit 1
  fi
  echo "$(date '+%F %H:%M') main-v25 stopped after round $(python3 -c "import json; print(len(json.load(open('$V25_AREA/progress.json'))['rounds']))")"
fi
for _ in $(seq 1 60); do
  pgrep -f "$V25" >/dev/null || break
  echo "$(date '+%H:%M') waiting for main-v25 to stop"
  sleep 5
done
if pgrep -f "$V25" >/dev/null; then
  echo "main-v25 is still running; stop it first (pkill -TERM -g <its process group>)" >&2
  exit 1
fi
resume_v25() {
  if [ -n "${STOP_V25:-}" ]; then
    python3 - "$V25_AREA/tuning.json" <<'PY'
import json, os, sys
path = sys.argv[1]
doc = json.load(open(path))
doc["stop_after_round"] = False
tmp = path + ".v26.tmp"
with open(tmp, "w") as f:
    json.dump(doc, f, indent=1)
    f.write("\n")
os.replace(tmp, path)
PY
    nohup caffeinate -i scripts/run-entity-learning-v1.sh train main-v25 --processes "$PROCESSES" \
      >> "$V25_AREA/train.log" 2>&1 &
    echo "$(date '+%H:%M') main-v25 resumed instead: process group $(ps -o pgid= -p $! | tr -d ' ')" >&2
  fi
}
mkdir -p artifacts/entity-learning/control-v26 artifacts/entity-learning/main-v26
echo "$(date '+%H:%M') control-v26 starting (a few minutes)"
if ! scripts/run-entity-learning-v1.sh train control-v26 --processes "$PROCESSES" \
  2>&1 | tee -a artifacts/entity-learning/control-v26/train.log; then
  echo "$(date '+%H:%M') control-v26 did not finish; main-v26 was not started" >&2
  resume_v25
  exit 1
fi
if ! scripts/run-entity-learning-v1.sh control-check control-v26; then
  echo "$(date '+%H:%M') control-v26 did not pass; main-v26 was not started" >&2
  resume_v25
  exit 1
fi
nohup caffeinate -i scripts/run-entity-learning-v1.sh train main-v26 --processes "$PROCESSES" \
  >> artifacts/entity-learning/main-v26/train.log 2>&1 &
echo "$(date '+%H:%M') main-v26 started: pid $!, process group $(ps -o pgid= -p $! | tr -d ' ')"
echo "Stop it with: pkill -TERM -g $(ps -o pgid= -p $! | tr -d ' ')"
