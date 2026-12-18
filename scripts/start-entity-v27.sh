#!/bin/bash
# Start main-v27 (docs/entity-learning-v27.md): build the human-run examples v2 and
# pretrain the shadow critic (both skipped when their files exist), then the short live
# check control-v27, then main-v27 in the background, only if the check passes. main-v27
# continues from main-v26's latest saved round, so main-v26 must have stopped first (the
# Mac has no room for both). Run it after `git pull`. Detached, so closing the terminal is safe:
#   STOP_V26=1 nohup caffeinate -i scripts/start-entity-v27.sh >> artifacts/entity-learning/start-v27.log 2>&1 &
# With STOP_V26=1 it first asks main-v26 to stop after the round now playing (its
# tuning.json "stop_after_round": true), waits (without a time limit) for it to stop
# cleanly, and starts nothing after any other stop. In that mode, if control-v27 fails,
# main-v26 is resumed (it continues from its saved round) so the machine is not left idle.
# Progress: tail -f artifacts/entity-learning/start-v27.log, then
#           tail -f artifacts/entity-learning/main-v27/train.log
set -euo pipefail
cd "$(dirname "$0")/.."
PROCESSES="${PROCESSES:-10}"
V26="spireshift.entity_training train main-v26"
V26_AREA=artifacts/entity-learning/main-v26
if [ -n "${STOP_V26:-}" ]; then
  # pgrep exits 1 only when it looked and found nothing; any other failure (e.g. it
  # could not read the process list during a logout) counts as still running.
  v26_running() { pgrep -f "$V26" >/dev/null; [ $? -ne 1 ]; }
  before=$(python3 -c "import json; print(len(json.load(open('$V26_AREA/progress.json'))['rounds']))")
  if v26_running; then
    python3 - "$V26_AREA/tuning.json" <<'PY'
import json, os, sys
path = sys.argv[1]
doc = json.load(open(path))
doc["stop_after_round"] = True
tmp = path + ".v27.tmp"
with open(tmp, "w") as f:
    json.dump(doc, f, indent=1)
    f.write("\n")
os.replace(tmp, path)
PY
    echo "$(date '+%F %H:%M') asked main-v26 to stop after the round now playing (saved: $before)"
    # main-v26 exits by itself after a requested stop (PR 192's fix). As a safeguard, once
    # the stop is recorded, give it ten minutes to exit, then end its process group.
    pgid=$(ps -o pgid= -p "$(pgrep -f "$V26" | head -1)" | tr -d ' ')
    stopped_at=""
    while v26_running; do
      if python3 - "$before" <<'PY2'
import json, sys
p = json.load(open("artifacts/entity-learning/main-v26/progress.json"))
stops = p.get("stops") or []
n = len(p["rounds"])
sys.exit(0 if n > int(sys.argv[1]) and stops and stops[-1]["after_round"] == n else 1)
PY2
      then
        now=$(date +%s)
        stopped_at=${stopped_at:-$now}
        if [ $((now - stopped_at)) -ge 600 ] && [ -n "$pgid" ]; then
          echo "$(date '+%F %H:%M') main-v26 recorded its stop but did not exit; ending process group $pgid"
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
p = json.load(open("artifacts/entity-learning/main-v26/progress.json"))
stops = p.get("stops") or []
n = len(p["rounds"])
ok = n >= int(sys.argv[1]) and stops and stops[-1]["after_round"] == n
sys.exit(0 if ok else 1)
PY
  then
    echo "$(date '+%F %H:%M') main-v26 did not stop cleanly after a round; main-v27 was not started" >&2
    exit 1
  fi
  echo "$(date '+%F %H:%M') main-v26 stopped after round $(python3 -c "import json; print(len(json.load(open('$V26_AREA/progress.json'))['rounds']))")"
fi
for _ in $(seq 1 60); do
  pgrep -f "$V26" >/dev/null || break
  echo "$(date '+%H:%M') waiting for main-v26 to stop"
  sleep 5
done
if pgrep -f "$V26" >/dev/null; then
  echo "main-v26 is still running; stop it first (pkill -TERM -g <its process group>)" >&2
  exit 1
fi
resume_v26() {
  if [ -n "${STOP_V26:-}" ]; then
    python3 - "$V26_AREA/tuning.json" <<'PY'
import json, os, sys
path = sys.argv[1]
doc = json.load(open(path))
doc["stop_after_round"] = False
tmp = path + ".v27.tmp"
with open(tmp, "w") as f:
    json.dump(doc, f, indent=1)
    f.write("\n")
os.replace(tmp, path)
PY
    nohup caffeinate -i scripts/run-entity-learning-v1.sh train main-v26 --processes "$PROCESSES" \
      >> "$V26_AREA/train.log" 2>&1 &
    echo "$(date '+%H:%M') main-v26 resumed instead: process group $(ps -o pgid= -p $! | tr -d ' ')" >&2
  fi
}
mkdir -p artifacts/entity-learning/control-v27 artifacts/entity-learning/main-v27
# The shadow critic's start (docs/entity-learning-v27.md): human-run examples with the
# next elite/boss targets (built once, ~40 min), then a pretraining pass from main-v26's
# latest critic. If either step fails, main-v27 still starts: its shadow then begins from
# the critic's own weights.
HUMAN_V2=artifacts/human-runs/critic-examples-v2.pkl
if [ ! -f "$HUMAN_V2" ]; then
  echo "$(date '+%H:%M') building human-run examples v2"
  if ! uv run --no-sync python -B -m spireshift.entity_human --plan main-v26 --v2 \
    --per-run 3 --limit 100000 --out "$HUMAN_V2"; then
    echo "$(date '+%H:%M') human-run examples v2 failed; continuing without them" >&2
  fi
fi
if [ -f "$HUMAN_V2" ] && [ ! -f artifacts/entity-learning/shadow-start-v27.pt ]; then
  echo "$(date '+%H:%M') pretraining the shadow critic"
  if ! uv run --no-sync python -B -m spireshift.entity_shadow pretrain --plan main-v27; then
    echo "$(date '+%H:%M') shadow pretraining failed; the shadow starts from the critic" >&2
  fi
fi
echo "$(date '+%H:%M') control-v27 starting (a few minutes)"
if ! scripts/run-entity-learning-v1.sh train control-v27 --processes "$PROCESSES" \
  2>&1 | tee -a artifacts/entity-learning/control-v27/train.log; then
  echo "$(date '+%H:%M') control-v27 did not finish; main-v27 was not started" >&2
  resume_v26
  exit 1
fi
if ! scripts/run-entity-learning-v1.sh control-check control-v27; then
  echo "$(date '+%H:%M') control-v27 did not pass; main-v27 was not started" >&2
  resume_v26
  exit 1
fi
nohup caffeinate -i scripts/run-entity-learning-v1.sh train main-v27 --processes "$PROCESSES" \
  >> artifacts/entity-learning/main-v27/train.log 2>&1 &
echo "$(date '+%H:%M') main-v27 started: pid $!, process group $(ps -o pgid= -p $! | tr -d ' ')"
echo "Stop it with: pkill -TERM -g $(ps -o pgid= -p $! | tr -d ' ')"
