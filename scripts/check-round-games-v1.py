"""Kill-and-resume check of saved games (entity_round_games), on control-journal-v1.

1. Start the control run. Once round 2's games are all saved and round 3 (played
   ahead) has some but not all saved, and before round 2's update is saved, stop the
   whole process group with SIGTERM (the same way a run is stopped by hand).
2. Copy round 2's saved games aside, set ``stop_after_round: 3`` in tuning.json and
   rerun the same command: round 2 must use every saved game and play none again,
   round 3 must play only its unfinished games, and the run must stop after round 3.
3. Rerun once more: round 4 plays normally and the run ends.
4. Check the records: no retired round, round 2's update read exactly the copied
   games (same games, same results), every round's saved games deleted afterwards.

Run from the repository root with STS2 closed and no other training running:
    uv run --no-sync python scripts/check-round-games-v1.py
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from spireshift import entity_round_games as rg
from spireshift.entity_training import PLANS

PLAN = "control-journal-v1"
AREA = Path(PLANS[PLAN]["area"])
COMMAND = ["scripts/run-entity-learning-v1.sh", "train", PLAN, "--processes", "10"]
LIMIT = 1800.0


def start() -> subprocess.Popen[bytes]:
    AREA.mkdir(parents=True, exist_ok=True)
    log = open(AREA / "train.log", "ab")  # noqa: SIM115 - kept open for the child
    return subprocess.Popen(COMMAND, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)


def saved_count(label: str) -> tuple[int, int] | None:
    folder = AREA / rg.FOLDER / label
    try:
        jobs = len(json.loads((folder / rg.DECLARATION).read_text())["jobs"])
    except (OSError, ValueError):
        return None
    return sum(1 for p in folder.glob("game-*.bin")), jobs


def rounds_done() -> int:
    try:
        return len(json.loads((AREA / "progress.json").read_text())["rounds"])
    except (OSError, ValueError, KeyError):
        return 0


def wait(child: subprocess.Popen[bytes]) -> int:
    began = time.monotonic()
    while child.poll() is None:
        if time.monotonic() - began > LIMIT:
            os.killpg(child.pid, signal.SIGTERM)
            raise SystemExit("time limit")
        time.sleep(2)
    return int(child.returncode)


def main() -> None:
    if AREA.exists():
        raise SystemExit(f"{AREA} exists: this check runs once on a new area")
    facts: dict[str, Any] = {"plan": PLAN}
    child = start()
    began = time.monotonic()
    while True:
        if child.poll() is not None:
            raise SystemExit(f"the run ended before the stop ({child.returncode})")
        if time.monotonic() - began > LIMIT:
            os.killpg(child.pid, signal.SIGTERM)
            raise SystemExit("time limit before the stop")
        r2, r3, done = saved_count("r0002"), saved_count("r0003"), rounds_done()
        if done >= 2:
            os.killpg(child.pid, signal.SIGTERM)
            raise SystemExit("round 2 was saved before the stop point")
        if done == 1 and r2 and r2[0] == r2[1] and r3 and r3[0] >= 1:
            os.killpg(child.pid, signal.SIGTERM)  # the whole group, as by hand
            facts["stopped_at"] = {"r0002": r2, "r0003": r3, "rounds_saved": done}
            break
        time.sleep(0.5)
    wait(child)
    progress = json.loads((AREA / "progress.json").read_text())
    facts["before_restart"] = {
        "rounds": len(progress["rounds"]),
        "round_in_progress": progress.get("round_in_progress", {}).get("round"),
        "round_ahead": progress.get("round_ahead", {}).get("round"),
        "r0002": saved_count("r0002"),
        "r0003": saved_count("r0003"),
    }
    copy = AREA.parent / f"{AREA.name}-r0002-saved-copy"
    shutil.copytree(AREA / rg.FOLDER / "r0002", copy)
    sizes = [p.stat().st_size for p in copy.glob("game-*.bin")]
    facts["bytes_per_game"] = {"mean": statistics.fmean(sizes), "max": max(sizes)}
    tuning = json.loads((AREA / "tuning.json").read_text())
    tuning["stop_after_round"] = 3
    (AREA / "tuning.json").write_text(json.dumps(tuning, indent=1) + "\n")
    facts["second_start_exit"] = wait(start())
    progress = json.loads((AREA / "progress.json").read_text())
    facts["after_second_start"] = {
        "rounds": len(progress["rounds"]),
        "round_in_progress": progress.get("round_in_progress"),
        "stops": progress.get("stops"),
        "round_games_left": sorted(p.name for p in (AREA / rg.FOLDER).iterdir()),
    }
    facts["third_start_exit"] = wait(start())
    progress = json.loads((AREA / "progress.json").read_text())
    entries = progress["rounds"]
    declaration = json.loads((copy / rg.DECLARATION).read_text())
    games = rg.RoundGames(AREA, "copy")
    games.folder = copy
    copied, aside = games.load(declaration)
    runs = [g for i, g in copied.items() if declaration["kinds"][i] == "run"]
    facts["final"] = {
        "rounds": len(entries),
        "interrupted_rounds": progress["interrupted_rounds"],
        "resumes": progress.get("resumes"),
        "saved_games": [e.get("saved_games") for e in entries],
        "round_games_left": sorted(p.name for p in (AREA / rg.FOLDER).iterdir()),
        "set_aside": (AREA / rg.SET_ASIDE).exists(),
        "copy_games": len(copied),
        "copy_set_aside": aside,
        "r2_play_id_matches": entries[1]["play_model_id"] == declaration["play_id"],
        "r2_runs_recorded": entries[1]["runs"].get("games"),
        "r2_runs_in_copy": len(runs),
        "r2_mean_floor_recorded": entries[1]["runs"].get("mean_floor"),
        "r2_mean_floor_in_copy": statistics.fmean(
            g["maximum_floor"] for g in runs if g.get("maximum_floor") is not None
        ),
    }
    out = AREA.parent / f"{AREA.name}-check.json"
    out.write_text(json.dumps(facts, indent=1) + "\n")
    print(json.dumps(facts, indent=1))
    final = facts["final"]
    r2 = entries[1]["saved_games"]["resumed"]
    r3 = entries[2]["saved_games"]["resumed"]
    passed = (
        facts["second_start_exit"] == 0
        and facts["third_start_exit"] == 0
        and facts["after_second_start"]["rounds"] == 3
        and facts["after_second_start"]["round_in_progress"] is None
        and facts["after_second_start"]["round_games_left"] == []
        and final["rounds"] == 4
        and final["interrupted_rounds"] == []
        and final["round_games_left"] == []
        and not final["set_aside"]
        and not final["copy_set_aside"]
        and r2["played_again"] == 0
        and r2["saved_games_used"] == facts["stopped_at"]["r0002"][1]
        and r3["saved_games_used"] == facts["before_restart"]["r0003"][0]
        and r3["played_again"] == facts["before_restart"]["r0003"][1] - r3["saved_games_used"]
        and final["r2_play_id_matches"]
        and final["r2_runs_recorded"] == final["r2_runs_in_copy"]
        and abs(final["r2_mean_floor_recorded"] - final["r2_mean_floor_in_copy"]) < 6e-4
    )
    print("PASSED" if passed else "FAILED")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
