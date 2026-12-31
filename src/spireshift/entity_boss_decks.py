"""Act 3 boss fights with the player's own decks and with human decks (measurement only).

A saved game of the run is replayed to the map screen before its Act 3 boss, and the fight is
then played several times from the game's own room-entry save, each time with new shuffles:

* ``own``: the player's own deck, relics and HP;
* ``deck``: the deck a human player brought to the same boss at Ascension 8, everything else
  the player's own;
* ``build``: that human's deck, relics and HP.

The human run's own result at the boss is kept beside each fight. Own against deck and build
says what the decks cost; build against the humans' own results says what the fighting costs.
Nothing the test plays is training data and nothing is promoted.

main-v39 practices the same way (``lent_jobs``) with decks of human runs from other
Ascensions, so that no deck of the test is ever practiced. The player makes every choice in
those fights; only the deck it is handed changes.
"""

from __future__ import annotations

import argparse
import copy
import gzip
import json
import random
import shutil
import sys
import time
from concurrent.futures import as_completed
from pathlib import Path
from typing import Any

SCHEMA = "entity-boss-decks-v1"
HUMANS = "artifacts/human-runs/runs-v0.111.0.jsonl.gz"
BOSSES = {
    "AEONGLASS": "ENCOUNTER.AEONGLASS_BOSS",
    "QUEEN+TORCH_HEAD_AMALGAM": "ENCOUNTER.QUEEN_BOSS",
    "TEST_SUBJECT": "ENCOUNTER.TEST_SUBJECT_BOSS",
}
ARMS = ("own", "deck", "build")
TEST_ASCENSION = 8
LENT_ASCENSIONS = (5, 6, 7, 9)
POOL = "artifacts/human-runs/act3-builds-v1.json"
CONTROL_STARTS = "artifacts/human-runs/act3-control-starts-v1.json"
POOL_SCHEMA = "entity-lent-builds-v1"


def human_builds(
    path: Path, ascensions: tuple[int, ...] = (TEST_ASCENSION,)
) -> dict[str, list[dict[str, Any]]]:
    """Every solo Ironclad run at these Ascensions that met an Act 3 boss: what it brought and
    how it ended, by boss. A run's record holds its last deck, so runs with two bosses are
    left out."""
    found: dict[str, list[dict[str, Any]]] = {boss: [] for boss in BOSSES.values()}
    with gzip.open(path, "rt") as lines:
        for line in lines:
            if "CHARACTER.IRONCLAD" not in line:
                continue
            run = json.loads(line)
            build = human_build(run, ascensions)
            if build is not None and build["boss"] in found:
                found[build["boss"]].append(build)
    return found


def human_build(
    run: dict[str, Any], ascensions: tuple[int, ...] = (TEST_ASCENSION,)
) -> dict[str, Any] | None:
    acts = run["map_point_history"]
    if (
        run["ascension"] not in ascensions
        or len(run["players"]) != 1
        or run["players"][0]["character"] != "CHARACTER.IRONCLAD"
        or run["modifiers"]
        or run["was_abandoned"]
        or len(acts) < 3
    ):
        return None
    bosses = [i for i, p in enumerate(acts[2]) if any(r["room_type"] == "boss" for r in p["rooms"])]
    if len(bosses) != 1 or not bosses[0]:
        return None
    before = acts[2][bosses[0] - 1]["player_stats"][0]
    room = next(r for r in acts[2][bosses[0]]["rooms"] if r["room_type"] == "boss")
    player = run["players"][0]
    return {
        "boss": room["model_id"],
        "run": run["run_hash"],
        "won": bool(run["win"]),
        "hp": int(before["current_hp"]),
        "max_hp": int(before["max_hp"]),
        "deck": player["deck"],
        "relics": player["relics"],
    }


def swapped(save: str, arm: str, human: dict[str, Any] | None, salt: str) -> str:
    """The room-entry save with new shuffles and, for the human arms, the human's build."""
    from spireshift.entity_predictor_test import with_new_luck

    doc = json.loads(with_new_luck(save, salt))
    if arm == "own":
        return json.dumps(doc)
    if human is None or arm not in ARMS:
        raise ValueError("Declare a known arm and its human build")
    player = doc["players"][0]
    player["deck"] = copy.deepcopy(human["deck"])
    if arm == "build":
        player["relics"] = copy.deepcopy(human["relics"])
        player["current_hp"], player["max_hp"] = human["hp"], human["max_hp"]
    return json.dumps(doc)


def lent_start(start: dict[str, Any], key: str) -> dict[str, Any]:
    """The start moved to the boss room's first screen, right after the move on the map."""
    row = int(start["map_row"])
    kept = {k: v for k, v in start.items() if k != "effective_digest"}
    return {**kept, "index": row + 1, "recorded": start["recorded"][: row + 1], "lent": key}


def lent_jobs(
    starts: list[dict[str, Any]],
    pool: dict[str, list[dict[str, Any]]],
    decks: int,
    tries: int,
    stream: str,
    label: str,
) -> list[dict[str, Any]]:
    """main-v39: a round's practice fights with human decks. Decks alternate between the
    player's own relics and HP and the human's. Every try has shuffles of its own; the
    tries with one deck share a start key, so each is judged against the other."""
    rng = random.Random(f"{POOL_SCHEMA}|{stream}")
    jobs: list[dict[str, Any]] = []
    for n, start in enumerate(starts):
        builds = pool.get(BOSSES.get(str(start["boss"]), ""))
        if builds is None:
            continue  # a boss no human deck is known for
        for d, human in enumerate(rng.sample(builds, decks)):
            arm = ("deck", "build")[(n + d) % 2]
            entry = lent_start(start, f"{human['run']}-{arm}")
            for a in range(tries):
                salt = f"{stream}|{start['seed']}|{human['run']}|{a}"
                jobs.append(
                    {
                        "kind": "own_fight",
                        "seed": start["seed"],
                        "start": entry,
                        "stream": f"{start['seed']}|entity-{salt}",
                        "tag": f"{label}-own-lent-{n:03d}{d}-{a:02d}",
                        "lent": {"arm": arm, "human": human, "salt": salt},
                    }
                )
    return jobs


def make_pool(root: Path, run: str, rounds: range) -> dict[str, Any]:
    """Write the practice decks, and boss starts for the control run from ``run``'s saved
    ``rounds``. Neither shares a human run or a saved game with the boss test."""
    from spireshift.entity_training import PLANS, atomic_json

    tested = {b["run"] for v in human_builds(root / HUMANS).values() for b in v}
    pool = human_builds(root / HUMANS, LENT_ASCENSIONS)
    if tested & {b["run"] for v in pool.values() for b in v}:
        raise ValueError("A deck of the boss test is among the practice decks")
    atomic_json(root / POOL, {"schema_version": POOL_SCHEMA, "builds": pool})
    starts: list[dict[str, Any]] = []
    for r in rounds:
        path = root / PLANS[run]["area"] / "sources" / f"r{r:04d}.json.gz"
        found = json.loads(gzip.decompress(path.read_bytes()))["own_fights"]
        starts.extend(
            s for s in found if s["type"] == "boss" and s["act"] == 3 and s["map_row"] is not None
        )
    atomic_json(root / CONTROL_STARTS, {"schema_version": POOL_SCHEMA, "starts": starts})
    return {"decks": {k: len(v) for k, v in pool.items()}, "control_starts": len(starts)}


def load_pool(path: Path) -> dict[str, list[dict[str, Any]]]:
    value = json.loads(path.read_text())
    if value.get("schema_version") != POOL_SCHEMA or set(value["builds"]) != set(BOSSES.values()):
        raise ValueError("Unknown practice decks")
    builds: dict[str, list[dict[str, Any]]] = value["builds"]
    return builds


def start_fights(job: dict[str, Any]) -> dict[str, Any]:
    """One start's fights: its game replayed once, then every declared fight from the save."""
    from spireshift import entity_game
    from spireshift.entity_save_start import prefix_saves

    start, row = job["start"], int(job["start"]["map_row"])
    began = time.monotonic()
    out: dict[str, Any] = {"start": job["name"], "boss": start["boss"], "fights": []}
    try:
        saves = prefix_saves(job["prefix"])
        if row not in saves:
            raise ValueError("The map screen before the boss has no save")
    except Exception as error:  # noqa: BLE001 - one start must not end the test
        return {**out, "error": f"{type(error).__name__}: {error}"}
    out["prefix_seconds"] = round(time.monotonic() - began, 1)
    entry = {**start, "index": row + 1, "recorded": start["recorded"][: row + 1]}
    lent = lent_start(start, "test")
    for fight in job["fights"]:
        exact = fight["arm"] == "check"  # nothing changed: the recorded screen must return
        save = saves[row]["save"]
        if not exact:
            save = swapped(save, fight["arm"], fight.get("human"), fight["salt"])
        game = {
            **job["common"],
            "kind": "own_fight",
            "seed": start["seed"],
            "start": entry if exact else lent,
            "stream": f"{SCHEMA}|{fight['salt']}",
            "tag": f"{job['name']}-{fight['arm']}-{fight['try']}",
            "greedy": True,
            "record": False,
            "choice_log": True,  # the fight's record then lists the deck the player saw
            "resume": {**saves[row], "save": save},
        }
        result = entity_game.episode(game)
        human = fight.get("human") or {}
        met = (result.get("fights") or [{}])[0]
        out["fights"].append(
            {
                "arm": fight["arm"],
                "try": fight["try"],
                "status": result["status"],
                "won": bool(result["won"]),
                "error": result.get("error"),
                "human_run": human.get("run"),
                "human_won": human.get("won"),
                "cards": sorted(
                    c["id"].removeprefix("CARD.") + "+" * int(c.get("current_upgrade_level") or 0)
                    for c in human.get("deck") or []
                ),
                **{
                    k: met.get(k)
                    for k in ("enemies", "hp_start", "hp_end", "enemy_hp_start", "enemy_hp_left")
                },
                "rounds": met.get("rounds"),
                "seen": {k: v for k, v in met.items() if k.startswith(("deck", "relic", "potion"))},
            }
        )
    out["seconds"] = round(time.monotonic() - began, 1)
    return out


def declared(
    trainer: Any,
    weights: Path,
    source: Path,
    rounds: range,
    humans: dict[str, list[dict[str, Any]]],
    tries: int,
    limit: int | None,
    check: bool,
) -> list[dict[str, Any]]:
    common = {
        "model_path": str(weights),
        "out": str(trainer.out),
        "cycle_guard": trainer.plan["cycle_guard"],
        **trainer.speedups(),
        **trainer.fight_rule(),
    }
    starts: dict[str, dict[str, Any]] = {}
    for r in rounds:
        path = source / f"r{r:04d}.json.gz"
        if not path.exists():
            continue
        for s in json.loads(gzip.decompress(path.read_bytes()))["own_fights"]:
            if s["type"] == "boss" and s["act"] == 3 and s.get("map_row") is not None:
                starts.setdefault(s["seed"], s)
    chosen = list(starts.values())
    random.Random(f"{SCHEMA}|order").shuffle(chosen)
    jobs = []
    for n, s in enumerate(chosen[:limit]):
        rng = random.Random(f"{SCHEMA}|{s['seed']}")
        lent = rng.sample(humans[BOSSES[s["boss"]]], tries)
        fights = [{"arm": "check", "try": 0, "salt": "check"}] if check else []
        for k, human in enumerate(lent):
            # One try's arms share the new luck; the decks shuffle differently anyway.
            for arm in ARMS:
                extra = {} if arm == "own" else {"human": human}
                fights.append({"arm": arm, "try": k, "salt": f"{s['seed']}|{k}", **extra})
        name = f"boss-{n:03d}"
        jobs.append(
            {
                "name": name,
                "start": s,
                "common": common,
                "fights": fights,
                "prefix": {
                    "kind": "prefix",
                    "seed": s["seed"],
                    "start": {"recorded": s["recorded"]},
                    "map_rows": [int(s["map_row"])],
                    "tag": f"{name}-prefix",
                    **{k: v for k, v in common.items() if k != "enemy_hp_rule"},
                },
            }
        )
    return jobs


def play(args: argparse.Namespace) -> None:
    from spireshift.entity_training import PLANS, Trainer

    root = Path.cwd()
    area = root / PLANS[args.run]["area"]
    trainer = Trainer(root, args.run)
    trainer.out = out = Path(args.out).resolve()
    trainer.plan = {**trainer.plan, "processes": args.processes}
    if out == area.resolve() or area.resolve() in out.parents or root.resolve() not in out.parents:
        raise ValueError("Keep the test inside the project and outside the run's own folder")
    out.mkdir(parents=True, exist_ok=True)
    rows = out / "rows.jsonl"
    done = set()
    if rows.exists():
        done = {json.loads(line)["start"] for line in rows.read_text().splitlines()}
    humans = human_builds(root / HUMANS)
    weights = out / "player.pt"
    if not weights.exists():
        shutil.copyfile(area / "weights" / f"play-r{args.player:04d}.pt", weights)
    before, profile, tools = trainer.guards(others_running=args.others_running)
    jobs = declared(
        trainer,
        weights,
        area / "sources",
        range(1, args.player),
        humans,
        args.tries,
        args.limit,
        args.check,
    )
    pool = trainer.pool()
    began = time.monotonic()
    try:
        waiting = [pool.submit(start_fights, job) for job in jobs if job["name"] not in done]
        for n, future in enumerate(as_completed(waiting), 1):
            with rows.open("a") as file:
                file.write(json.dumps(future.result()) + "\n")
            if n % 10 == 0 or n == len(waiting):
                minutes = (time.monotonic() - began) / 60
                print(f"{time.strftime('%H:%M')} {n}/{len(waiting)} starts, {minutes:.0f} min")
                sys.stdout.flush()
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    trainer.check_guards(before, profile, tools)


def main() -> int:
    if sys.argv[1:2] == ["pool"]:
        run, first, last = sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
        print(json.dumps(make_pool(Path.cwd(), run, range(first, last + 1))))
        return 0
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("--player", type=int, required=True, help="round whose player plays")
    parser.add_argument("--out", required=True)
    parser.add_argument("--processes", type=int, default=10)
    parser.add_argument("--tries", type=int, default=3)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--check", action="store_true", help="also replay each fight unchanged")
    parser.add_argument("--others-running", action="store_true")
    play(parser.parse_args())
    return 0


if __name__ == "__main__":
    sys.exit(main())
