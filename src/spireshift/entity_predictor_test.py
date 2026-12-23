"""How well could any predictor compare two answers? (docs/entity-predictor-test-v1.md)

About a hundred saved choices, both answers, sixteen replays each. The two answers of a
choice are fixed; the replays differ in the player's later draws and in the game's own luck
(``reroll_save``), so the average over replays is what an answer is worth given what the
player can see, and the spread between replays is what no predictor can know. The same
averages then judge real predictors: a simple formula, the trained critic, and critics
trained with and without human games.

Measurement only: nothing here is training data for the player, and nothing is promoted.
Every game is reduced to a small row as it ends; its files and the full record are dropped.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pickle
import random
import shutil
import sys
import time
from concurrent.futures import Future
from pathlib import Path
from typing import Any

SCHEMA = "entity-predictor-test-v1"
PLAN = "main-v29"
SOURCE = "main-v28"  # the run whose saved games give the choices, and its player and critic
SOURCE_ROUND = 11
WEIGHTS = "weights/play-r0012.pt"
AREA = "artifacts/entity-learning/predictor-test-v1"
REPLAYS = 16
BATCH = 5  # choices whose games are under way together (two batches at a time)
# The hundred choices, by the menu they are made at.
COUNTS: dict[str, Any] = {
    "branch_points": {"card_reward_selection": 14, "map_navigation": 14, "event_option": 8},
    "pick_pairs": {"upgrade": 10, "remove": 8},
    "shop_pairs": {"buy": 6, "buy_or_not": 8},
    "potion_pairs": {},
    "ancient_pairs": 6,
    "rest_pairs": 12,
    "skip_pairs": 14,
    "cancel_pairs": 0,
    "removal_pairs": 10,
    "own_fight_starts": {},
    "three_way": (),
}


# --- new luck ---------------------------------------------------------------------------------


def with_new_luck(save: str, salt: str) -> str:
    """The save with fresh random streams and its unseen events, elites and relics in a new
    order. The map, the bosses, the coming normal fights and everything visible stay."""
    from spireshift.entity_save_start import UNSAFE_SAVE_EVENTS

    doc = json.loads(save)
    rng = random.Random(f"entity-predictor-test|{salt}")
    for owner in (doc, *doc["players"]):
        for name, stream in sorted(owner["rng"]["rngs"].items()):
            if name != "up_front":
                stream.update({word: rng.getrandbits(64) for word in ("s0", "s1", "s2", "s3")})
    for act in doc["acts"]:
        rooms = act.get("rooms") or {}
        events, seen = rooms.get("event_ids") or [], int(rooms.get("events_visited") or 0)
        coming = rng.sample(events[seen:], len(events[seen:]))
        # An event that fails in any game loaded from a save (entity_save_start) goes last.
        coming.sort(key=lambda e: e.removeprefix("EVENT.") in UNSAFE_SAVE_EVENTS)
        rooms["event_ids"] = [*events[:seen], *coming]
        elites, met = rooms.get("elite_encounter_ids") or [], rooms.get("elite_encounters_visited")
        rooms["elite_encounter_ids"] = renamed(elites, int(met or 0), rng)
    for bag in (doc["shared_relic_grab_bag"], *(p["relic_grab_bag"] for p in doc["players"])):
        for name in sorted(bag["relic_id_lists"]):
            rng.shuffle(bag["relic_id_lists"][name])
    return json.dumps(doc)


def renamed(elites: list[str], met: int, rng: random.Random) -> list[str]:
    """The act's coming elites under a random renaming, so the same one never comes twice in
    a row, as the game orders them."""
    names = sorted(set(elites))
    for _ in range(20):
        other = dict(zip(names, rng.sample(names, len(names)), strict=True))
        tail = [other[e] for e in elites[met:]]
        if not met or not tail or tail[0] != elites[met - 1]:
            return [*elites[:met], *tail]
    return elites


def reroll_save(native: Any, public: dict[str, Any], index: int, salt: str) -> str | None:
    """On a move on the map: the room's entry save with new luck; None at any other answer."""
    from spireshift.entity_save_start import MAP_KIND, entry_save

    if public["context"]["interaction"]["kind"] != MAP_KIND:
        return None
    saved = native.request("save", timeout=20)["save_json"]
    try:
        entered = entry_save(saved, public["candidates"][index])
    except ValueError:
        return None  # a potion or another answer on the map screen, not a move
    return with_new_luck(entered, salt)


# --- the games --------------------------------------------------------------------------------


def choices(root: Path) -> dict[str, Any]:
    """The declared choices, drawn from the source round's saved full runs."""
    from spireshift.entity_round_games import unpack
    from spireshift.entity_sources import select_sources
    from spireshift.entity_training import PLANS

    folder = root / PLANS[SOURCE]["area"] / "round-games" / f"r{SOURCE_ROUND:04d}"
    runs = []
    for path in sorted(folder.glob("game-*.bin")):
        game = unpack(path.read_bytes())
        if game.get("kind") == "run":
            runs.append(game)
    plan = {**PLANS[PLAN], **COUNTS}
    sources = select_sources(runs, plan, random.Random(f"{SCHEMA}|choices"), 1)
    # At most one choice per saved game and menu step: the choices stay independent.
    seen: set[str] = set()
    kept = []
    for s in sources["branches"]:
        if s["seed"] not in seen:
            seen.add(s["seed"])
            kept.append(s)
    sources["branches"] = kept
    return sources


def declared_jobs(trainer: Any, weights: Path) -> list[list[dict[str, Any]]]:
    """Per choice, both sides' jobs for every replay: fixed first answers, new later draws."""
    found: dict[int, list[dict[str, Any]]] = {}
    for k in range(REPLAYS):
        jobs: list[dict[str, Any]] = []
        trainer.own_jobs(jobs, [], 2, f"p{k:02d}", weights)
        for job in jobs:
            choice = int(job["branch"]["pair"].split("-b")[1])
            side = int(job["branch"]["side"])
            streams = [f"{SCHEMA}|{choice}|x{x}" for x in (0, 1)]
            job.update(
                stream=streams[side],
                pair_streams=streams,
                record=True,
                reroll=f"{choice}|{k}",
                choice=choice,
                replay=k,
            )
            found.setdefault(choice, []).append(job)
    return [found[c] for c in sorted(found)]


def reduced(job: dict[str, Any], result: dict[str, Any], settings: Any) -> dict[str, Any]:
    """What the test keeps of one game: what happened, and the menus a predictor is asked
    about (right after the answer, on the next map, and after the next elite or boss)."""
    from spireshift.entity_policy import public_facts, unpack
    from spireshift.entity_ppo import episode_rewards

    row: dict[str, Any] = {
        "choice": job["choice"],
        "side": job["branch"]["side"],
        "replay": job["replay"],
        "menu": job["branch"]["menu"],
        "act": job["branch"]["act"],
        "floor": job["branch"]["floor"],
        "seed": job["seed"],
        "status": result["status"],
        "seconds": round(float(result.get("seconds") or 0.0), 1),
    }
    if result["status"] not in ("died", "victory"):
        return {**row, "error": str(result.get("error"))[:200]}
    steps = result["steps"]
    rewards = [
        settings.value_scale * x
        for x in episode_rewards(
            result, None, settings.hp_reward, settings.death_credit, settings.max_hp_reward
        )
    ]
    row.update(
        won=bool(result["won"]),
        final_floor=result["maximum_floor"],
        result=math.fsum(rewards),
        weight=result["branch"].get("weight"),
        pair_probs=result.get("pair_probs"),
        follow_through=result.get("follow_through"),
        answer=tuple(int(a) for _, a in steps[0]["factors"]),
        start=steps[0]["factors"][0][0],
        after=steps[1]["factors"][0][0] if len(steps) > 1 else None,
        rewards_to_after=rewards[0],
    )
    for t, step in enumerate(steps):
        if t and step["facts"].get("kind") == "map_navigation":
            row["map"] = step["factors"][0][0]
            row["rewards_to_map"] = math.fsum(rewards[:t])
            break
    mark = result.get("checkpoint")
    if mark:
        n = int(mark["decisions"])
        facts = {**public_facts(unpack(mark["public"])), "in_fight": False}
        upto = {**result, "steps": steps[:n], "status": "horizon"}
        early = episode_rewards(
            upto, facts, settings.hp_reward, max_hp_reward=settings.max_hp_reward
        )
        row["mark"] = mark["public"]
        row["rewards_to_mark"] = settings.value_scale * math.fsum(early)
    # HP kept through the next elite or boss fight (0 on a death before its end).
    row["next_fight"] = next(
        (
            {"type": f["type"], "won": bool(f["won"]), "hp": f.get("hp_end") or 0}
            for f in result["fights"]
            if f["type"] in ("elite", "boss")
        ),
        None,
    )
    return row


def play(root: Path, processes: int, limit: int | None = None) -> dict[str, Any]:
    """Play every choice's replays. A stopped test goes on with the choices not yet saved."""
    from spireshift.entity_round_games import unpack
    from spireshift.entity_sources import load_sources, save_sources
    from spireshift.entity_training import PLANS, Trainer, atomic_json

    trainer = Trainer(root, PLAN)
    trainer.plan = {**trainer.plan, **COUNTS, "area": AREA, "processes": processes}
    trainer.out = out = root / AREA
    rows = out / "rows"
    rows.mkdir(parents=True, exist_ok=True)
    if load_sources(out / "sources", 2) is None:
        save_sources(out / "sources", choices(root))
    weights = root / PLANS[SOURCE]["area"] / WEIGHTS
    before, profile, tools = trainer.guards()
    todo = [
        jobs
        for jobs in declared_jobs(trainer, weights)[:limit]
        if not (rows / f"c{jobs[0]['choice']:03d}.pkl").exists()
    ]
    for name in ("probes", "save-start-failures", "startup-slots"):
        shutil.rmtree(out / name, ignore_errors=True)  # a stopped try's leftovers
    began, played, failed = time.monotonic(), 0, 0
    pool = trainer.pool()
    batches = [todo[i : i + BATCH] for i in range(0, len(todo), BATCH)]
    waiting: list[tuple[list[dict[str, Any]], dict[int, Future[Any]]]] = []

    def launch(n: int) -> None:
        jobs = [job for one in batches[n] for job in one]
        waiting.append((jobs, trainer.submit(pool, dict(enumerate(jobs)), f"b{n:03d}")))

    try:
        for n in range(min(2, len(batches))):
            launch(n)
        for n in range(len(batches)):
            jobs, futures = waiting.pop(0)
            found: dict[int, list[dict[str, Any]]] = {}
            for index, job in enumerate(jobs):
                packed = futures.pop(index).result()
                result = unpack(packed) if isinstance(packed, bytes) else packed
                row = reduced(job, result, trainer.settings)
                played += 1
                failed += "error" in row
                found.setdefault(job["choice"], []).append(row)
            for choice, kept in found.items():
                path = rows / f"c{choice:03d}.pkl"
                path.with_suffix(".tmp").write_bytes(pickle.dumps(kept, protocol=5))
                path.with_suffix(".tmp").replace(path)
            for name in ("probes", "save-start-failures"):
                tidy(out / name, f"b{n:03d}")
            if n + 2 < len(batches):
                launch(n + 2)
            print(
                f"{time.strftime('%H:%M')} {n + 1}/{len(batches)} batches, {played} games, "
                f"{failed} failed, {(time.monotonic() - began) / 60:.0f} min",
                flush=True,
            )
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    trainer.check_guards(before, profile, tools)
    for name in ("probes", "save-start-failures", "startup-slots"):
        shutil.rmtree(out / name, ignore_errors=True)
    report = {
        "schema_version": SCHEMA,
        "choices": len(list(rows.glob("c*.pkl"))),
        "games": played,
        "failed": failed,
        "minutes": round((time.monotonic() - began) / 60, 1),
    }
    atomic_json(out / "played.json", report)
    return report


def tidy(folder: Path, _label: str) -> None:
    """Failed games' logs are not needed once their row is written (its error stays)."""
    if folder.is_dir():
        for path in folder.iterdir():
            if (path / "failure.json").exists():
                shutil.rmtree(path, ignore_errors=True)


def digest(blob: bytes | None) -> str | None:
    return None if blob is None else hashlib.sha256(blob).hexdigest()[:16]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("play",))
    parser.add_argument("--processes", type=int, default=10)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args(argv)
    print(json.dumps(play(Path.cwd(), args.processes, args.limit), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
