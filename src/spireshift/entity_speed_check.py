"""Paired live check of the game speedups (entity_choice_fast, converters v18 and v19).

Every game is played twice with the same weights, world and draw streams: once on the
original path (converter v17, deep-copied trials, every id hashed afresh) and once with
the speedups, with every remembered screen id recomputed and compared
(``verify_screen_ids``). The two results must be identical in everything but their tag
and timings: status, every recorded step (answers, packed inputs, probabilities,
values, facts, encodings), fights, choices, branch weights and final inputs.

The games are the kinds main-v13 plays: sampled training runs, greedy test runs, a
capped run, and, from those runs' own sources as main-v13 chooses them, practice fights
and paired branches (card, shop, rest site, potion drink/discard pairs with their
replays and early scores, removal pairs). Reports only: nothing is trained, and the
games never become experience.

A plan with the second speedups (main-v31) is compared with the first ones, which were
checked against the original path the same way. There a menu with a single answer is not
scored, so its recorded value, which nothing reads with a separate critic, is 0: that one
field of those steps is left out of the comparison.

A plan with the third speedups (main-v32) is compared with the second in the same way: one
game program per game process plays the new side's games one after another, whatever kind of
game came before, and side games also start from saves on both sides, as in training. A plan with
the fourth (main-v40) is compared with the third, every field of every step included.
"""

from __future__ import annotations

import pickle
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from spireshift.entity_choice_fast import POOLED, SPEEDUPS, SPEEDUPS_V2, SPEEDUPS_V3, SPEEDUPS_V4
from spireshift.entity_sources import save_sources, select_sources

# Fields that differ between the two plays of one game by construction.
VOLATILE = ("tag", "seconds", "timing", "native_cpu_seconds", "speedups", "record")
CHECK_PREFIX = "SP1RESH1FTA8EZ"  # trace worlds (entity_training.TRACE_PREFIX), from 301 on


def worlds(first: int, count: int) -> list[str]:
    return [f"{CHECK_PREFIX}{n:04d}" for n in range(first, first + count)]


def paired(job: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """The same game on the new path (speedups, verified ids) and the path before it: the
    original one, or the first speedups for a job that declares the second."""
    if job.get("speedups") in POOLED:
        older = SPEEDUPS_V3 if job["speedups"] == SPEEDUPS_V4 else SPEEDUPS_V2
        return (
            {**job, "tag": f"{job['tag']}-new"},
            {**job, "speedups": older, "tag": f"{job['tag']}-old"},
        )
    if job.get("speedups") == SPEEDUPS_V2:
        return (
            {**job, "verify_screen_ids": True, "tag": f"{job['tag']}-new"},
            {**job, "speedups": SPEEDUPS, "tag": f"{job['tag']}-old"},
        )
    fast = {**job, "speedups": SPEEDUPS, "verify_screen_ids": True, "tag": f"{job['tag']}-new"}
    old = {k: v for k, v in job.items() if k not in ("speedups", "verify_screen_ids")}
    return fast, {**old, "tag": f"{job['tag']}-old"}


def first_difference(a: Any, b: Any, path: str = "") -> str | None:
    """Where two results first differ (a path), or None when they are identical."""
    if type(a) is not type(b):
        return f"{path or '/'}: type {type(a).__name__} != {type(b).__name__}"
    if isinstance(a, dict):
        if list(a) != list(b):
            return f"{path or '/'}: keys {sorted(set(a) ^ set(b))[:6]} or their order"
        for key in a:
            found = first_difference(a[key], b[key], f"{path}/{key}")
            if found:
                return found
        return None
    if isinstance(a, list | tuple):
        if len(a) != len(b):
            return f"{path or '/'}: length {len(a)} != {len(b)}"
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            found = first_difference(x, y, f"{path}/{i}")
            if found:
                return found
        return None
    if pickle.dumps(a) != pickle.dumps(b):
        return f"{path or '/'}: {str(a)[:80]!r} != {str(b)[:80]!r}"
    return None


def without_single_values(steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The steps, with the unread value of each single-answer decision set to 0."""
    return [
        {**s, "value": 0.0} if s.get("encoded") and all(e.answers == 1 for e in s["encoded"]) else s
        for s in steps
    ]


def compare(
    fast: dict[str, Any], old: dict[str, Any], v2: bool = False, v3: bool = False
) -> dict[str, Any]:
    a = {k: v for k, v in fast.items() if k not in VOLATILE}
    b = {k: v for k, v in old.items() if k not in VOLATILE}
    if v2:
        for side in (a, b):
            if side.get("steps"):
                side["steps"] = without_single_values(side["steps"])
    same = pickle.dumps(a) == pickle.dumps(b)
    row = {
        "status": [fast.get("status"), old.get("status")],
        "identical": same,
        "decisions": fast.get("decisions"),
        "seconds": [fast.get("seconds"), old.get("seconds")],
    }
    if not same:
        row["difference"] = first_difference(a, b) or "pickled bytes differ"
        row["errors"] = [fast.get("error"), old.get("error")]
    declared: tuple[str, str | None] = (SPEEDUPS_V2, SPEEDUPS) if v2 else (SPEEDUPS, None)
    if v3:
        declared = (SPEEDUPS_V3, SPEEDUPS_V2)
        if fast.get("speedups") == SPEEDUPS_V4:
            declared = (SPEEDUPS_V4, SPEEDUPS_V3)
    if (fast.get("speedups"), old.get("speedups")) != declared:
        row["identical"] = False
        row["difference"] = "a game did not use its declared path"
    return row


def family(job: dict[str, Any]) -> str:
    if job["kind"] == "run":
        if job.get("check_capped"):
            return "capped_run"
        return "greedy_run" if job.get("greedy") else "run"
    if job["kind"] == "branch":
        branch = job["branch"]
        if branch.get("potion"):
            return f"potion_{branch['potion']}_pair"
        if branch.get("group") == "remove":
            return "removal_pair"
        return f"branch_{branch['menu']}"
    return str(job["kind"])


def limited(jobs: list[dict[str, Any]], limits: dict[str, int]) -> list[dict[str, Any]]:
    """At most ``limits[family]`` starts of each family, keeping every job of a kept start
    (both sides of each pair, and every replay of a potion start)."""
    kept: dict[str, list[str]] = defaultdict(list)
    out = []
    for job in jobs:
        name = family(job)
        start = str(job.get("start", {}).get("index")) + str(job.get("seed"))
        starts = kept[name]
        if start not in starts:
            if len(starts) >= limits.get(name, limits.get("branch", 2)):
                continue
            starts.append(start)
        out.append(job)
    return out


def run_pairs(pool: Any, jobs: list[dict[str, Any]], episode: Any) -> list[dict[str, Any]]:
    played = list(pool.map(episode, [game for job in jobs for game in paired(job)]))
    rows = []
    for i, job in enumerate(jobs):
        fast, old = played[2 * i], played[2 * i + 1]
        rows.append(
            {
                "tag": job["tag"],
                "family": family(job),
                **compare(
                    fast,
                    old,
                    job.get("speedups") == SPEEDUPS_V2,
                    job.get("speedups") in POOLED,
                ),
            }
        )
        rows[-1]["timing"] = [fast.get("timing"), old.get("timing")]
        rows[-1]["_fast"] = fast
    return rows


def run_saved_pairs(pool: Any, jobs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Side games from their source games' saves, on the new path and the path before it
    (entity_save_start), each side with its own prefix jobs."""
    from spireshift.entity_game import packed_episode
    from spireshift.entity_round_games import unpack
    from spireshift.entity_save_start import SaveStartDispatch, episode_from_save, prefix_saves

    sides = [
        [{**game, "tag": f"{game['tag']}-saved"} for game in side]
        for side in zip(*(paired(job) for job in jobs), strict=True)
    ]
    rows: list[dict[str, Any]] = []
    played = []
    for name, side in zip(("new", "old"), sides, strict=True):
        dispatch = SaveStartDispatch(pool, packed_episode, prefix_saves, episode_from_save)
        futures = dispatch.submit(dict(enumerate(side)), f"saved-{name}")
        results = [unpack(futures[i].result()) for i in range(len(side))]
        played.append((results, dict(dispatch.stats), dispatch.fell_back()))
    for i, job in enumerate(jobs):
        fast, old = played[0][0][i], played[1][0][i]
        rows.append(
            {"tag": job["tag"], "family": f"saved_{family(job)}", **compare(fast, old, v3=True)}
        )
        rows[-1]["timing"] = [fast.get("timing"), old.get("timing")]
    for name, (_, stats, fell) in zip(("new", "old"), played, strict=True):
        rows[0].setdefault("save_starts", {})[name] = {**stats, "fell_back": fell}
    return rows


def speed_check(trainer: Any, checkpoint: Path, runs: int) -> dict[str, Any]:
    from spireshift.entity_game import episode
    from spireshift.entity_training import atomic_json

    speedups = trainer.plan.get("speedups")
    if speedups not in (SPEEDUPS, SPEEDUPS_V2, *POOLED):
        raise ValueError("This plan does not declare the game speedups")
    area = f"speed-check-v{speedups[-1]}"
    target = trainer.root / "artifacts" / "entity-learning" / area / checkpoint.stem
    if target.exists():
        raise ValueError("These weights already have a speed check; preserved")
    target.mkdir(parents=True)
    # Other training games (main-v12's) may be running: each game here has its own
    # worker and fresh profile, as in training. The frozen inputs and personal profile
    # are still checked before and after.
    before, profile, tools = trainer.guards(others_running=True)
    # Every kind of side game is checked, also in a plan that plays pairs in some rounds.
    plan = {**trainer.plan, "pairs_every": 1}
    common = {
        "model_path": str(checkpoint),
        "out": str(target),
        "maximum_decisions": plan["run_maximum_decisions"],
        "cycle_guard": plan.get("cycle_guard", "v2"),
        "speedups": speedups,
        **trainer.fight_rule(),
        "choice_log": bool(plan.get("choice_log")),
    }
    first = [
        {**common, "kind": "run", "seed": s, "stream": f"{s}|entity-speed", "tag": f"run-{i:03d}"}
        for i, s in enumerate(worlds(301, runs))
    ]
    first += [
        {
            **common,
            "kind": "run",
            "seed": s,
            "stream": f"{s}|entity-speed-greedy",
            "tag": f"greedy-{i:03d}",
            "greedy": True,
            "record": False,
        }
        for i, s in enumerate(worlds(401, 4))
    ]
    first += [
        {
            **common,
            "kind": "run",
            "seed": s,
            "stream": f"{s}|entity-speed-capped",
            "tag": f"capped-{i:03d}",
            "maximum_decisions": 150,
            "check_capped": True,
        }
        for i, s in enumerate(worlds(501, 2))
    ]
    pool = trainer.pool()
    try:
        rows = run_pairs(pool, first, episode)
        own_runs = [r["_fast"] for r in rows if r["family"] == "run"]
        for r in rows:
            r.pop("_fast", None)
        sources = select_sources(own_runs, plan, random.Random("entity-speed-check-sources"), 1)
        save_sources(target / "sources", sources)
        jobs: list[dict[str, Any]] = []
        kinds: list[str] = []
        out, trainer.out = trainer.out, target
        try:
            trainer.own_jobs(jobs, kinds, 2, "speed", checkpoint)
        finally:
            trainer.out = out
        limits = {
            "own_fight": 6,
            "potion_drink_pair": 2,
            "potion_discard_pair": 2,
            "removal_pair": 3,
            "branch": 2,
        }
        second = limited(jobs, limits)
        rows += run_pairs(pool, second, episode)
        if speedups in POOLED:
            rows += run_saved_pairs(pool, second)
        for r in rows:
            r.pop("_fast", None)
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    trainer.check_guards(before, profile, tools)
    totals: dict[str, defaultdict[str, float]] = {
        "new": defaultdict(float),
        "old": defaultdict(float),
    }
    for r in rows:
        for side, timing, seconds in zip(("new", "old"), r["timing"], r["seconds"], strict=True):
            for key, value in (timing or {}).items():
                totals[side][key] += value
            totals[side]["seconds"] += seconds or 0.0
    report = {
        "weights": str(checkpoint),
        "plan": trainer.name,
        "speedups": speedups,
        "pairs": len(rows),
        "identical": sum(r["identical"] for r in rows),
        "by_family": dict(Counter(r["family"] for r in rows)),
        "statuses": dict(Counter(r["status"][1] for r in rows)),
        "decisions": sum(r["decisions"] or 0 for r in rows),
        "sources": {
            "own_fights": len(sources["own_fights"]),
            "branches": len(sources["branches"]),
            "shortfall": sources["shortfall"],
        },
        "seconds": {side: dict(values) for side, values in totals.items()},
        "differences": [r for r in rows if not r["identical"]],
        "games": rows,
    }
    atomic_json(target / "summary.json", report)
    return report
