"""Paired live check of the game speedups (entity_choice_fast, converter v18).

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
"""

from __future__ import annotations

import pickle
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from spireshift.entity_choice_fast import SPEEDUPS
from spireshift.entity_sources import save_sources, select_sources

# Fields that differ between the two plays of one game by construction.
VOLATILE = ("tag", "seconds", "timing", "native_cpu_seconds", "speedups", "record")
CHECK_PREFIX = "SP1RESH1FTA8EZ"  # trace worlds (entity_training.TRACE_PREFIX), from 301 on


def worlds(first: int, count: int) -> list[str]:
    return [f"{CHECK_PREFIX}{n:04d}" for n in range(first, first + count)]


def paired(job: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """The same game on the new path (speedups, verified ids) and the original path."""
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


def compare(fast: dict[str, Any], old: dict[str, Any]) -> dict[str, Any]:
    a = {k: v for k, v in fast.items() if k not in VOLATILE}
    b = {k: v for k, v in old.items() if k not in VOLATILE}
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
    if fast.get("speedups") != SPEEDUPS or "speedups" in old:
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
        rows.append({"tag": job["tag"], "family": family(job), **compare(fast, old)})
        rows[-1]["timing"] = [fast.get("timing"), old.get("timing")]
        rows[-1]["_fast"] = fast
    return rows


def speed_check(trainer: Any, checkpoint: Path, runs: int) -> dict[str, Any]:
    from spireshift.entity_game import episode
    from spireshift.entity_training import atomic_json

    if trainer.plan.get("speedups") != SPEEDUPS:
        raise ValueError("This plan does not declare the game speedups")
    target = trainer.root / "artifacts" / "entity-learning" / "speed-check-v1" / checkpoint.stem
    if target.exists():
        raise ValueError("These weights already have a speed check; preserved")
    target.mkdir(parents=True)
    # Other training games (main-v12's) may be running: each game here has its own
    # worker and fresh profile, as in training. The frozen inputs and personal profile
    # are still checked before and after.
    before, profile, tools = trainer.guards(others_running=True)
    plan = trainer.plan
    common = {
        "model_path": str(checkpoint),
        "out": str(target),
        "maximum_decisions": plan["run_maximum_decisions"],
        "cycle_guard": plan.get("cycle_guard", "v2"),
        "speedups": SPEEDUPS,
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
        "speedups": SPEEDUPS,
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
