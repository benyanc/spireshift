"""Do games on Linux come out exactly as on the Mac? (docs/linux-cloud-v1.md)

``mac`` plays a fixed set of games on the Mac with given weights: sampled training
runs, greedy test runs and a capped run, then, from those runs' own sources as the
plan chooses them, practice fights and paired branches. It saves the job list and
every result. ``linux`` plays the very same jobs (same weights, worlds and draw
streams) inside the Linux container. ``compare`` then requires the two results of
each game to be identical in everything but timings: status, every recorded step
(answers, packed model inputs, probabilities, values, facts, encodings), fights,
choices and final inputs, as the speed check did for the converter (entity_speed_check).

Reports only: nothing is trained, the games never become experience, and each game has
its own worker and fresh profile as in training. Both sides check the frozen inputs
before and after (the Mac its frozen chain, Linux the Mac snapshot's file list).
"""

from __future__ import annotations

import json
import pickle
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from spireshift.entity_speed_check import (
    VOLATILE,
    family,
    first_difference,
    limited,
    worlds,
)

AREA = Path("artifacts/entity-learning/linux-check-v1")
# The model runs on the CPU in game workers: macOS (Accelerate) and Linux (OpenBLAS)
# round its matrix sums differently in the last digits, so probabilities, values and the
# branch weights made from them may differ by up to about 1e-5. Everything else (the game,
# every model input, every answer) must be exactly equal.
RELATIVE = 1e-4
ABSOLUTE = 1e-5


def floats_apart(
    a: Any, b: Any, path: str = "", seen: dict[str, float] | None = None
) -> str | None:
    """None when equal except floats within tolerance (largest gap per key in ``seen``);
    else where they first differ."""
    seen = {} if seen is None else seen
    if isinstance(a, float) and isinstance(b, float):
        gap = abs(a - b)
        if gap > max(ABSOLUTE, RELATIVE * max(abs(a), abs(b))):
            return f"{path}: {a!r} != {b!r}"
        key = path.rsplit("/", 1)[-1]
        seen[key] = max(seen.get(key, 0.0), gap)
        return None
    if type(a) is not type(b):
        return f"{path or '/'}: type {type(a).__name__} != {type(b).__name__}"
    if isinstance(a, dict):
        if list(a) != list(b):
            return f"{path or '/'}: keys differ"
        for key in a:
            found = floats_apart(a[key], b[key], f"{path}/{key}", seen)
            if found:
                return found
        return None
    if isinstance(a, list | tuple):
        if len(a) != len(b):
            return f"{path or '/'}: length {len(a)} != {len(b)}"
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            found = floats_apart(x, y, f"{path}/{i}", seen)
            if found:
                return found
        return None
    import dataclasses

    import numpy as np

    if hasattr(a, "detach"):  # torch tensors
        a, b = a.detach().cpu().numpy(), b.detach().cpu().numpy()
    if isinstance(a, np.ndarray):
        if a.shape != b.shape or a.dtype != b.dtype:
            return f"{path}: array {a.shape}/{a.dtype} != {b.shape}/{b.dtype}"
        if a.dtype.kind != "f":
            return None if np.array_equal(a, b) else f"{path}: arrays differ"
        if not np.allclose(a, b, rtol=RELATIVE, atol=ABSOLUTE):
            return f"{path}: float arrays differ beyond tolerance"
        key = path.rsplit("/", 1)[-1]
        gap = float(np.max(np.abs(a - b))) if a.size else 0.0
        seen[key] = max(seen.get(key, 0.0), gap)
        return None
    if dataclasses.is_dataclass(a) and not isinstance(a, type):
        return floats_apart(vars(a), vars(b), path, seen)
    return None if a == b else f"{path or '/'}: {str(a)[:80]} != {str(b)[:80]}"


def folder(root: Path, checkpoint: Path) -> Path:
    return root / AREA / checkpoint.stem


def play(trainer: Any, jobs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    from spireshift.entity_game import episode

    pool = trainer.pool()
    try:
        return list(pool.map(episode, jobs))
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def mac(trainer: Any, checkpoint: Path, runs: int) -> dict[str, Any]:
    from spireshift import entity_platform
    from spireshift.entity_sources import save_sources, select_sources

    if entity_platform.name() is not None:
        raise ValueError("The reference side plays on the Mac")
    target = folder(trainer.root, checkpoint)
    if target.exists():
        raise ValueError("These weights already have a Linux check; preserved")
    (target / "mac").mkdir(parents=True)
    before, profile, tools = trainer.guards()
    plan = trainer.plan
    common = {
        "model_path": str(checkpoint),
        "maximum_decisions": plan["run_maximum_decisions"],
        "cycle_guard": plan.get("cycle_guard", "v2"),
        "speedups": plan.get("speedups"),
        "choice_log": bool(plan.get("choice_log")),
    }
    first = [
        {**common, "kind": "run", "seed": s, "stream": f"{s}|entity-linux", "tag": f"run-{i:03d}"}
        for i, s in enumerate(worlds(601, runs))
    ]
    first += [
        {
            **common,
            "kind": "run",
            "seed": s,
            "stream": f"{s}|entity-linux-greedy",
            "tag": f"greedy-{i:03d}",
            "greedy": True,
            "record": False,
        }
        for i, s in enumerate(worlds(701, 2))
    ]
    first.append(
        {
            **common,
            "kind": "run",
            "seed": worlds(801, 1)[0],
            "stream": f"{worlds(801, 1)[0]}|entity-linux-capped",
            "tag": "capped-000",
            "maximum_decisions": 150,
            "check_capped": True,
        }
    )
    for job in first:
        job["out"] = str(target / "mac")
    played = play(trainer, first)
    sources = select_sources(
        [r for j, r in zip(first, played, strict=True) if family(j) == "run"],
        plan,
        random.Random("entity-linux-check-sources"),
        1,
    )
    save_sources(target / "sources", sources)
    second: list[dict[str, Any]] = []
    kinds: list[str] = []
    out, trainer.out = trainer.out, target
    try:
        trainer.own_jobs(second, kinds, 2, "linux", checkpoint)
    finally:
        trainer.out = out
    limits = {"own_fight": 4, "potion_drink_pair": 1, "potion_discard_pair": 1, "removal_pair": 2}
    second = limited(second, {**limits, "branch": 1})
    for job in second:
        job["out"] = str(target / "mac")
    played += play(trainer, second)
    trainer.check_guards(before, profile, tools)
    jobs = first + second
    (target / "jobs.pkl").write_bytes(pickle.dumps(jobs))
    (target / "mac.pkl").write_bytes(pickle.dumps(played))
    return summary(jobs, played)


def linux(trainer: Any, checkpoint: Path, sample: bool) -> dict[str, Any]:
    """Play the Mac's jobs here; ``sample``: only the first job of each kind."""
    from spireshift import entity_platform

    if entity_platform.name() is None:
        raise ValueError("This side plays in the Linux container")
    target = folder(trainer.root, checkpoint)
    side = f"linux-{entity_platform.machine()}"
    if (target / f"{side}.pkl").exists():
        raise ValueError(f"The {side} side was already played; preserved")
    jobs: list[dict[str, Any]] = pickle.loads((target / "jobs.pkl").read_bytes())  # noqa: S301
    chosen = list(range(len(jobs)))
    if sample:
        firsts: dict[str, int] = {}
        for i, job in enumerate(jobs):
            firsts.setdefault(family(job), i)
        chosen = sorted(firsts.values())
    (target / side).mkdir()
    picked = [{**jobs[i], "out": str(target / side)} for i in chosen]
    before, profile, tools = trainer.guards()
    played = play(trainer, picked)
    trainer.check_guards(before, profile, tools)
    (target / f"{side}.pkl").write_bytes(pickle.dumps({"jobs": chosen, "results": played}))
    (target / f"{side}-platform.json").write_text(json.dumps(entity_platform.describe(), indent=1))
    return summary(picked, played)


def summary(jobs: list[dict[str, Any]], played: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "games": len(played),
        "by_family": dict(Counter(family(j) for j in jobs)),
        "statuses": dict(Counter(r.get("status") for r in played)),
        "decisions": sum(r.get("decisions") or 0 for r in played),
        "seconds": round(sum(r.get("seconds") or 0.0 for r in played), 1),
    }


def compare(root: Path, checkpoint: Path, side: str) -> dict[str, Any]:
    target = folder(root, checkpoint)
    all_jobs = pickle.loads((target / "jobs.pkl").read_bytes())  # noqa: S301
    all_mac = pickle.loads((target / "mac.pkl").read_bytes())  # noqa: S301
    other = pickle.loads((target / f"{side}.pkl").read_bytes())  # noqa: S301
    jobs = [all_jobs[i] for i in other["jobs"]]
    mac_side = [all_mac[i] for i in other["jobs"]]
    linux_side = other["results"]
    rows = []
    for job, a, b in zip(jobs, mac_side, linux_side, strict=True):
        x = {k: v for k, v in a.items() if k not in VOLATILE}
        y = {k: v for k, v in b.items() if k not in VOLATILE}
        same = pickle.dumps(x) == pickle.dumps(y)
        row: dict[str, Any] = {
            "tag": job["tag"],
            "family": family(job),
            "status": [a.get("status"), b.get("status")],
            "decisions": [a.get("decisions"), b.get("decisions")],
            "seconds": [a.get("seconds"), b.get("seconds")],
            "identical": same,
        }
        gaps: dict[str, float] = {}
        apart = None if same else floats_apart(x, y, "", gaps)
        row["same_play"] = apart is None
        if gaps:
            row["float_gaps"] = {k: v for k, v in gaps.items() if v > 0}
        if apart is not None:
            row["difference"] = apart
            row["first_exact_difference"] = first_difference(x, y)
            row["errors"] = [a.get("error"), b.get("error")]
        rows.append(row)
    seconds = [sum(r["seconds"][i] or 0.0 for r in rows) for i in (0, 1)]
    report = {
        "weights": str(checkpoint),
        "games": len(rows),
        "identical": sum(r["identical"] for r in rows),
        "same_play": sum(r["same_play"] for r in rows),
        "largest_float_gaps": largest(rows),
        "by_family": dict(Counter(r["family"] for r in rows)),
        "decisions": sum(r["decisions"][0] or 0 for r in rows),
        "game_seconds": {"mac": round(seconds[0], 1), "linux": round(seconds[1], 1)},
        "side": side,
        "platform": json.loads((target / f"{side}-platform.json").read_text()),
        "differences": [r for r in rows if not r["same_play"]],
        "games_detail": rows,
    }
    (target / f"summary-{side}.json").write_text(json.dumps(report, indent=1) + "\n")
    return report


def largest(rows: list[dict[str, Any]]) -> dict[str, float]:
    out: dict[str, float] = {}
    for row in rows:
        for key, gap in row.get("float_gaps", {}).items():
            out[key] = max(out.get(key, 0.0), gap)
    return out


def main(argv: list[str]) -> None:
    import argparse

    from spireshift.entity_training import Trainer

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("side", choices=["mac", "linux", "compare"])
    parser.add_argument("plan")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--runs", type=int, default=6)
    parser.add_argument("--processes", type=int, default=4)
    parser.add_argument("--sample", action="store_true", help="linux: one game of each kind")
    parser.add_argument("--linux-side", default="linux-arm64", help="compare: which Linux side")
    args = parser.parse_args(argv)
    root = Path.cwd()
    checkpoint = args.checkpoint.resolve()
    if args.side == "compare":
        report = compare(root, checkpoint, args.linux_side)
        shown = (
            "games",
            "identical",
            "same_play",
            "largest_float_gaps",
            "decisions",
            "game_seconds",
            "differences",
        )
        print(json.dumps({k: report[k] for k in shown}, indent=1))
        return
    trainer = Trainer(root, args.plan)
    trainer.plan = {**trainer.plan, "processes": args.processes}
    if args.side == "mac":
        report = mac(trainer, checkpoint, args.runs)
    else:
        report = linux(trainer, checkpoint, args.sample)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
