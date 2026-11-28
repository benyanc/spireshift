"""Run the privileged fight-lookahead diagnostic beside the plain frozen model.

Each declared world is played twice from a fresh normal start with the same
frozen round-64 final: once plainly, once with best-of-N fight lookahead. Both
games bind the effect-free cycle guard. No optimizer update, label, promotion
or source-state change occurs. Fresh declared worlds only; never final-test
worlds and never a replay of an earlier uncertain game.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from spireshift.engine_learning import identified
from spireshift.engine_native import _running_games, _shared_snapshot
from spireshift.engine_qualification import _sha_file
from spireshift.native_a8_boss_checks import SHARED_PROFILE
from spireshift.native_a8_tactical_session import frozen
from spireshift.native_cycle_guard_v2 import using_cycle_guard
from spireshift.native_lookahead_diagnostic_v1 import SCHEMA
from spireshift.native_lookahead_diagnostic_v1 import play as lookahead_play
from spireshift.native_normalization_inputs_v2 import context, load
from spireshift.native_normalized_actor_v1 import load as load_state
from spireshift.native_normalized_actor_v1 import using_correction_scoring
from spireshift.native_qualified_learning_worker_v3 import play as plain_play
from spireshift.native_win4_game import write

PLANS: dict[str, dict[str, Any]] = {
    "control": {
        "area": "artifacts/native-lookahead-diagnostic/control-v5",
        "worlds": ["SP1RESH1FTA8LKA005"],
        "players": [2],
        "samples": 2,
        "parallel": 2,
        "max_searches": 4,
        "acts": [1],
        "deadline_seconds": 280,
    },
    "panel": {
        "area": "artifacts/native-lookahead-diagnostic/panel-v1",
        "worlds": [f"SP1RESH1FTA8LKA{i:03d}" for i in range(101, 109)],
        "players": [2, 3],
        "samples": 8,
        "parallel": 4,
        "max_searches": 10_000,
        "acts": [1, 2, 3],
        "deadline_seconds": 6 * 3600,
    },
}
METHOD = "raw"
PROBE_WALL_SECONDS = 120


def summary(result: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "outcome",
        "native_decisions",
        "maximum_act",
        "maximum_floor",
        "completed_acts",
        "bosses_reached",
        "bosses_cleared",
        "native_cpu_seconds",
    )
    return {k: result.get(k) for k in keys}


def run(root: Path, name: str) -> dict[str, Any]:
    plan = PLANS[name]
    cfg = load(root)
    base = context(root, cfg)
    ctx = {
        **base,
        "config": {
            "plan": {
                **cfg["game_limits"],
                "episode_wall_seconds": plan["deadline_seconds"],
                "probe_wall_seconds": PROBE_WALL_SECONDS,
            }
        },
    }
    before = frozen(root, base)
    profile = _shared_snapshot(Path.home() / SHARED_PROFILE)
    out = root / plan["area"]
    if (out / "report.json").exists():
        return identified(out / "report.json")
    if out.exists() or _running_games():
        raise ValueError("Preserve existing diagnostic evidence and close STS2/other workers")
    out.mkdir(parents=True)
    deadline = time.monotonic() + plan["deadline_seconds"]
    rows = []
    with using_correction_scoring(), using_cycle_guard():
        for p in plan["players"]:
            path = root / cfg["workspace"] / "chunks" / f"fit-p{p}-{METHOD}-r064/shared.json"
            source_sha = _sha_file(path)
            state, identifier = load_state(path)
            for i, seed in enumerate(plan["worlds"], 1):
                for arm in ("plain", "lookahead"):
                    task = {
                        "key": f"{name}-{i:04d}-p{p}-{arm}",
                        "seed": seed,
                        "seed_id": i,
                        "player": p,
                        "round": 1,
                        "partition": "control",
                        "arm": "shared",
                    }
                    target = out / task["key"]
                    target.mkdir()
                    started = time.monotonic()
                    if arm == "plain":
                        result = plain_play(
                            {**base, "config": {"plan": cfg["game_limits"]}},
                            task,
                            target,
                            state,
                            deadline,
                        )
                    else:
                        result = lookahead_play(
                            ctx,
                            task,
                            target,
                            state,
                            deadline,
                            samples=plan["samples"],
                            parallel=plan["parallel"],
                            max_searches=plan["max_searches"],
                            acts=tuple(plan["acts"]),
                        )
                    row = {
                        "arm": arm,
                        "player": p,
                        "seed": seed,
                        "state_id": identifier,
                        "wall_seconds": round(time.monotonic() - started, 1),
                        **summary(result),
                    }
                    if arm == "lookahead":
                        row.update(
                            {
                                k: result[k]
                                for k in (
                                    "searches",
                                    "probe_count",
                                    "probe_wall_seconds_summed",
                                    "probe_native_cpu_seconds",
                                    "lookahead_schedule",
                                )
                            }
                        )
                    rows.append(row)
                    (out / "progress.json").write_text(json.dumps(rows, indent=1) + "\n")
                    print(json.dumps({k: v for k, v in row.items() if k != "searches"}))
            if _sha_file(path) != source_sha or load_state(path) != (state, identifier):
                raise ValueError("A frozen final state or its full Adam changed")
    if frozen(root, base) != before or _shared_snapshot(Path.home() / SHARED_PROFILE) != profile:
        raise ValueError("Frozen inputs or personal profile changed")
    return write(
        out / "report.json",
        {
            "schema_version": SCHEMA,
            "plan": name,
            "settings": {k: v for k, v in plan.items() if k != "area"},
            "games": rows,
            "privileged": True,
            "training_labels": 0,
            "optimizer_updates": 0,
            "counts_against_whole_run_objective": False,
            "frozen_checks": before,
            "sources": {
                p: _sha_file(root / p)
                for p in (
                    "src/spireshift/native_lookahead_diagnostic_v1.py",
                    "src/spireshift/native_lookahead_control_v1.py",
                    "src/spireshift/native_cycle_guard_v2.py",
                )
            },
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", choices=sorted(PLANS))
    args = parser.parse_args()
    report = run(Path.cwd(), args.plan)
    print(json.dumps({k: v for k, v in report.items() if k not in {"games", "sources"}}))
