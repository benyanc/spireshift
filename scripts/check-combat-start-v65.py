"""Live check of game build v65 (combat start): the same games on v64 and on v65.

Run from the working tree that plays the games, with this checkout's interpreter:
    <checkout>/.venv/bin/python <checkout>/scripts/check-combat-start-v65.py
Each case replays a main-v13 game with the weights and random stream it was played with
(saved under artifacts/entity-learning/check-v65-weights), first on game build v64 and
then on v65:

* r0033-run-239 and r0033-run-299, training games that stopped on v64 when a fight's
  rewards were offered before the fight started (a potion error and "Combat rewards are
  not ready").
* Round 20 test game 1 (greedy), whose Act 3 floor 2 fight really ends at once (Fur
  Coat leaves its enemies at 1 HP and Festive Popper deals 9 at combat start); v65 must
  keep offering its rewards.

Every transcript is scanned for map moves into fight rooms and what the host answered.
Writes artifacts/entity-learning/check-v65/replays/report.json. No training, no
optimizer update, nothing promoted.
"""

from __future__ import annotations

import functools
import gzip
import json
import time
from pathlib import Path
from typing import Any

CHECKOUT = Path(__file__).resolve().parents[1]
ROOT = Path.cwd()
OUT = ROOT / "artifacts/entity-learning/check-v65/replays"
SAVED = ROOT / "artifacts/entity-learning/check-v65-weights"
CASES = (
    # name, seed, stream, weights, greedy
    (
        "r0033-run-239",
        "SP1RESH1FTA8EL12528",
        "SP1RESH1FTA8EL12528|entity-r0033",
        SAVED / "play-r0033.pt",
        False,
    ),
    (
        "r0033-run-299",
        "SP1RESH1FTA8EL12588",
        "SP1RESH1FTA8EL12588|entity-r0033",
        SAVED / "play-r0033.pt",
        False,
    ),
    (
        "dev-ema-r0020-0001",
        "SP1RESH1FTA8ED0001",
        "SP1RESH1FTA8ED0001|entity-dev",
        ROOT / "artifacts/entity-learning/main-v13/weights/ema-r0020.pt",
        True,
    ),
)


def fight_entries(transcript: Path) -> list[dict[str, Any]]:
    """Map moves into a fight room, with what the host answered."""
    found = []
    with gzip.open(transcript, "rt") as lines:
        for line in lines:
            record = json.loads(line)
            request, response = record.get("request") or {}, record.get("response") or {}
            ctx = response.get("context") or {}
            if request.get("action") == "select_map_node" and ctx.get("room_type") in (
                "Monster",
                "Elite",
                "Boss",
            ):
                found.append(
                    {
                        **{k: ctx.get(k) for k in ("act", "floor", "room_type")},
                        "decision": response.get("decision"),
                    }
                )
    return found


def main() -> None:
    from spireshift import entity_adapter, entity_game_build
    from spireshift.entity_game import WORKER, episode, init_worker
    from spireshift.entity_training import (
        ADAPTER_V3,
        ADAPTER_V4,
        GAME_BUILD_V64,
        GAME_BUILD_V65,
        PLANS,
    )

    plan = PLANS["main-v13"]
    # Declarations are read from this checkout; builds and games live in the working tree.
    entity_game_build.apply = functools.partial(entity_game_build.apply, source=CHECKOUT)  # type: ignore[assignment]
    entity_adapter.apply = functools.partial(entity_adapter.apply, source=CHECKOUT)  # type: ignore[assignment]
    OUT.mkdir(parents=True, exist_ok=False)
    report: dict[str, Any] = {"games": []}
    for label, build, adapter in (
        ("v64", GAME_BUILD_V64, ADAPTER_V3),
        ("v65", GAME_BUILD_V65, ADAPTER_V4),
    ):
        WORKER.clear()
        init_worker(str(ROOT), plan["projection"], plan["host"], None, build, adapter)
        for name, seed, stream, weights, greedy in CASES:
            tag = f"{label}-{name}"
            began = time.monotonic()
            result = episode(
                {
                    "kind": "run",
                    "seed": seed,
                    "stream": stream,
                    "tag": tag,
                    "model_path": str(weights),
                    "out": str(OUT),
                    "greedy": greedy,
                    "record": False,
                    "maximum_decisions": plan["run_maximum_decisions"],
                    "cycle_guard": plan.get("cycle_guard", "v2"),
                    "speedups": plan["speedups"],
                    "keep_record": True,
                }
            )
            transcript = OUT / "probes" / tag / "worker/private-transcript.jsonl.gz"
            entries = fight_entries(transcript) if transcript.exists() else []
            row = {
                "case": name,
                "build": label,
                "seed": seed,
                "weights": str(weights.relative_to(ROOT)),
                "status": result.get("status"),
                "maximum_floor": result.get("maximum_floor"),
                "completed_acts": result.get("completed_acts"),
                "error": result.get("error"),
                "seconds": round(time.monotonic() - began, 1),
                "fight_entries": len(entries),
                "entered_as_rewards": [e for e in entries if e["decision"] != "combat_play"],
            }
            report["games"].append(row)
            print(json.dumps(row), flush=True)
    (OUT / "report.json").write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
