"""Replay one recorded failed game step by step on a chosen game build.

Diagnostic only: no model, no learning. Every step sends the recorded game's own
native action (by its place in the recorded action list, checked to carry the same
verb and label on the replayed screen). With game build v63 the stale reward screen
should come back and the last recorded step should fail; with v64 the screen after
the map move should be the next room instead.

    PYTHONPATH=src uv run --no-sync python scripts/verify-reward-release-v1.py \
        PROBE_DIR OUT_DIR v63|v64
"""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path
from typing import Any


def lines(path: Path) -> list[dict[str, Any]]:
    with gzip.open(path, "rt") as handle:
        return [json.loads(line) for line in handle]


def main() -> None:
    from spireshift import entity_game
    from spireshift.entity_training import (
        ADAPTER_V2,
        ADAPTER_V3,
        GAME_BUILD_V63,
        GAME_BUILD_V64,
        HOST_V61,
        PROJECTION_V5,
    )
    from spireshift.native_qualified_learning_worker_v1 import LearningWorker

    probe, out, build = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    game_build, adapter = {
        "v63": (GAME_BUILD_V63, ADAPTER_V2),
        "v64": (GAME_BUILD_V64, ADAPTER_V3),
    }[build]
    root = Path.cwd()
    failure = json.loads((probe / "failure.json").read_text())
    observations = lines(probe / "worker/public-observations.jsonl.gz")
    receipts = lines(probe / "worker/public-receipts.jsonl.gz")
    entity_game.init_worker(str(root), PROJECTION_V5, HOST_V61, None, game_build, adapter)
    native = LearningWorker(entity_game.WORKER["ctx"], out / "worker")
    report: dict[str, Any] = {"probe": str(probe), "build": build, "seed": failure["seed"]}
    try:
        current = native.request("mount", seed=failure["seed"], timeout=25)
        for i, receipt in enumerate(receipts):
            recorded = observations[i]["snapshot"]["bound_actions"]["actions"]
            live = current["snapshot"]["bound_actions"]["actions"]
            ids = [a["bound_action_id"] for a in recorded]
            index = ids.index(receipt["action"]["bound_action_id"])
            same = [(a["verb"], a["label"]) for a in live] == [
                (a["verb"], a["label"]) for a in recorded
            ]
            if not same:
                report.update(stopped_at=i, reason="menu differs from the recorded game")
                report["live_kind"] = current["snapshot"]["interaction"]["kind"]
                report["live_labels"] = [a["label"] for a in live][:12]
                report["recorded_kind"] = observations[i]["snapshot"]["interaction"]["kind"]
                break
            try:
                current = native.request(
                    "step",
                    snapshot_id=current["snapshot"]["snapshot_id"],
                    action_index=index,
                    timeout=20,
                )
            except Exception as error:  # the recorded failure, reproduced
                report.update(stopped_at=i, reason=f"step failed: {error}"[:400])
                break
        else:
            report.update(stopped_at=len(receipts), reason="every recorded step replayed")
            report["live_kind"] = current["snapshot"]["interaction"]["kind"]
            report["live_floor"] = current["snapshot"]["persistent"]["content"]["run"]["floor"]
            report["live_labels"] = [
                a["label"] for a in current["snapshot"]["bound_actions"]["actions"]
            ][:12]
    finally:
        try:
            native.close()
        except Exception as error:
            report["close_error"] = str(error)[:200]
    report["recorded_steps"] = len(receipts)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
