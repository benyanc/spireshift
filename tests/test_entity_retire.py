"""Finished entity-learning runs drop their bulky parts; kept, recent and other folders stay."""

from __future__ import annotations

import os
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from spireshift.entity_retire import BULKY, RECENT_SECONDS, compact_earlier_runs


def make_run(parent: Path, name: str, age: float) -> Path:
    run = parent / name
    (run / "weights").mkdir(parents=True)
    (run / "weights" / "play-r0001.pt").write_bytes(b"w")
    (run / "progress.json").write_text("{}")
    (run / "trainer-state.pt").write_bytes(b"x" * 100)
    for folder in ("critic-history", "round-games/r0002", "probes/r0001-run-1"):
        (run / folder).mkdir(parents=True)
        (run / folder / "data").write_bytes(b"y" * 10)
    failure = run / "save-start-failures" / "r0001-run-1"
    (failure / "probe").mkdir(parents=True)
    (failure / "probe" / "log").write_bytes(b"z" * 10)
    (failure / "failure.json").write_text("{}")
    stamp = time.time() - age
    for path in [*run.rglob("*"), run]:
        os.utime(path, (stamp, stamp))
    return run


def test_compacts_only_finished_unkept_runs(tmp_path: Path) -> None:
    old = RECENT_SECONDS + 3600
    finished = make_run(tmp_path, "main-v24", old)
    control = make_run(tmp_path, "control-v24", old)
    origin = make_run(tmp_path, "main-v26", old)
    current = make_run(tmp_path, "main-v27", old)
    live = make_run(tmp_path, "control-v27", 60)
    other = make_run(tmp_path, "game-build-v65", old)

    compacted, freed = compact_earlier_runs(tmp_path, [current, origin])

    assert compacted == ["control-v24", "main-v24"]
    assert freed == 2 * (100 + 3 * 10 + 10)
    for run in (finished, control):
        assert not any((run / name).exists() for name in BULKY)
        assert not (run / "save-start-failures" / "r0001-run-1" / "probe").exists()
        assert (run / "save-start-failures" / "r0001-run-1" / "failure.json").exists()
        assert (run / "progress.json").exists()
        assert (run / "weights" / "play-r0001.pt").exists()
    for run in (origin, current, live, other):
        assert (run / "trainer-state.pt").exists()
        assert (run / "probes").exists()

    assert compact_earlier_runs(tmp_path, [current, origin]) == ([], 0)


def test_missing_parent(tmp_path: Path) -> None:
    assert compact_earlier_runs(tmp_path / "absent", []) == ([], 0)


def test_low_disk_stops_between_rounds(tmp_path: Path, monkeypatch: Any) -> None:
    from spireshift import entity_training

    out = tmp_path / "entity-learning" / "main-v99"
    out.mkdir(parents=True)
    trainer = SimpleNamespace(out=out, plan={"min_free_gb": 20})
    usage = SimpleNamespace(total=0, used=0, free=5e9)
    monkeypatch.setattr("shutil.disk_usage", lambda _: usage)
    stop = entity_training.Trainer.stop_requested
    assert stop(trainer, 3) == entity_training.LOW_DISK  # type: ignore[arg-type]
    usage.free = 50e9
    assert stop(trainer, 3) is None  # type: ignore[arg-type]
    # Folders outside entity-learning (tests, other tools) are never stopped for disk.
    trainer.out = tmp_path / "elsewhere"
    usage.free = 1.0
    assert stop(trainer, 3) is None  # type: ignore[arg-type]
