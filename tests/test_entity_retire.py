"""Runs that are done with drop their bulky parts; paused, source and recent ones stay."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from spireshift.entity_retire import (
    BULKY,
    RECENT_SECONDS,
    RETIRED,
    compact_earlier_runs,
    retire,
    retirement,
    tidy_probes,
)

OLD = RECENT_SECONDS + 3600


def plan(rounds: int = 2, origin: str | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {"rounds": rounds}
    if origin:
        out["continue_from"] = {"area": f"artifacts/entity-learning/{origin}", "round": "latest"}
    return out


def age(run: Path, seconds: float) -> None:
    stamp = time.time() - seconds
    for path in [*run.rglob("*"), run]:
        os.utime(path, (stamp, stamp))


def make_run(parent: Path, name: str, seconds: float, rounds: int = 2, state: bool = True) -> Path:
    run = parent / name
    (run / "weights").mkdir(parents=True)
    (run / "weights" / "play-r0001.pt").write_bytes(b"w")
    (run / "progress.json").write_text(json.dumps({"rounds": [{}] * rounds}))
    if state:
        (run / "trainer-state.pt").write_bytes(b"x" * 100)
    for folder in ("critic-history", "round-games/r0002", "probes/r0001-run-1"):
        (run / folder).mkdir(parents=True)
        (run / folder / "data").write_bytes(b"y" * 10)
    failure = run / "save-start-failures" / "r0001-run-1"
    (failure / "probe").mkdir(parents=True)
    (failure / "probe" / "log").write_bytes(b"z" * 10)
    (failure / "failure.json").write_text("{}")
    age(run, seconds)
    return run


def whole(run: Path) -> bool:
    return (run / "round-games").exists() and (run / "probes").exists()


def test_compacts_only_finished_unkept_runs(tmp_path: Path) -> None:
    finished = make_run(tmp_path, "main-v24", OLD)
    control = make_run(tmp_path, "control-v24", OLD)
    origin = make_run(tmp_path, "main-v26", OLD)
    current = make_run(tmp_path, "main-v27", OLD)
    live = make_run(tmp_path, "control-v27", 60)
    other = make_run(tmp_path, "game-build-v65", OLD)
    plans = {n: plan() for n in ("main-v24", "control-v24", "main-v26", "main-v27", "control-v27")}

    compacted, freed, kept = compact_earlier_runs(tmp_path, [current, origin], plans)

    assert compacted == ["control-v24", "main-v24"]
    assert freed == 2 * (100 + 3 * 10 + 10)
    assert list(kept) == ["control-v27"]
    for run in (finished, control):
        assert not any((run / name).exists() for name in BULKY)
        assert not (run / "save-start-failures" / "r0001-run-1" / "probe").exists()
        assert (run / "save-start-failures" / "r0001-run-1" / "failure.json").exists()
        assert (run / "progress.json").exists()
        assert (run / "weights" / "play-r0001.pt").exists()
    for run in (origin, current, live, other):
        assert (run / "trainer-state.pt").exists() and whole(run)

    assert compact_earlier_runs(tmp_path, [current, origin], plans)[:2] == ([], 0)


def test_a_paused_run_is_never_compacted_however_long_it_waited(tmp_path: Path) -> None:
    """The bug: main-v28, paused at round 10 of many for over twelve hours, would have lost
    its saved state to the next run (or control) that started."""
    paused = make_run(tmp_path, "main-v28", 40 * 24 * 3600, rounds=1)
    unknown = make_run(tmp_path, "main-v77", OLD, rounds=1)
    unreadable = make_run(tmp_path, "main-v20", OLD)
    (unreadable / "progress.json").write_text("{")
    age(unreadable, OLD)
    plans = {"main-v28": plan(100), "main-v20": plan()}

    compacted, freed, kept = compact_earlier_runs(tmp_path, [], plans)

    assert (compacted, freed) == ([], 0)
    assert kept["main-v28"] == "it can be resumed after round 1 of 100"
    assert set(kept) == {"main-v28", "main-v77", "main-v20"}
    assert all(whole(r) for r in (paused, unknown, unreadable))


def test_a_retired_run_goes_and_one_that_cannot_resume_goes(tmp_path: Path) -> None:
    paused = make_run(tmp_path, "main-v27", OLD, rounds=1)
    stateless = make_run(tmp_path, "main-v25", OLD, rounds=1, state=False)
    plans = {"main-v27": plan(100), "main-v25": plan(100)}
    assert retirement(paused) is None
    assert retire(paused, "main-v29", "replaced by main-v29")
    assert not retire(paused, "main-v29", "again")
    assert retirement(paused) == "replaced by main-v29"

    # The note itself is a fresh write; it must not restart the twelve-hour wait.
    compacted, _, _ = compact_earlier_runs(tmp_path, [], plans)
    assert compacted == ["main-v25", "main-v27"]
    assert not (paused / "trainer-state.pt").exists() and not whole(stateless)
    assert (paused / RETIRED).exists() and (paused / "weights").exists()

    with pytest.raises(ValueError, match="No run folder"):
        retire(tmp_path / "game-build-v65", "x", "y")


def test_a_retired_run_still_writing_waits(tmp_path: Path) -> None:
    run = make_run(tmp_path, "main-v27", OLD, rounds=1)
    retire(run, "main-v29", "replaced")
    (run / "progress.json").write_text(json.dumps({"rounds": [{}]}))
    _, _, kept = compact_earlier_runs(tmp_path, [], {"main-v27": plan(100)})
    assert "12 hours" in kept["main-v27"]


def test_a_source_stays_while_its_run_has_no_state_of_its_own(tmp_path: Path) -> None:
    source = make_run(tmp_path, "main-v28", OLD)
    young = make_run(tmp_path, "main-v29", OLD, rounds=0, state=False)
    plans = {"main-v28": plan(), "main-v29": plan(100, "main-v28")}
    _, _, kept = compact_earlier_runs(tmp_path, [], plans)
    assert kept["main-v28"] == "another run would start again from it" and whole(source)
    assert whole(young)
    (young / "trainer-state.pt").write_bytes(b"s")
    (young / "progress.json").write_text(json.dumps({"rounds": [{}]}))
    age(young, OLD)
    assert compact_earlier_runs(tmp_path, [], plans)[0] == ["main-v28"]


def test_the_runs_own_finished_control_goes_at_once(tmp_path: Path) -> None:
    control = make_run(tmp_path, "control-v29", 60)
    plans = {"control-v29": plan(2)}
    assert compact_earlier_runs(tmp_path, [], plans)[0] == []
    done = compact_earlier_runs(tmp_path, [], plans, finished_check="control-v29")
    assert done[0] == ["control-v29"] and (control / "progress.json").exists()
    half = make_run(tmp_path, "control-v30", 60, rounds=1)
    plans["control-v30"] = plan(2)
    assert compact_earlier_runs(tmp_path, [], plans, finished_check="control-v30")[0] == []
    assert whole(half)


def test_missing_parent(tmp_path: Path) -> None:
    assert compact_earlier_runs(tmp_path / "absent", [], {}) == ([], 0, {})


def test_old_probes_go_and_failure_reasons_stay(tmp_path: Path) -> None:
    for name, failed in (
        ("r0001-run-000", False),
        ("r0002-run-337", True),
        ("dev-ema-r0002-0001", False),
        ("r0007-run-000", False),
        ("notes", False),
    ):
        folder = tmp_path / "probes" / name
        (folder / "worker").mkdir(parents=True)
        (folder / "worker" / "log").write_text("log")
        if failed:
            (folder / "failure.json").write_text("{}")
    assert tidy_probes(tmp_path, 3) == 3
    assert sorted(p.name for p in (tmp_path / "probes").iterdir()) == [
        "notes",
        "r0002-run-337",
        "r0007-run-000",
    ]
    assert [p.name for p in (tmp_path / "probes" / "r0002-run-337").iterdir()] == ["failure.json"]
    assert tidy_probes(tmp_path, 3) == 0 and tidy_probes(tmp_path / "absent", 3) == 0


def record(rounds: int, **extra: Any) -> dict[str, Any]:
    rows = [{"round": k + 1} for k in range(rounds)]
    return {"plan": "main-v29", "started": "t", "rounds": rows, **extra}


@pytest.mark.parametrize("stopped", ["before_state", "after_state", "after_record"])
def test_a_stop_between_the_two_saves_loses_neither(tmp_path: Path, stopped: str) -> None:
    from spireshift.entity_training import NEXT_PROGRESS, atomic_json, settled_progress

    before, after = record(3), record(4, next_world=9)
    atomic_json(tmp_path / "progress.json", after if stopped == "after_record" else before)
    atomic_json(tmp_path / NEXT_PROGRESS, after)
    state_round = 3 if stopped == "before_state" else 4
    held = json.loads((tmp_path / "progress.json").read_text())

    settled = settled_progress(tmp_path, held, state_round)

    assert len(settled["rounds"]) == state_round
    assert not (tmp_path / NEXT_PROGRESS).exists()
    assert json.loads((tmp_path / "progress.json").read_text()) == settled
    assert ("recovered_saves" in settled) == (stopped == "after_state")


def test_a_record_that_does_not_fit_the_state_is_refused(tmp_path: Path) -> None:
    from spireshift.entity_training import NEXT_PROGRESS, atomic_json, settled_progress

    held = record(3)
    other = {**record(4), "started": "another run"}
    atomic_json(tmp_path / NEXT_PROGRESS, other)
    assert settled_progress(tmp_path, held, 4) == held  # the caller then refuses to resume
    assert (tmp_path / NEXT_PROGRESS).exists()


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


def test_sweep_monomod_helpers_removes_only_old_helper_copies(tmp_path: Path) -> None:
    from spireshift.entity_retire import HELPER_AGE_SECONDS, sweep_monomod_helpers

    now = time.time()
    old = tmp_path / "mm-exhelper.dylib.AbC123"
    fresh = tmp_path / "mm-exhelper.dylib.XyZ789"
    other = tmp_path / "something-else.dylib"
    for path in (old, fresh, other):
        path.write_bytes(b"d" * 7)
    stale = now - HELPER_AGE_SECONDS - 60
    os.utime(old, (stale, stale))
    os.utime(other, (stale, stale))
    assert sweep_monomod_helpers(tmp_path, now=now) == (1, 7)
    assert not old.exists() and fresh.exists() and other.exists()
    assert sweep_monomod_helpers(tmp_path / "absent", now=now) == (0, 0)
