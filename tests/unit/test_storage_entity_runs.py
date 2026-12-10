from __future__ import annotations

import json
import os
import time
from pathlib import Path

from spireshift import storage_retention
from spireshift.storage_retention import (
    apply_plan,
    entity_protected_versions,
    entity_runs,
    load_policy,
    make_plan,
    write_json,
)

OLD = time.time() - 10 * 86_400


def _touch_old(folder: Path) -> None:
    for path in folder.rglob("*"):
        os.utime(path, (OLD, OLD))


def _write(path: Path, text: str = "x" * 100) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def _probe(run: Path, tag: str, clean: bool = True) -> None:
    worker = run / "probes" / tag / "worker"
    _write(worker / "public-observations.jsonl.gz")
    _write(worker / "source-at-launch" / "helper.mjs")
    _write(worker / "closed.json", json.dumps({"clean_exit": clean}))


def _run(art: Path, name: str, plan: str, parent: str | None, failed: list[str]) -> Path:
    run = art / "entity-learning" / name
    progress = {
        "plan": plan,
        "rounds": [{"round": 1, "failed": [{"tag": t} for t in failed]}],
        "development": [
            {"round": 10, "games_detail": [{"error": None}, {"error": "boom"}]},
            {"round": 20, "games_detail": [{"error": None}, {"error": None}]},
        ],
        "best_development_round": 10,
    }
    if parent:
        progress["continued_from"] = {"area": f"artifacts/entity-learning/{parent}", "round": 9}
    _write(run / "progress.json", json.dumps(progress))
    _write(run / "train.log")
    _write(run / "trainer-state.pt")
    for weight in ("ema-r0010.pt", "ema-r0020.pt", "play-r0019.pt", "play-r0020.pt"):
        _write(run / "weights" / weight)
    _write(run / "critic-history" / "r0019.pkl")
    _probe(run, "r0001-run-000")  # sample record
    _probe(run, "r0001-run-001")  # failed game listed in progress
    _probe(run, "r0001-run-140")  # failed game (index past the kept samples)
    _probe(run, "r0001-run-002", clean=False)  # unclean worker: kept
    _probe(run, "dev-ema-r0010-0001")  # sample test record
    _probe(run, "dev-ema-r0010-0002")  # that test game failed: kept
    _probe(run, "r0001-b058-x0")  # branch probe: kept
    _touch_old(run)
    return run


def _project(tmp_path: Path, monkeypatch) -> Path:  # type: ignore[no-untyped-def]
    root = tmp_path / "repo"
    (root / "configs" / "storage").mkdir(parents=True)
    (root / "configs" / "storage" / "retention-v1.toml").write_text(
        "floor_gib = 30\nmin_age_hours = 48\n\n[entity_runs]\n"
        'keep_files = ["entity-learning/main-v1/weights/play-r0019.pt"]\n\n'
        '[labels]\n"entity-learning" = "active"\n'
    )
    art = root / "artifacts"
    _run(art, "main-v1", "p", None, ["r0001-run-001"])
    _run(art, "control-v2", "p", "main-v1", [])
    _run(art, "main-v2", "p", "main-v1", [])
    _run(art, "main-v3", "p", "main-v2", [])
    _run(art, "main-v4", "p", "main-v3", [])
    plans = {"p": {"kept_records": 4, "kept_test_records": 2}}
    import spireshift.entity_training as training

    monkeypatch.setattr(training, "PLANS", plans)
    write_json(
        storage_retention.lineage_path(root),
        {"schema_version": storage_retention.LINEAGE_SCHEMA, "files": {}, "folders": []},
    )
    return root


def test_newest_run_and_its_parent_are_protected(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    root = _project(tmp_path, monkeypatch)
    assert entity_protected_versions(entity_runs(root)) == {3, 4}


def test_old_runs_keep_their_record(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    root = _project(tmp_path, monkeypatch)
    plan = make_plan(root)
    doomed = {row[0] for row in plan["entity_deletions"]}
    runs = {row.split("/")[1] for row in doomed}
    assert runs == {"main-v1", "main-v2", "control-v2"}
    v1 = "entity-learning/main-v1/"
    assert v1 + "weights/play-r0020.pt" in doomed
    assert v1 + "critic-history/r0019.pkl" in doomed
    assert v1 + "probes/r0001-run-000/worker/closed.json" in doomed
    assert v1 + "probes/dev-ema-r0010-0001/worker/public-observations.jsonl.gz" in doomed
    for kept in (
        "progress.json",
        "train.log",
        "trainer-state.pt",
        "weights/ema-r0010.pt",  # best test
        "weights/ema-r0020.pt",  # last test
        "weights/play-r0019.pt",  # named in keep_files
        "probes/r0001-run-001/worker/closed.json",  # failed
        "probes/r0001-run-140/worker/closed.json",  # failed
        "probes/r0001-run-002/worker/closed.json",  # unclean
        "probes/dev-ema-r0010-0002/worker/closed.json",  # failed test game
        "probes/r0001-b058-x0/worker/closed.json",
    ):
        assert v1 + kept not in doomed, kept


def test_apply_deletes_and_rechecks(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    root = _project(tmp_path, monkeypatch)
    plan = make_plan(root)
    art = root / "artifacts"
    changed = art / "entity-learning/main-v2/weights/play-r0020.pt"
    changed.write_text("changed")
    os.utime(changed, (OLD, OLD))
    receipt = apply_plan(root, plan["plan_id"], share=False)
    gone = {row[0] for row in receipt["entity_deleted"]}
    assert "entity-learning/main-v1/weights/play-r0020.pt" in gone
    assert ["entity-learning/main-v2/weights/play-r0020.pt", "changed"] in receipt["skipped"]
    assert changed.exists()
    assert not (art / "entity-learning/main-v1/probes/r0001-run-000").exists()
    assert (art / "entity-learning/main-v1/probes/r0001-run-001").exists()
    assert (art / "entity-learning/main-v3/weights/play-r0019.pt").exists()
    assert (art / "entity-learning/main-v4/critic-history/r0019.pkl").exists()


def test_recently_changed_run_is_left_alone(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    root = _project(tmp_path, monkeypatch)
    (root / "artifacts/entity-learning/main-v1/train.log").write_text("still going")
    plan = make_plan(root)
    assert not any(
        row[0].startswith("entity-learning/main-v1/") for row in plan["entity_deletions"]
    )
    assert load_policy(root).entity_delete_trainer_states is False
