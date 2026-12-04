from __future__ import annotations

import gzip
import json
import os
import time
from pathlib import Path, PurePosixPath

import pytest

from spireshift import storage_guard, storage_retention
from spireshift.storage_retention import (
    apply_plan,
    capture_reads,
    clones_supported,
    lineage_path,
    load_policy,
    make_plan,
    write_json,
)

OLD = time.time() - 10 * 86_400


def _old(path: Path) -> None:
    os.utime(path, (OLD, OLD))


def _game(chunks: Path, name: str, outcome: str | None) -> Path:
    chunk = chunks / name
    (chunk / "worker" / "source-at-launch").mkdir(parents=True)
    for rel in ("shared-public.jsonl.gz", "worker/public-observations.jsonl.gz"):
        with gzip.open(chunk / rel, "wt") as handle:
            handle.write('{"x": 1}\n' * 100)
        _old(chunk / rel)
    snap = chunk / "worker" / "source-at-launch" / "helper.mjs"
    snap.write_text("export const helper = 1;\n" * 200)
    _old(snap)
    if outcome is not None:
        done = chunk / "done.json"
        done.write_text(json.dumps({"result": {"outcome": outcome}}))
        _old(done)
    return chunk


def _project(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    (root / "configs" / "storage").mkdir(parents=True)
    (root / "configs" / "storage" / "retention-v1.toml").write_text(
        'floor_gib = 30\nmin_age_hours = 48\n\n[labels]\n"study" = "finished"\n"live" = "active"\n'
    )
    chunks = root / "artifacts" / "study" / "run-v1" / "chunks"
    _game(chunks, "train-0001", "loss")
    _game(chunks, "train-0002", "win")
    _game(chunks, "train-0003", "capped")
    _game(chunks, "train-0004", None)
    fit = chunks / "fit-r001"
    fit.mkdir()
    (fit / "shared.json").write_text("{}")
    _game(root / "artifacts" / "live" / "chunks", "train-0001", "loss")
    _game(root / "artifacts" / "other" / "chunks", "train-0001", "loss")
    return root


def _lineage(root: Path, reads: list[str]) -> None:
    art = root / "artifacts"
    files = {
        rel: {"size": (art / rel).stat().st_size, "sha256": storage_retention.sha256(art / rel)}
        for rel in reads
    }
    write_json(
        lineage_path(root),
        {"schema_version": storage_retention.LINEAGE_SCHEMA, "files": files, "folders": []},
    )


def test_policy_uses_longest_label(tmp_path: Path) -> None:
    root = _project(tmp_path)
    policy = load_policy(root)
    assert policy.label(PurePosixPath("study/run-v1/chunks")) == "finished"
    assert policy.label(PurePosixPath("live/x")) == "active"
    assert policy.label(PurePosixPath("other")) is None


def test_plan_deletes_only_sealed_records_in_finished_studies(tmp_path: Path) -> None:
    root = _project(tmp_path)
    _lineage(root, [])
    plan = make_plan(root)
    deleted = {row[0] for row in plan["deletions"]}
    assert deleted == {
        f"study/run-v1/chunks/train-000{i}/{rel}"
        for i in (1, 2)
        for rel in ("shared-public.jsonl.gz", "worker/public-observations.jsonl.gz")
    }
    assert set(plan["kept_unsealed_games"]) == {
        "study/run-v1/chunks/train-0003",
        "study/run-v1/chunks/train-0004",
    }
    assert [row["name"] for row in plan["unlabelled_folders"]] == ["other"]
    # The dry run itself deletes nothing.
    assert (root / "artifacts" / next(iter(deleted))).exists()


def test_apply_keeps_lineage_and_changed_files(tmp_path: Path) -> None:
    root = _project(tmp_path)
    art = root / "artifacts"
    keep = "study/run-v1/chunks/train-0001/shared-public.jsonl.gz"
    _lineage(root, [])
    plan = make_plan(root)
    _lineage(root, [keep])
    changed = art / "study/run-v1/chunks/train-0002/shared-public.jsonl.gz"
    changed.write_bytes(changed.read_bytes() + b"x")
    receipt = apply_plan(root, plan["plan_id"], share=False)
    assert sorted(row[1] for row in receipt["skipped"]) == ["changed", "lineage"]
    assert len(receipt["deleted"]) == 2
    assert (art / keep).exists() and changed.exists()
    assert (art / "study/run-v1/chunks/train-0001/done.json").exists()
    assert (art / "study/run-v1/chunks/fit-r001/shared.json").exists()
    assert (art / "study/run-v1/chunks/train-0003/shared-public.jsonl.gz").exists()


def test_apply_refuses_when_lineage_changed(tmp_path: Path) -> None:
    root = _project(tmp_path)
    keep = root / "artifacts/study/run-v1/chunks/fit-r001/shared.json"
    _lineage(root, ["study/run-v1/chunks/fit-r001/shared.json"])
    plan = make_plan(root)
    keep.write_text('{"changed": true}')
    with pytest.raises(SystemExit, match="Lineage files changed"):
        apply_plan(root, plan["plan_id"], share=False)


def test_snapshot_sharing_keeps_bytes_and_paths(tmp_path: Path) -> None:
    root = _project(tmp_path)
    _lineage(root, [])
    plan = make_plan(root)
    receipt = apply_plan(root, plan["plan_id"])
    snaps = sorted((root / "artifacts").glob("**/source-at-launch/helper.mjs"))
    assert len(snaps) == 6
    assert {p.read_text() for p in snaps} == {"export const helper = 1;\n" * 200}
    live = root / "artifacts/live/chunks/train-0001/worker/source-at-launch/helper.mjs"
    assert live.exists()
    if not clones_supported():
        # Without APFS clones every copy stays as it was, and the receipt says why.
        assert receipt["snapshot_sharing"]["cloned"] == 0
        assert "unsupported" in receipt["snapshot_sharing"]
        return
    assert receipt["snapshot_sharing"]["cloned"] == 4  # five eligible copies; live excluded
    again = apply_plan(root, make_plan(root)["plan_id"])
    assert again["snapshot_sharing"]["cloned"] == 0


def test_capture_reads_records_artifact_files(tmp_path: Path) -> None:
    root = _project(tmp_path)
    target = root / "artifacts/study/run-v1/chunks/fit-r001/shared.json"

    def run() -> None:
        target.read_text()
        list((root / "artifacts/study/run-v1/chunks").iterdir())
        (root / "configs/storage/retention-v1.toml").read_text()

    files, folders = capture_reads(root, run)
    assert files == {"study/run-v1/chunks/fit-r001/shared.json"}
    assert folders == {"study/run-v1/chunks"}


def test_label_command_updates_policy(tmp_path: Path) -> None:
    root = _project(tmp_path)
    storage_retention.set_label(root, "other", "finished")
    storage_retention.set_label(root, "study", "keep")
    policy = load_policy(root)
    assert policy.labels["other"] == "finished" and policy.labels["study"] == "keep"
    with pytest.raises(SystemExit):
        storage_retention.set_label(root, "missing", "keep")


def test_guard_targets_only_project_runs(tmp_path: Path) -> None:
    root = tmp_path
    (root / "scripts").mkdir()
    script = root / "scripts" / "run.py"
    script.write_text("")
    py = "/venv/bin/python"
    assert storage_guard.applies([py, "-B", "-m", "spireshift.native_x"], root)
    assert storage_guard.applies([py, "-u", str(script)], root)
    assert not storage_guard.applies([py, "-m", "spireshift.storage_retention", "plan"], root)
    assert not storage_guard.applies([py, "-m", "pytest"], root)
    assert not storage_guard.applies([py, "-c", "from multiprocessing.spawn import x"], root)
    assert not storage_guard.applies([py], root)


def test_guard_refuses_below_floor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    argv = ["/venv/bin/python", "-m", "spireshift.native_x"]
    assert storage_guard.check(argv, tmp_path, floor_gib=0) is None
    refusal = storage_guard.check(argv, tmp_path, floor_gib=10**9)
    assert refusal is not None and "storage_retention plan" in refusal
    monkeypatch.setenv(storage_guard.OVERRIDE, "1")
    assert storage_guard.check(argv, tmp_path, floor_gib=10**9) is None
