"""The declared game host swap (card-reward hand-off v61) and its patches."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from spireshift.engine_qualification import _inventory, _sha_file
from spireshift.entity_host import (
    BUILD_SCHEMA,
    SCHEMA,
    apply,
    built,
    handoff_verdict,
    identity,
    played,
    swap,
)
from spireshift.native_win4_game import write

ROOT = Path(__file__).resolve().parents[1]
PATCHES = ROOT / "backend-patches/card-reward-handoff-v1"
FIX = "backend-patches/card-reward-handoff-v1/card-reward-handoff.patch"
PARENT_SHA = "a" * 64
PIN = {
    "artifact_sha256": PARENT_SHA,
    "artifact_mvid": "old-mvid",
    "godot_stub_sha256": "g" * 64,
    "runtime_sts2_sha256": "s" * 64,
}


def host_build(root: Path, *, training_allowed: bool = True) -> dict[str, Any]:
    """A fake host build report over a tiny candidate folder."""
    (root / "backend-patches/card-reward-handoff-v1").mkdir(parents=True, exist_ok=True)
    (root / FIX).write_bytes((ROOT / FIX).read_bytes())
    folder = root / "artifacts/host/card-reward-handoff-build-v61"
    for name in ("candidate", "independent-build"):
        (folder / name / "src").mkdir(parents=True)
        (folder / name / "src/RunSimulator.cs").write_text("repaired\n")
    builds = [
        {
            **PIN,
            "candidate": f"artifacts/host/card-reward-handoff-build-v61/{name}",
            "artifact_sha256": "b" * 64,
            "artifact_mvid": "new-mvid",
        }
        for name in ("candidate", "independent-build")
    ]
    return write(
        folder / "report.json",
        {
            "schema_version": BUILD_SCHEMA,
            "variant": "production" if training_allowed else "test-v61-slow",
            "status": "card_reward_handoff_built",
            "training_allowed": training_allowed,
            "parent_report": "artifacts/host/soul-nexus-build-v60/report.json",
            "parent_report_id": "sha256:parent",
            "parent_artifact_sha256": PARENT_SHA,
            "builds": builds,
            "candidate_inventory": _inventory(folder / "candidate"),
            "changed_production_source_files": ["Sts2Headless/RunSimulator.cs"],
            "patches": {FIX: _sha_file(root / FIX)},
            "sources": {},
            "evidence": {},
            "new_games": 0,
            "optimizer_updates": 0,
        },
    )


def declare(root: Path, report: dict[str, Any]) -> str:
    path = "configs/entity-learning/host.json"
    (root / "configs/entity-learning").mkdir(parents=True)
    doc = {
        "schema_version": SCHEMA,
        "label": "card-reward-handoff-v61",
        "purpose": "test",
        "replaces": {
            "report": "artifacts/host/soul-nexus-build-v60/report.json",
            "report_id": "sha256:parent",
            "artifact_sha256": PARENT_SHA,
        },
        "host": {
            "report": "artifacts/host/card-reward-handoff-build-v61/report.json",
            "report_id": report["report_id"],
            "artifact_sha256": report["builds"][0]["artifact_sha256"],
            "patches": report["patches"],
        },
        "evidence": "docs/entity-card-reward-handoff-v61.md",
    }
    (root / path).write_text(json.dumps(doc))
    return path


def frozen_ctx() -> dict[str, Any]:
    return {
        "native": {"candidate": "v60", "candidate_before": [], "build": dict(PIN), "runtime": "rt"},
        "other": {"kept": True},
    }


def test_swap_changes_only_the_host_build(tmp_path: Path) -> None:
    report = host_build(tmp_path)
    ctx = frozen_ctx()
    swapped = apply(tmp_path, ctx, declare(tmp_path, report))
    old, new = ctx["native"], swapped["native"]
    assert {k for k in old if old[k] != new[k]} == {"candidate", "candidate_before", "build"}
    assert new["build"] == {**PIN, "artifact_sha256": "b" * 64, "artifact_mvid": "new-mvid"}
    assert str(new["candidate"]).endswith("card-reward-handoff-build-v61/candidate")
    assert new["runtime"] == "rt" and swapped["other"] == ctx["other"]
    assert ctx["native"]["build"] == PIN  # the frozen context is not edited
    assert apply(tmp_path, ctx, None) is ctx


def test_swap_refuses_a_different_frozen_host(tmp_path: Path) -> None:
    report = host_build(tmp_path)
    ctx = frozen_ctx()
    ctx["native"]["build"]["artifact_sha256"] = "c" * 64
    with pytest.raises(ValueError, match="not the one this declaration replaces"):
        apply(tmp_path, ctx, declare(tmp_path, report))
    with pytest.raises(ValueError, match="not the build this one replaces"):
        swap(tmp_path, ctx, report)


def test_swap_refuses_a_changed_game(tmp_path: Path) -> None:
    report = host_build(tmp_path)
    ctx = frozen_ctx()
    ctx["native"]["build"]["runtime_sts2_sha256"] = "x" * 64
    with pytest.raises(ValueError, match="game or Godot"):
        swap(tmp_path, ctx, report)


def test_test_builds_only_play_in_the_check(tmp_path: Path) -> None:
    host_build(tmp_path, training_allowed=False)
    path = "artifacts/host/card-reward-handoff-build-v61/report.json"
    with pytest.raises(ValueError, match="test-only"):
        built(tmp_path, path)
    assert built(tmp_path, path, allow_test=True)["training_allowed"] is False


def test_a_changed_candidate_is_refused(tmp_path: Path) -> None:
    host_build(tmp_path)
    folder = tmp_path / "artifacts/host/card-reward-handoff-build-v61/candidate/src"
    (folder / "RunSimulator.cs").write_text("edited\n")
    with pytest.raises(ValueError, match="candidate changed"):
        built(tmp_path, "artifacts/host/card-reward-handoff-build-v61/report.json")


def test_identity_records_the_declared_build(tmp_path: Path) -> None:
    report = host_build(tmp_path)
    path = declare(tmp_path, report)
    assert identity(tmp_path, None) is None
    got = identity(tmp_path, path)
    assert got is not None
    assert got["label"] == "card-reward-handoff-v61"
    assert got["report_id"] == report["report_id"]


def changed_lines(patch: Path) -> tuple[list[str], list[str], set[str]]:
    lines = patch.read_text().splitlines()
    files = {line[6:] for line in lines if line.startswith("+++ ")}
    removed = [line[1:].strip() for line in lines if line.startswith("-") and line[:3] != "---"]
    added = [line[1:].strip() for line in lines if line.startswith("+") and line[:3] != "+++"]
    return removed, added, files


def test_fix_replaces_exactly_the_three_fixed_naps() -> None:
    removed, added, files = changed_lines(PATCHES / "card-reward-handoff.patch")
    assert files == {"src/Sts2Headless/RunSimulator.cs"}
    assert removed == [
        "Thread.Sleep(50);",
        "Thread.Sleep(50); _syncCtx.Pump(); AdvancePendingHostOperation(); "
        "WaitForActionExecutor();",
        "Thread.Sleep(50);",
    ]
    assert added.count("AwaitRewardHandoff(handoff);") == 3
    assert added.count("var handoff = _cardSelector.PendingRewardToken;") == 3
    assert not any("TEST ONLY" in line for line in added)


def test_slow_patch_is_one_marked_test_delay() -> None:
    removed, added, files = changed_lines(PATCHES / "slow-game-thread-test.patch")
    assert files == {"src/Sts2Headless/RunSimulator.cs"} and removed == []
    assert len(added) == 1 and "TEST ONLY" in added[0] and "Thread.Sleep(250)" in added[0]


def step(actions: list[int], logp: float, kind: str, floor: int) -> dict[str, Any]:
    return {
        "factors": [(b"x", a) for a in actions],
        "log_probability": logp,
        "facts": {"kind": kind, "floor": floor},
    }


def game(seed: str, steps: list[dict[str, Any]], error: str | None = None) -> dict[str, Any]:
    return {
        "seed": seed,
        "status": "failed" if error else "died",
        "maximum_floor": None if error else 5,
        "decisions": len(steps),
        "error": error,
        "completed_acts": 0,
        "steps": [] if error else steps,
    }


def test_the_check_verdict_reads_failures_and_identical_play() -> None:
    a = [step([1], -0.1, "card_reward", 2), step([0, 3], -1.2, "combat_turn", 3)]
    b = [step([2], -0.1, "card_reward", 2), step([0, 3], -1.2, "combat_turn", 3)]
    old = "ValueError: Native worker failed: Native select_card_reward: " + (
        "No native card reward selection is pending"
    )
    hosts = {
        "v60": [played(game("w1", a)), played(game("w2", b))],
        "v61": [played(game("w1", a)), played(game("w2", a))],
        "v60-slow": [played(game("w1", [], old)), played(game("w2", [], "Other error"))],
        "v61-slow": [played(game("w1", a)), played(game("w2", a))],
    }
    assert hosts["v61"][0]["reward_decisions"] == {"card_reward": 1}
    assert hosts["v60-slow"][0]["fingerprint"] is None
    verdict = handoff_verdict(hosts)
    assert verdict["games"] == 2
    assert verdict["v60_slow_old_card_reward_errors"] == 1
    assert verdict["failed"] == {"v60": 0, "v61": 0, "v60-slow": 2, "v61-slow": 0}
    assert verdict["v61_plays_as_v60"] == 1  # world 2 chose differently
    assert verdict["v61_slow_plays_as_v61"] == 2


def test_a_stopped_build_attempt_is_kept_and_the_next_gets_its_own_folder(tmp_path: Path) -> None:
    from spireshift.entity_host_build import VARIANTS, attempts, finished

    base = tmp_path / VARIANTS["production"]["workspace"]
    assert attempts(tmp_path, "production") == []
    base.mkdir(parents=True)  # stopped before its report
    (base.with_name(base.name + "-t2")).mkdir()
    (base.with_name(base.name + "-t2") / "report.json").write_text("{}")
    assert [f.name for f in attempts(tmp_path, "production")] == [base.name, base.name + "-t2"]
    assert finished(tmp_path, "production").endswith("card-reward-handoff-build-v61-t2/report.json")
    with pytest.raises(ValueError, match="exactly one finished"):
        finished(tmp_path, "test-v60-slow")


def test_the_main_v7_declaration_names_the_built_v61() -> None:
    from spireshift.entity_host import declaration

    doc = declaration(ROOT, "configs/entity-learning/sts2-cli-card-reward-handoff-v61.json")
    assert doc["label"] == "card-reward-handoff-v61"
    assert doc["host"]["patches"] == {FIX: _sha_file(ROOT / FIX)}
    assert doc["replaces"]["artifact_sha256"] != doc["host"]["artifact_sha256"]
