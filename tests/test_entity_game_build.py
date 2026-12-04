"""The declared game build v62 and its in-memory swap of the frozen build pins."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from spireshift.engine_qualification import _inventory, _sha_file
from spireshift.entity_game_build import (
    CHANGED_FILE,
    PATCH,
    REPORT_SCHEMA,
    STATUS,
    apply,
    declaration,
    identity,
)
from spireshift.native_win4_game import write

ROOT = Path(__file__).resolve().parents[1]
DECL = "configs/entity-learning/sts2-cli-card-numbers-game-build-v62.json"


def frozen_ctx(root: Path, doc: dict[str, Any]) -> dict[str, Any]:
    old = doc["replaces"]
    return {
        "native": {
            "candidate": root / old["candidate"],
            "candidate_before": [{"path": "old"}],
            "runtime": "/runtime",
            "projection": {"patch": "kept"},
            "build": {
                "artifact_sha256": old["artifact_sha256"],
                "artifact_mvid": old["artifact_mvid"],
                "runtime_sts2_sha256": "a" * 64,
                "godot_stub_sha256": "b" * 64,
            },
        },
        "other": {"kept": True},
    }


def built_root(tmp_path: Path) -> tuple[Path, str]:
    """A root holding a declared v62 build report and candidate folder (fake bytes)."""
    doc = json.loads((ROOT / DECL).read_text())
    for name in (DECL, PATCH):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / name, tmp_path / name)
    candidate = tmp_path / "artifacts/entity-learning/game-build-v62/candidate"
    (candidate / "src/Sts2Headless").mkdir(parents=True)
    (candidate / "src/Sts2Headless/Sts2Headless.dll").write_bytes(b"new build")
    pins = {
        "artifact_sha256": "c" * 64,
        "artifact_mvid": "0d8f1f7e-0000-4000-8000-000000000000",
        "godot_stub_sha256": "b" * 64,
        "runtime_sts2_sha256": "a" * 64,
    }
    report = write(
        tmp_path / doc["build"]["report"],
        {
            "schema_version": REPORT_SCHEMA,
            "status": STATUS,
            "parent_report_id": doc["replaces"]["report_id"],
            "parent_candidate": doc["replaces"]["candidate"],
            "builds": [
                {"candidate": str(candidate.relative_to(tmp_path)), **pins},
                {"candidate": "artifacts/entity-learning/game-build-v62/independent-build", **pins},
            ],
            "candidate_inventory": _inventory(candidate),
            "changed_production_source_files": [CHANGED_FILE],
            "sources": {PATCH: _sha_file(ROOT / PATCH)},
        },
    )
    doc["build"]["report_id"] = report["report_id"]
    (tmp_path / DECL).write_text(json.dumps(doc))
    return tmp_path, report["report_id"]


def test_declaration_matches_the_patch_bytes() -> None:
    doc = declaration(ROOT, DECL)
    assert doc["label"] == "card-numbers-game-build-v62"
    assert _sha_file(ROOT / PATCH) == doc["build"]["patch_sha256"]
    assert identity(ROOT, None) is None
    assert identity(ROOT, DECL)["label"] == doc["label"]  # type: ignore[index]


def test_patch_changes_only_pack_and_pile_numbers() -> None:
    text = (ROOT / PATCH).read_text()
    files = [line for line in text.splitlines() if line.startswith(("--- ", "+++ "))]
    assert files == [
        "--- a/src/Sts2Headless/RunSimulator.cs",
        "+++ b/src/Sts2Headless/RunSimulator.cs",
    ]
    added = [line[1:].strip() for line in text.splitlines()[2:] if line.startswith("+")]
    removed = [line[1:].strip() for line in text.splitlines()[2:] if line.startswith("-")]
    code = [line for line in added if line and not line.startswith("//")]
    assert code == [
        "try { return VisibleSelectionCard(card, true); }",
        "catch { return VisibleSelectionCard(card, false); }",
        "try",
        "{",
        "foreach (var variable in card.DynamicVars.Values)",
        "stats[variable.Name.ToLowerInvariant()] = (int)variable.PreviewValue;",
        "}",
        "catch { stats.Clear(); }",
        '["stats"] = stats.Count > 0 ? stats : null,',
    ]
    assert "return VisibleSelectionCard(card, false);" in removed
    assert "stats[variable.Name] = (int)variable.BaseValue;" in removed
    assert not any(line.endswith((" ", "\t")) for line in text.splitlines() if line[:1] == "+")


def test_unbuilt_declaration_is_refused() -> None:
    doc = declaration(ROOT, DECL)
    ctx = frozen_ctx(ROOT, doc)
    assert apply(ROOT, ctx, None) is ctx
    if doc["build"]["report_id"] is None:
        with pytest.raises(ValueError, match="not been built"):
            apply(ROOT, ctx, DECL)


def test_swap_changes_only_the_build_pins(tmp_path: Path) -> None:
    root, _ = built_root(tmp_path)
    doc = declaration(root, DECL)
    ctx = frozen_ctx(root, doc)
    swapped = apply(root, ctx, DECL)
    old, new = ctx["native"], swapped["native"]
    assert {k for k in old if old[k] != new[k]} == {"candidate", "candidate_before", "build"}
    assert new["candidate"] == root / "artifacts/entity-learning/game-build-v62/candidate"
    changed = {k for k in old["build"] if old["build"][k] != new["build"][k]}
    assert changed == {"artifact_sha256", "artifact_mvid"}
    assert swapped["other"] == ctx["other"]
    assert ctx["native"] == old and old["candidate"] == root / doc["replaces"]["candidate"]


def test_swap_refuses_another_frozen_build_or_a_changed_candidate(tmp_path: Path) -> None:
    root, _ = built_root(tmp_path)
    doc = declaration(root, DECL)
    ctx = frozen_ctx(root, doc)
    ctx["native"]["build"]["artifact_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="not the one this declaration replaces"):
        apply(root, ctx, DECL)
    dll = root / "artifacts/entity-learning/game-build-v62/candidate/src/Sts2Headless"
    (dll / "Sts2Headless.dll").write_bytes(b"edited")
    with pytest.raises(ValueError, match="changed on disk"):
        apply(root, frozen_ctx(root, doc), DECL)


def test_v62_replaces_exactly_the_declared_host_v61() -> None:
    pytest.importorskip("torch")  # entity_training imports torch
    from spireshift.entity_game_build import HOST
    from spireshift.entity_host import declaration as host_declaration
    from spireshift.entity_training import GAME_BUILD_V62, HOST_V61, PLANS

    assert HOST == HOST_V61 and PLANS["main-v7"]["host"] == HOST
    assert PLANS["main-v7"]["game_build"] == GAME_BUILD_V62 == DECL
    host = host_declaration(ROOT, HOST)["host"]
    old = declaration(ROOT, DECL)["replaces"]
    assert old["report"] == host["report"]
    assert old["report_id"] == host["report_id"]
    assert old["artifact_sha256"] == host["artifact_sha256"]
    assert old["candidate"] == host["report"].removesuffix("/report.json") + "/candidate"
