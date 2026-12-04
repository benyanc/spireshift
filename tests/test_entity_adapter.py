"""The helper add-on re-pinned to newer hosts, and its in-memory swap."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from spireshift import native_deferred_potions_v1
from spireshift.engine_qualification import _sha_file
from spireshift.entity_adapter import (
    DECLARATION,
    FROZEN_HOST,
    PINNED,
    REPORT_SCHEMA,
    STATUS,
    apply,
    declaration,
    identity,
)
from spireshift.native_win4_game import write

ROOT = Path(__file__).resolve().parents[1]
FROZEN_ADAPTER = "f" * 64
V62 = "c" * 64


def ctx(host: str, adapter: str = FROZEN_ADAPTER) -> dict[str, Any]:
    return {
        "native": {"candidate": "/candidate", "build": {"artifact_sha256": host}},
        "lifecycle_adapter": {"path": "/frozen/adapter.dll", "sha256": adapter},
        "other": {"kept": True},
    }


def built_root(tmp_path: Path) -> Path:
    """A root with the add-on sources, two re-pinned add-ons and a pinned declaration."""
    for relative in native_deferred_potions_v1.sources(ROOT):
        (tmp_path / relative).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / relative, tmp_path / relative)
    hosts = {}
    for name, host in (("v61", "d" * 64), ("v62", V62)):
        dll = Path(f"artifacts/entity-learning/adapter-repinned-v1/{name}/build/a.dll")
        (tmp_path / dll).parent.mkdir(parents=True)
        (tmp_path / dll).write_bytes(name.encode())
        hosts[name] = {
            "host_artifact_sha256": host,
            "adapter": {"path": str(dll), "sha256": _sha_file(tmp_path / dll)},
        }
    report = write(
        tmp_path / "artifacts/entity-learning/adapter-repinned-v1/report.json",
        {
            "schema_version": REPORT_SCHEMA,
            "status": STATUS,
            "frozen_host_sha256": FROZEN_HOST,
            "previous_adapter_sha256": FROZEN_ADAPTER,
            "sources": native_deferred_potions_v1.sources(tmp_path),
            "hosts": hosts,
        },
    )
    doc = json.loads((ROOT / DECLARATION).read_text())
    doc["build"]["report_id"] = report["report_id"]
    (tmp_path / DECLARATION).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / DECLARATION).write_text(json.dumps(doc))
    return tmp_path


def test_the_declaration_names_the_frozen_host_and_awaits_its_build() -> None:
    doc = declaration(ROOT)
    assert doc["frozen_host_sha256"] == FROZEN_HOST
    assert set(doc["build"]) == {"report", "report_id"}
    assert identity(ROOT, None) is None
    assert identity(ROOT, "configs/x.json") == {
        "declaration": DECLARATION,
        "label": doc["label"],
        **doc["build"],
    }


def test_exactly_the_pinned_files_check_the_host_once_each() -> None:
    sources = native_deferred_potions_v1.sources(ROOT)
    checking = sorted(r for r in sources if FROZEN_HOST in (ROOT / r).read_text())
    assert checking == sorted(PINNED)
    assert all((ROOT / r).read_text().count(FROZEN_HOST) == 1 for r in PINNED)


def test_host60_keeps_the_frozen_adapter_without_any_build(tmp_path: Path) -> None:
    frozen = ctx(FROZEN_HOST)
    assert apply(tmp_path, frozen) is frozen


def test_a_newer_host_without_a_pinned_build_is_refused() -> None:
    if declaration(ROOT)["build"]["report_id"]:
        pytest.skip("pinned: the built report is only on the playing machine")
    with pytest.raises(ValueError, match="not been built"):
        apply(ROOT, ctx(V62))


def test_a_newer_host_loads_the_adapter_repinned_to_it(tmp_path: Path) -> None:
    root = built_root(tmp_path)
    swapped = apply(root, ctx(V62))
    dll = root / "artifacts/entity-learning/adapter-repinned-v1/v62/build/a.dll"
    assert swapped["lifecycle_adapter"] == {"path": str(dll.resolve()), "sha256": _sha_file(dll)}
    assert {k: v for k, v in swapped.items() if k != "lifecycle_adapter"} == {
        k: v for k, v in ctx(V62).items() if k != "lifecycle_adapter"
    }


def test_refuses_an_unknown_host_a_different_adapter_or_changed_bytes(tmp_path: Path) -> None:
    root = built_root(tmp_path)
    with pytest.raises(ValueError, match="for this host"):
        apply(root, ctx("e" * 64))
    with pytest.raises(ValueError, match="not the one that was re-pinned"):
        apply(root, ctx(V62, adapter="0" * 64))
    (root / "artifacts/entity-learning/adapter-repinned-v1/v61/build/a.dll").write_bytes(b"x")
    with pytest.raises(ValueError, match="changed on disk"):
        apply(root, ctx(V62))


def test_refuses_when_the_add_on_sources_changed(tmp_path: Path) -> None:
    root = built_root(tmp_path)
    path = root / PINNED[0]
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="does not match its declaration"):
        apply(root, ctx(V62))
