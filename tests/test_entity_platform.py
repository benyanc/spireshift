"""Linux platform layer (entity_platform): nothing changes on the Mac, and Linux runs only
with declared, unchanged tools and an unchanged Mac snapshot."""

from __future__ import annotations

import hashlib
import json
import pickle
import platform
import sys
from pathlib import Path

import pytest

from spireshift import entity_platform as ep


def test_mac_is_unchanged_and_refuses_the_linux_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.delenv(ep.ENVIRONMENT, raising=False)
    assert ep.name() is None
    assert ep.check() is None
    assert ep.describe()["name"] == "macos"
    monkeypatch.setenv(ep.ENVIRONMENT, "linux-platform-v1")
    with pytest.raises(ValueError, match="Linux only"):
        ep.name()


def test_linux_needs_a_declared_platform(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.delenv(ep.ENVIRONMENT, raising=False)
    with pytest.raises(ValueError, match="Set SPIRESHIFT_PLATFORM"):
        ep.name()
    monkeypatch.setenv(ep.ENVIRONMENT, "../linux-platform-v1")
    with pytest.raises(ValueError, match="not a path"):
        ep.check()


def test_the_declaration_pins_both_machines_tools() -> None:
    doc = ep.declaration("linux-platform-v1")
    assert doc["python"] == "3.11.14" and doc["torch"] == "2.15.0"
    for arch, tools in doc["machines"].items():
        assert arch in {"arm64", "amd64"}
        assert {"dotnet", "coreclr", "corelib", "node", "sandbox_shim"} <= set(tools["files"])
        assert all(len(pin["sha256"]) == 64 for pin in tools["files"].values())


def test_linux_refuses_a_changed_tool(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    tool = tmp_path / "dotnet"
    tool.write_bytes(b"runtime")
    doc = {
        "schema_version": ep.SCHEMA,
        "name": "test-platform",
        "python": platform.python_version(),
        "torch": "0",
        "machines": {
            ep.machine(): {
                "runtime": str(tmp_path),
                "node": str(tool),
                "files": {
                    "dotnet": {"path": str(tool), "sha256": hashlib.sha256(b"other").hexdigest()}
                },
            }
        },
    }
    (tmp_path / "test-platform.json").write_text(json.dumps(doc))
    monkeypatch.setattr(ep, "DECLARATIONS", tmp_path)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setenv(ep.ENVIRONMENT, "test-platform")
    with pytest.raises(ValueError, match="missing or changed"):
        ep.check()


def test_snapshot_files_skip_the_interpreter_and_entity_code(tmp_path: Path) -> None:
    for rel in (
        "configs/a.json",
        "src/spireshift/native_x.py",
        "src/spireshift/entity_game.py",
        ".venv/lib/x.py",
    ):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text("x")
    assert ep.kept(tmp_path, str(tmp_path / "configs/a.json")) == "configs/a.json"
    assert ep.kept(tmp_path, str(tmp_path / "src/spireshift/native_x.py")) is not None
    assert ep.kept(tmp_path, str(tmp_path / "src/spireshift/entity_game.py")) is None
    assert ep.kept(tmp_path, str(tmp_path / ".venv/lib/x.py")) is None
    assert ep.kept(tmp_path, str(tmp_path / "missing.json")) is None
    assert ep.kept(tmp_path, sys.executable) is None


def test_a_changed_frozen_input_stops_linux(tmp_path: Path) -> None:
    (tmp_path / "recipe.json").write_text("{}")
    files = {"recipe.json": hashlib.sha256(b"{}").hexdigest()}
    digest = ep.manifest_files(tmp_path, files)
    assert digest == ep.manifest_files(tmp_path, files)
    (tmp_path / "recipe.json").write_text("{ }")
    with pytest.raises(ValueError, match="changed since the Mac snapshot"):
        ep.manifest_files(tmp_path, files)


def test_snapshot_must_match_its_manifest(tmp_path: Path) -> None:
    args: list[str | None] = ["p", "h", None, "a"]
    folder = tmp_path / ep.SNAPSHOTS / ep.snapshot_key(args)
    folder.mkdir(parents=True)
    blob = pickle.dumps({"worker": {"node": "n"}, "workspace": "w", "frozen": {}})
    (folder / "context.pkl").write_bytes(blob)
    doc = {
        "schema_version": ep.SNAPSHOT_SCHEMA,
        "args": args,
        "context_sha256": hashlib.sha256(blob).hexdigest(),
        "files": {},
    }
    (folder / "manifest.json").write_text(json.dumps(doc))
    assert ep.saved(tmp_path, args)[1]["workspace"] == "w"
    (folder / "context.pkl").write_bytes(blob + b"x")
    with pytest.raises(ValueError, match="does not match"):
        ep.saved(tmp_path, args)
    with pytest.raises(ValueError, match="No Linux context snapshot"):
        ep.saved(tmp_path, ["other", None, None, None])
