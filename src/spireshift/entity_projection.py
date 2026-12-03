"""Swap the frozen player projection for a declared, labelled newer version.

The frozen learning context pins one STS2-headless projection (the code that turns
the game's raw state into the public screen). A plan may name a declaration in
``configs/entity-learning/`` that replaces exactly that pin with a newer patch of
the same pinned source. Only the patch and the patched file's hash change; the
source revision, source hash, SDK link and everything else stay as frozen. The
frozen context and its recipe files are never edited: the swap happens in memory,
in each game process, and the worker's own checks then build and verify a new
fingerprinted copy under ``artifacts/engine-runtime-code/``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from spireshift.engine_qualification import _sha_file

SCHEMA = "entity-projection-v1"


def declaration(root: Path, path: str) -> dict[str, Any]:
    """Read a declaration and check its patch files are the declared bytes."""
    doc: dict[str, Any] = json.loads((root / path).read_text())
    if (
        doc.get("schema_version") != SCHEMA
        or set(doc) != {"schema_version", "label", "purpose", "replaces", "projection", "evidence"}
        or set(doc["replaces"]) != {"patch", "patch_sha256", "patched_source_sha256"}
        or set(doc["projection"]) != {"patch", "patch_sha256", "patched_source_sha256"}
    ):
        raise ValueError("Unexpected projection declaration")
    for part in ("replaces", "projection"):
        if _sha_file(root / doc[part]["patch"]) != doc[part]["patch_sha256"]:
            raise ValueError(f"The declared {part} patch bytes changed")
    return doc


def apply(root: Path, ctx: dict[str, Any], path: str | None) -> dict[str, Any]:
    """The context with its projection pin replaced as declared (unchanged when None)."""
    if path is None:
        return ctx
    doc = declaration(root, path)
    pin = ctx["native"]["projection"]
    old = doc["replaces"]
    if (
        pin["patch_sha256"] != old["patch_sha256"]
        or pin["patched_source_sha256"] != old["patched_source_sha256"]
        or _sha_file(Path(pin["patch"])) != old["patch_sha256"]
    ):
        raise ValueError("The frozen projection is not the one this declaration replaces")
    new = doc["projection"]
    swapped = {
        **pin,
        "patch": str((root / new["patch"]).resolve()),
        "patch_sha256": new["patch_sha256"],
        "patched_source_sha256": new["patched_source_sha256"],
    }
    return {**ctx, "native": {**ctx["native"], "projection": swapped}}


def identity(root: Path, path: str | None) -> dict[str, Any] | None:
    """What a progress record keeps about the projection a run plays with."""
    if path is None:
        return None
    doc = declaration(root, path)
    return {"declaration": path, "label": doc["label"], **doc["projection"]}
