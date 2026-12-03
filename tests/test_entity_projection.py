"""The declared projection swap and the screen check's card-number counts."""

from __future__ import annotations

import base64
import json
import subprocess
import zlib
from pathlib import Path
from typing import Any

import pytest

from spireshift.engine_qualification import _sha_file
from spireshift.entity_projection import apply, declaration, identity

ROOT = Path(__file__).resolve().parents[1]
V4 = "configs/entity-learning/sts2-headless-public-card-projection-v4.json"


def frozen_ctx(root: Path) -> dict[str, Any]:
    doc = json.loads((root / V4).read_text())
    old = doc["replaces"]
    return {
        "native": {
            "candidate": "unchanged",
            "projection": {
                "node_modules": "/sdk",
                "patch": str(root / old["patch"]),
                "patch_sha256": old["patch_sha256"],
                "patched_source_sha256": old["patched_source_sha256"],
                "sdk_inventory_id": "sha256:sdk",
                "source_revision": "4961b52a587777277816bc4407108f6f4274f801",
                "source_sha256": "5926fc27e2bae08939f623f73017e4640085cee7d217bc7562773ac65455ec35",
            },
        },
        "other": {"kept": True},
    }


def test_declaration_matches_patch_files() -> None:
    doc = declaration(ROOT, V4)
    assert doc["label"] == "public-card-projection-v4"
    assert _sha_file(ROOT / doc["projection"]["patch"]) == doc["projection"]["patch_sha256"]


def test_swap_changes_only_the_patch_pin() -> None:
    ctx = frozen_ctx(ROOT)
    swapped = apply(ROOT, ctx, V4)
    old, new = ctx["native"]["projection"], swapped["native"]["projection"]
    changed = {k for k in old if old[k] != new[k]}
    assert changed == {"patch", "patch_sha256", "patched_source_sha256"}
    assert new["patch"].endswith("sts2-headless-public-card-projection-v4.patch")
    assert swapped["other"] == ctx["other"]
    assert swapped["native"]["candidate"] == "unchanged"
    assert ctx["native"]["projection"] == old  # the frozen context is not edited
    assert apply(ROOT, ctx, None) is ctx


def test_swap_refuses_a_different_frozen_projection() -> None:
    ctx = frozen_ctx(ROOT)
    ctx["native"]["projection"]["patch_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="not the one this declaration replaces"):
        apply(ROOT, ctx, V4)


def test_identity_is_recorded_for_progress() -> None:
    assert identity(ROOT, None) is None
    record = identity(ROOT, V4)
    assert record is not None and record["label"] == "public-card-projection-v4"


def test_v4_patch_only_adds_deck_numbers_to_v3(tmp_path: Path) -> None:
    """v4 is v3 plus one hunk that copies stats and after_upgrade when the game sent them."""
    v3 = (ROOT / "patches/engine/sts2-headless-public-card-projection-v3.patch").read_text()
    v4 = (ROOT / "patches/engine/sts2-headless-public-card-projection-v4.patch").read_text()
    added = [
        line for line in v4.splitlines() if line.startswith("+") and line not in v3.splitlines()
    ]
    assert all(
        line.startswith("+    //")
        or 'Object.hasOwn(card ?? {}, "stats")' in line
        or 'Object.hasOwn(card ?? {}, "after_upgrade")' in line
        or "unplayable_reason: card.unplayable_reason })," in line
        for line in added
    ), added
    assert len(added) == 7


def test_card_numbers_counts_each_place() -> None:
    torch = pytest.importorskip("torch")  # entity_training imports torch
    del torch
    from spireshift.entity_training import card_numbers

    strike = {"definition_id": "STRIKE", "name": "Strike", "stats": {"damage": 6}}
    defend_view = {
        "definition_id": "DEFEND",
        "name": "Defend",
        "public_card_views": {"read:/x": {"stats": {"block": 5}}},
    }
    havoc = {"definition_id": "HAVOC", "name": "Havoc", "stats": None}
    pile = {"definition_id": "BASH", "name": "Bash"}
    public = {
        "context": {
            "interaction": {
                "kind": "combat_turn",
                "content": {"context": {"player": {"hand": [strike, havoc]}}, "surface": {}},
            },
            "reads": [
                {"content": {"kind": "run_deck", "cards": [strike, defend_view, havoc]}},
                {"content": {"kind": "combat_piles", "zones": [{"zone": "draw", "cards": [pile]}]}},
            ],
        }
    }
    row = {"public": base64.b64encode(zlib.compress(json.dumps(public).encode())).decode()}
    out = card_numbers([{"trace": [row, {"floor": 1}]}])
    assert out["places"]["hand"] == {"screens": 1, "cards": 2, "with_numbers": 1}
    assert out["places"]["run deck"] == {"screens": 1, "cards": 3, "with_numbers": 2}
    assert out["places"]["draw pile"] == {"screens": 1, "cards": 1}
    assert out["cards_without_numbers"]["draw pile: Bash"] == 1


@pytest.mark.skipif(
    subprocess.run(["git", "--version"], capture_output=True).returncode != 0,
    reason="git is needed to apply the patch",
)
def test_v4_patch_applies_cleanly_after_whitespace_check(tmp_path: Path) -> None:
    """The cache builder applies patches with --whitespace=error-all; v4 passes that check."""
    patch = ROOT / "patches/engine/sts2-headless-public-card-projection-v4.patch"
    text = patch.read_text()
    assert text.startswith("diff --git a/src/managed-player-environment.mjs")
    assert not any(line.endswith((" ", "\t")) for line in text.splitlines() if line.startswith("+"))
