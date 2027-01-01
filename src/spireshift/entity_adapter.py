"""The headless helper add-on, re-pinned to a declared newer game host.

Every game process loads one helper add-on next to the host program (the deferred
potion adapter: potion queue, deferred potion discards, the merchant overlay and the
card-choice cleanup, built by ``native_deferred_potions_v1``). On start it checks
that the host program is byte for byte the frozen host60 build and stops otherwise,
so a newer host (v61 card-reward hand-off, v62 card numbers, the hand-off check's
test-only slow builds) cannot start a game with it.

A re-pinned copy changes exactly one thing: the host hash it accepts. Building copies
the add-on's sources (checked to be the exact sources of the frozen add-on) into a
new folder with the same layout, first compiles the copy unchanged and records
whether it reproduces the frozen add-on byte for byte, then replaces the single
host60 hash in each of the three files that check it with the target host's hash,
compiles twice and requires the two builds to agree. None of the host methods the
add-on hooks are touched by the v61 or v62 patches; the live checks play potions,
discards and shops through it. The frozen add-on, its sources and its report are
never edited. ``apply`` swaps the add-on in memory, in each game process, after the
host and game build swaps, and only when the host is not the frozen one.

Declaration v2 (main-v8) is the same re-pin built for one more host, game build v63
(event numbers and offered relic ids), besides all the v1 hosts; v1 stays as built and
main-v7 keeps using it. A plan names the declaration it plays with (``adapter``; v1
when it names none). Game build v63 touches only the event screen, which the add-on
does not hook.

Declaration v3 (main-v11) adds game build v64 (finished reward sets are released) to
the v2 hosts. Build v64 changes only the host's own reward selector and map move,
which the add-on does not hook either.

Declaration v4 (main-v14) adds game build v65 (a fight is waited for until it starts)
to the v3 hosts. Build v65 changes only the host's own combat-room check, which the
add-on does not hook.

Declaration v5 (main-v29) adds game build v66 (Lord's Parasol's purchases finish before
the player acts) to the v4 hosts. Build v66 changes the host's own decision-point, shop and
map-move checks and adds a hook on that relic; the add-on hooks none of them.

Declaration v6 (for main-v30) adds game build v67 (the host's queue of waiting game steps
is safe for two threads) to the v5 hosts. The add-on does not hook that queue.

Declaration v7 (for main-v31) adds game build v68 (hand attacks carry the game's damage
number against each enemy) to the v6 hosts. The add-on does not hook the combat screen.

Declaration v8 (for main-v32) adds game build v69 (a save can be loaded in a program that
already played a game) to the v7 hosts. The add-on does not hook the host's commands.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any
from unittest.mock import patch

from spireshift import entity_host, native_deferred_potions_v1, native_lifecycle_worker
from spireshift.engine_learning import identified
from spireshift.engine_native import _private_path
from spireshift.engine_qualification import _sha_file
from spireshift.native_win4_game import write

SCHEMA = "entity-adapter-v1"
REPORT_SCHEMA = "entity-repinned-headless-adapter-v1"
STATUS = "repinned_adapter_built"
DECLARATION = "configs/entity-learning/headless-adapter-repinned-v1.json"
WORKSPACE = "artifacts/entity-learning/adapter-repinned-v1"
DECLARATION_V2 = "configs/entity-learning/headless-adapter-repinned-v2.json"
WORKSPACE_V2 = "artifacts/entity-learning/adapter-repinned-v2"
DECLARATION_V3 = "configs/entity-learning/headless-adapter-repinned-v3.json"
WORKSPACE_V3 = "artifacts/entity-learning/adapter-repinned-v3"
DECLARATION_V4 = "configs/entity-learning/headless-adapter-repinned-v4.json"
WORKSPACE_V4 = "artifacts/entity-learning/adapter-repinned-v4"
DECLARATION_V5 = "configs/entity-learning/headless-adapter-repinned-v5.json"
WORKSPACE_V5 = "artifacts/entity-learning/adapter-repinned-v5"
DECLARATION_V6 = "configs/entity-learning/headless-adapter-repinned-v6.json"
DECLARATION_V7 = "configs/entity-learning/headless-adapter-repinned-v7.json"
DECLARATION_V8 = "configs/entity-learning/headless-adapter-repinned-v8.json"
WORKSPACE_V6 = "artifacts/entity-learning/adapter-repinned-v6"
WORKSPACE_V7 = "artifacts/entity-learning/adapter-repinned-v7"
WORKSPACE_V8 = "artifacts/entity-learning/adapter-repinned-v8"
FROZEN_HOST = "8e0aba9e9c1f0e9eebfcf8238ba01a274a0c7d4920ae345d9efcd281615b1665"
# The only files that check the host hash, each exactly once.
PINNED = (
    "mod/SpireShift.HeadlessDeferredPotions/DeferredPotions.cs",
    "mod/SpireShift.HeadlessPotionQueue/PotionQueue.cs",
    "mod/SpireShift.HeadlessMerchantOverlayV2/MerchantOverlay.cs",
)
PROJECT = native_deferred_potions_v1.PROJECT
ASSEMBLY = f"{PROJECT.name}.dll"
TOOLCHAIN_REPORT = "artifacts/native-entry-text-repair/native-build-v56/report.json"


def frozen_adapter(root: Path, ctx: dict[str, Any]) -> dict[str, Any]:
    """The frozen add-on's report, checked to be what the context loads, from these sources."""
    report = identified(root / native_deferred_potions_v1.AREA / "adapter.json")
    if (
        report["status"] != "deferred_potion_adapter_reproduced"
        or report["adapter"]["sha256"] != ctx["lifecycle_adapter"]["sha256"]
        or _sha_file(Path(ctx["lifecycle_adapter"]["path"])) != ctx["lifecycle_adapter"]["sha256"]
        or report["sources"] != native_deferred_potions_v1.sources(root)
    ):
        raise ValueError("The frozen add-on or its sources are not the ones the context loads")
    return report


def host_contexts(
    root: Path,
    v63: bool = False,
    source: Path | None = None,
    v64: bool = False,
    v65: bool = False,
    v66: bool = False,
    v67: bool = False,
    v68: bool = False,
    v69: bool = False,
) -> dict[str, dict[str, Any]]:
    """The newer hosts the entity player can run (main-v7, the hand-off check, with
    ``v63`` game build v63 for main-v8, with ``v64`` game build v64 for main-v11, with
    ``v65`` game build v65 for main-v14, with ``v66`` game build v66 for main-v29, with
    ``v67`` game build v67 for main-v30, with ``v68`` game build v68 for main-v31 and with
    ``v69`` game build v69 for main-v32, their declarations read from ``source``)."""
    from spireshift.entity_game_build import apply as apply_build
    from spireshift.entity_host_build import finished
    from spireshift.entity_training import (
        GAME_BUILD_V62,
        GAME_BUILD_V63,
        GAME_BUILD_V64,
        GAME_BUILD_V65,
        GAME_BUILD_V66,
        GAME_BUILD_V67,
        GAME_BUILD_V68,
        GAME_BUILD_V69,
        HOST_V61,
    )
    from spireshift.native_normalization_inputs_v2 import context, load

    base = context(root, load(root))

    def test(name: str) -> dict[str, Any]:
        report = entity_host.built(root, finished(root, name), allow_test=True)
        return entity_host.swap(root, base, report)

    v61 = entity_host.apply(root, base, HOST_V61)
    hosts = {
        "frozen": base,
        "v61": v61,
        "v62": apply_build(root, v61, GAME_BUILD_V62),
        "test-v60-slow": test("test-v60-slow"),
        "test-v61-slow": test("test-v61-slow"),
    }
    if v63:
        hosts["v63"] = apply_build(root, v61, GAME_BUILD_V63, source)
    if v64:
        hosts["v64"] = apply_build(root, v61, GAME_BUILD_V64, source)
    if v65:
        hosts["v65"] = apply_build(root, v61, GAME_BUILD_V65, source)
    if v66:
        hosts["v66"] = apply_build(root, v61, GAME_BUILD_V66, source)
    if v67:
        hosts["v67"] = apply_build(root, v61, GAME_BUILD_V67, source)
    if v68:
        hosts["v68"] = apply_build(root, v61, GAME_BUILD_V68, source)
    if v69:
        hosts["v69"] = apply_build(root, v61, GAME_BUILD_V69, source)
    return hosts


def host_file(ctx: dict[str, Any]) -> Path:
    """The host program file the add-on hashes, checked against the context's pin."""
    native = ctx["native"]
    path = Path(native["candidate"]) / "src/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"
    if _sha_file(path) != native["build"]["artifact_sha256"]:
        raise ValueError("The host program on disk is not the pinned one")
    return path


def build(
    root: Path,
    out: Path,
    v63: bool = False,
    source: Path | None = None,
    v64: bool = False,
    v65: bool = False,
    v66: bool = False,
    v67: bool = False,
    v68: bool = False,
    v69: bool = False,
) -> dict[str, Any]:
    """Re-pin the frozen add-on to each newer host, two agreeing builds each.

    ``source`` is the checkout holding this script and the newer declarations (default
    ``root``), so the build can run from a checkout of a newer branch while the outputs
    land in the working tree that plays the games.
    """
    from spireshift.native_a8_tactical_session import frozen

    hosts = host_contexts(root, v63, source, v64, v65, v66, v67, v68, v69)
    base = hosts.pop("frozen")
    if base["native"]["build"]["artifact_sha256"] != FROZEN_HOST:
        raise ValueError("The frozen context does not play host60")
    host_file(base)
    previous = frozen_adapter(root, base)
    before = frozen(root, base)
    compiler = identified(root / TOOLCHAIN_REPORT)["build"]["toolchain"]
    sources = native_deferred_potions_v1.sources(root)
    out.mkdir(parents=True, exist_ok=False)

    def copy(folder: Path) -> Path:
        for relative in sources:
            target = folder / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(root / relative, target)
        return folder

    def compile_copy(folder: Path, candidate: Path, logs: Path) -> dict[str, str]:
        project = folder / PROJECT
        with patch.multiple(native_lifecycle_worker, PROJECT=project, ASSEMBLY=ASSEMBLY):
            return native_lifecycle_worker.build_adapter(root, candidate, logs, compiler)

    # The copy, unchanged, against the frozen host: does it give the frozen bytes?
    unchanged = compile_copy(
        copy(out / "unchanged/src"), Path(base["native"]["candidate"]), out / "unchanged/build"
    )
    builds: dict[str, dict[str, Any]] = {}
    for name, ctx in hosts.items():
        target = ctx["native"]["build"]["artifact_sha256"]
        host_file(ctx)
        if target == FROZEN_HOST or any(
            ctx["native"]["build"][k] != base["native"]["build"][k]
            for k in ("runtime_sts2_sha256", "godot_stub_sha256")
        ):
            raise ValueError("A newer host must differ from host60 and share its game DLLs")
        folder = copy(out / name / "src")
        for relative in PINNED:
            text = (folder / relative).read_text()
            if text.count(FROZEN_HOST) != 1:
                raise ValueError("The add-on's host check changed shape")
            (folder / relative).write_text(text.replace(FROZEN_HOST, target))
        changed = sorted(r for r in sources if _sha_file(folder / r) != sources[r])
        if changed != sorted(PINNED):
            raise ValueError("The re-pin changed an undeclared add-on file")
        adapter = compile_copy(folder, Path(ctx["native"]["candidate"]), out / name / "build")
        builds[name] = {
            "host_artifact_sha256": target,
            "host_candidate": str(ctx["native"]["candidate"]),
            "adapter": {
                "path": str(Path(adapter["path"]).relative_to(root)),
                "sha256": adapter["sha256"],
            },
            "repinned_sources": {r: _sha_file(folder / r) for r in PINNED},
        }
    if len({b["adapter"]["sha256"] for b in builds.values()}) != len(builds):
        raise ValueError("Two hosts got the same add-on bytes")
    if native_deferred_potions_v1.sources(root) != sources or frozen(root, base) != before:
        raise ValueError("The frozen add-on sources, game, host or Adam changed during the build")
    frozen_adapter(root, base)
    return write(
        out / "report.json",
        {
            "schema_version": REPORT_SCHEMA,
            "status": STATUS,
            "frozen_host_sha256": FROZEN_HOST,
            "previous_adapter_sha256": previous["adapter"]["sha256"],
            "unchanged_copy_sha256": unchanged["sha256"],
            "unchanged_copy_reproduces_frozen": unchanged["sha256"]
            == previous["adapter"]["sha256"],
            "sources": sources,
            "replaced_files": list(PINNED),
            "builds_per_host": 2,
            "hosts": builds,
            "implementation": {
                "src/spireshift/entity_adapter.py": _sha_file(Path(__file__).resolve()),
            },
            "frozen_checks": before,
            "new_games": 0,
            "optimizer_updates": 0,
        },
    )


def declaration(root: Path, path: str = DECLARATION) -> dict[str, Any]:
    doc: dict[str, Any] = json.loads((root / path).read_text())
    if (
        doc.get("schema_version") != SCHEMA
        or set(doc) != {"schema_version", "label", "purpose", "frozen_host_sha256", "build"}
        or doc["frozen_host_sha256"] != FROZEN_HOST
        or set(doc["build"]) != {"report", "report_id"}
    ):
        raise ValueError("Unexpected add-on declaration")
    return doc


def built(root: Path, doc: dict[str, Any]) -> dict[str, Any]:
    """The declared re-pin report, checked against its sources and the files on disk."""
    if not doc["build"]["report_id"]:
        raise ValueError("The re-pinned add-on has not been built and pinned yet")
    report = identified(root / doc["build"]["report"])
    if (
        report["report_id"] != doc["build"]["report_id"]
        or report["schema_version"] != REPORT_SCHEMA
        or report["status"] != STATUS
        or report["frozen_host_sha256"] != FROZEN_HOST
        or report["sources"] != native_deferred_potions_v1.sources(root)
    ):
        raise ValueError("The re-pinned add-on report does not match its declaration")
    for host in report["hosts"].values():
        if _sha_file(_private_path(root, host["adapter"]["path"])) != host["adapter"]["sha256"]:
            raise ValueError("A re-pinned add-on changed on disk")
    return report


def apply(
    root: Path, ctx: dict[str, Any], path: str = DECLARATION, source: Path | None = None
) -> dict[str, Any]:
    """The context loading the add-on re-pinned to its host (unchanged on host60).

    ``source`` is a checkout holding the declaration (default ``root``)."""
    host = ctx["native"]["build"]["artifact_sha256"]
    if host == FROZEN_HOST:
        return ctx
    report = built(root, declaration(root if source is None else source, path))
    if ctx["lifecycle_adapter"]["sha256"] != report["previous_adapter_sha256"]:
        raise ValueError("The context's add-on is not the one that was re-pinned")
    matches = [h for h in report["hosts"].values() if h["host_artifact_sha256"] == host]
    if len(matches) != 1:
        raise ValueError("No re-pinned add-on was built for this host")
    entry = matches[0]
    adapter = {
        "path": str(_private_path(root, entry["adapter"]["path"]).resolve()),
        "sha256": entry["adapter"]["sha256"],
    }
    return {**ctx, "lifecycle_adapter": adapter}


def identity(root: Path, host: str | None, path: str | None = None) -> dict[str, Any] | None:
    """What a record keeps about the add-on (None when the plan plays host60)."""
    if host is None:
        return None
    path = DECLARATION if path is None else path
    doc = declaration(root, path)
    return {"declaration": path, "label": doc["label"], **doc["build"]}


if __name__ == "__main__":
    import sys

    here = Path.cwd()
    # This script's own checkout (src/spireshift/ -> repository root) holds the newer
    # declarations; run it with that checkout's src first on PYTHONPATH.
    checkout = Path(__file__).resolve().parents[2]
    # ``v2`` builds declaration v2 (all v1 hosts plus game build v63), ``v3`` declaration
    # v3 (v2's hosts plus game build v64), ``v4`` declaration v4 (v3's hosts plus game
    # build v65), ``v5`` declaration v5 (v4's hosts plus game build v66), ``v6``
    # declaration v6 (v5's hosts plus game build v67), ``v7`` declaration v7 (v6's hosts
    # plus game build v68), ``v8`` declaration v8 (v7's hosts plus game build v69);
    # otherwise v1.
    named = sys.argv[1:]
    eighth = named == ["v8"]
    seventh = eighth or named == ["v7"]
    sixth = seventh or named == ["v6"]
    fifth = sixth or named == ["v5"]
    fourth = fifth or named == ["v4"]
    third = fourth or named == ["v3"]
    second = third or named == ["v2"]
    folder = (
        WORKSPACE_V8
        if eighth
        else WORKSPACE_V7
        if seventh
        else WORKSPACE_V6
        if sixth
        else WORKSPACE_V5
        if fifth
        else WORKSPACE_V4
        if fourth
        else WORKSPACE_V3
        if third
        else WORKSPACE_V2
        if second
        else WORKSPACE
    )
    hosts = (third, fourth, fifth, sixth, seventh, eighth)
    result = build(here, here / folder, second, checkout, *hosts)
    keys = ("status", "report_id", "unchanged_copy_reproduces_frozen", "hosts")
    print(json.dumps({k: result[k] for k in keys}, indent=1))
