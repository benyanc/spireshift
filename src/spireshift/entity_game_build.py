"""A labelled newer game build for the entity player, and its in-memory swap.

The frozen learning context pins one patched game build (sts2-cli Soul Nexus build
v60); main-v7 first swaps it for host v61 (card-reward hand-off, see entity_host).
Build v62 is host v61 plus one declared source patch
(``backend-patches/headless-card-numbers-v1``): pick-a-pack cards and draw, discard
and exhaust pile cards carry the game's number block, as offered and hand cards
already do. Building copies v61 twice into a new folder, applies the patch, compiles
both copies with the pinned compiler and requires them to agree byte for byte; v60,
v61, the game's own DLL and the Godot support DLL stay unchanged and are checked.
A plan names the declaration in ``configs/entity-learning/``; ``apply`` then replaces
exactly the build pins of the (host-swapped) context, in memory, in each game
process. The frozen context, its recipes, v60 and v61 are never edited.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

from spireshift import entity_host
from spireshift.engine_learning import identified
from spireshift.engine_native import _private_path
from spireshift.engine_qualification import _inventory, _sha_file
from spireshift.native_win4_game import write
from spireshift.native_win5_build import source_inventory

SCHEMA = "entity-game-build-v1"
REPORT_SCHEMA = "entity-card-numbers-game-build-v62"
STATUS = "card_numbers_build_built"
PATCH = "backend-patches/headless-card-numbers-v1/card-numbers.patch"
PROJECT = "backend-patches/godot-node-index-v1/Probe.csproj"
CHANGED_FILE = "Sts2Headless/RunSimulator.cs"
# The declared host this build is made from (and must be played after).
HOST = "configs/entity-learning/sts2-cli-card-reward-handoff-v61.json"
WORKSPACE = "artifacts/entity-learning/game-build-v62"
TOOLCHAIN_REPORT = "artifacts/native-entry-text-repair/native-build-v56/report.json"
PINS = ("artifact_sha256", "artifact_mvid")
# Game build v63 (main-v8) is host v61 plus the v62 card-numbers patch and then the
# event-facts patch (backend-patches/headless-event-facts-v1): event options carry the
# numbers bound into their text and the offered relic's id. It replaces v61 as v62
# does; a plan declares one of them. Each build is named by its last patch.
EVENT_PATCH = "backend-patches/headless-event-facts-v1/event-facts.patch"
# Game build v64 (main-v11) is v63 plus the reward-release patch
# (backend-patches/headless-reward-release-v1): a reward set the game has already
# finished (skipped when the room was left) is released, never offered again.
REWARD_PATCH = "backend-patches/headless-reward-release-v1/reward-release.patch"
# Game build v65 is v64 plus the combat-start patch (backend-patches/headless-combat-start-v1):
# a combat room entered through the map vote whose native combat has not started yet is
# waited for, never treated as a finished combat with its rewards offered.
COMBAT_START_PATCH = "backend-patches/headless-combat-start-v1/combat-start.patch"
# Game build v66 is v65 plus the Lord's Parasol patch (backend-patches/headless-lords-parasol-v1):
# the relic's automatic shop purchases finish before the player can act.
PARASOL_PATCH = "backend-patches/headless-lords-parasol-v1/lords-parasol.patch"
# Game build v67 is v66 plus the queue-lock patch (backend-patches/headless-queue-lock-v1):
# two threads can no longer take from the host's queue of waiting game steps at once.
QUEUE_PATCH = "backend-patches/headless-queue-lock-v1/queue-lock.patch"
# Game build v68 is v67 plus the damage-preview patch (backend-patches/headless-damage-preview-v1):
# hand attacks carry the game's own damage number against each enemy they can hit now.
DAMAGE_PATCH = "backend-patches/headless-damage-preview-v1/damage-preview.patch"
# Game build v69 is v68 plus the load-reset patch (backend-patches/headless-load-reset-v1):
# a save can be loaded in a program that already played a game (entity_pooled_game).
LOAD_RESET_PATCH = "backend-patches/headless-load-reset-v1/load-reset.patch"
PROGRAM_FILE = "Sts2Headless/Program.cs"
SPECS: dict[str, dict[str, Any]] = {
    PATCH: {
        "patches": (PATCH,),
        "report_schema": REPORT_SCHEMA,
        "status": STATUS,
        "workspace": WORKSPACE,
    },
    EVENT_PATCH: {
        "patches": (PATCH, EVENT_PATCH),
        "report_schema": "entity-event-facts-game-build-v63",
        "status": "event_facts_build_built",
        "workspace": "artifacts/entity-learning/game-build-v63",
    },
    REWARD_PATCH: {
        "patches": (PATCH, EVENT_PATCH, REWARD_PATCH),
        "report_schema": "entity-reward-release-game-build-v64",
        "status": "reward_release_build_built",
        "workspace": "artifacts/entity-learning/game-build-v64",
    },
    COMBAT_START_PATCH: {
        "patches": (PATCH, EVENT_PATCH, REWARD_PATCH, COMBAT_START_PATCH),
        "report_schema": "entity-combat-start-game-build-v65",
        "status": "combat_start_build_built",
        "workspace": "artifacts/entity-learning/game-build-v65",
    },
    PARASOL_PATCH: {
        "patches": (PATCH, EVENT_PATCH, REWARD_PATCH, COMBAT_START_PATCH, PARASOL_PATCH),
        "report_schema": "entity-lords-parasol-game-build-v66",
        "status": "lords_parasol_build_built",
        "workspace": "artifacts/entity-learning/game-build-v66",
    },
    QUEUE_PATCH: {
        "patches": (
            PATCH,
            EVENT_PATCH,
            REWARD_PATCH,
            COMBAT_START_PATCH,
            PARASOL_PATCH,
            QUEUE_PATCH,
        ),
        "report_schema": "entity-queue-lock-game-build-v67",
        "status": "queue_lock_build_built",
        "workspace": "artifacts/entity-learning/game-build-v67",
    },
    DAMAGE_PATCH: {
        "patches": (
            PATCH,
            EVENT_PATCH,
            REWARD_PATCH,
            COMBAT_START_PATCH,
            PARASOL_PATCH,
            QUEUE_PATCH,
            DAMAGE_PATCH,
        ),
        "report_schema": "entity-damage-preview-game-build-v68",
        "status": "damage_preview_build_built",
        "workspace": "artifacts/entity-learning/game-build-v68",
    },
    LOAD_RESET_PATCH: {
        "patches": (
            PATCH,
            EVENT_PATCH,
            REWARD_PATCH,
            COMBAT_START_PATCH,
            PARASOL_PATCH,
            QUEUE_PATCH,
            DAMAGE_PATCH,
            LOAD_RESET_PATCH,
        ),
        "report_schema": "entity-load-reset-game-build-v69",
        "status": "load_reset_build_built",
        "workspace": "artifacts/entity-learning/game-build-v69",
        "changed": [PROGRAM_FILE, CHANGED_FILE],
    },
}


def changed_files(spec: dict[str, Any]) -> list[str]:
    """The source files a build may change (sorted): one, unless it declares more."""
    return list(spec.get("changed") or [CHANGED_FILE])


def parent_build(root: Path) -> tuple[dict[str, Any], Path]:
    """The declared host v61 report and its candidate, checked unchanged on disk."""
    doc = entity_host.declaration(root, HOST)
    report = entity_host.built(root, doc["host"]["report"])
    if report["report_id"] != doc["host"]["report_id"]:
        raise ValueError("The host build on disk is not the declared host v61")
    return report, _private_path(root, report["builds"][0]["candidate"])


def build(root: Path, out: Path, source: Path | None = None, patch: str = PATCH) -> dict[str, Any]:
    """Compile a build twice from host v61 plus its declared patches (pinned dotnet SDK).

    ``patch`` names the build (``PATCH`` for v62, ``EVENT_PATCH`` for v63,
    ``REWARD_PATCH`` for v64, ``COMBAT_START_PATCH`` for v65, ``PARASOL_PATCH`` for
    v66, ``QUEUE_PATCH`` for v67, ``DAMAGE_PATCH`` for v68, ``LOAD_RESET_PATCH`` for v69);
    its patches apply in order.
    ``source`` is the checkout holding this script and the patches (default ``root``), so the
    build can run from a checkout of this branch while the outputs land in the working tree
    that plays the games. Patches are recorded by path and bytes.
    """
    from spireshift.native_normalization_inputs_v2 import context, load

    spec = SPECS[patch]
    source = root if source is None else source
    parent, old = parent_build(root)
    ctx = entity_host.apply(root, context(root, load(root)), HOST)
    native = ctx["native"]
    first = parent["builds"][0]
    if Path(native["candidate"]).resolve() != old.resolve() or any(
        native["build"][key] != first[key] for key in PINS
    ):
        raise ValueError("The entity player's context with host v61 does not play that build")
    toolchain = identified(root / TOOLCHAIN_REPORT)["build"]["toolchain"]
    sdk = subprocess.check_output(["dotnet", "--version"], text=True, timeout=10).strip()
    if sdk != toolchain["sdk_version"]:
        raise ValueError("Pinned compiler SDK changed")
    listed = subprocess.check_output(["dotnet", "--list-sdks"], text=True, timeout=10)
    sdk_dir = next(
        line.split("[", 1)[1].rstrip("]")
        for line in listed.splitlines()
        if line.startswith(sdk + " [")
    )
    if _sha_file(Path(sdk_dir) / sdk / "Roslyn/bincore/csc.dll") != toolchain["csc_sha256"]:
        raise ValueError("Pinned compiler bytes changed")
    out.mkdir(parents=True, exist_ok=False)
    step = 0

    def run(command: list[str], cwd: Path = root) -> str:
        nonlocal step
        result = subprocess.run(
            command,
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=600,
            # The workspace sits inside this repository's ignored artifacts/ tree. Without
            # a ceiling, `git apply` in a candidate finds the outer repository, treats the
            # patch paths as relative to its root and skips them while exiting 0.
            env={**os.environ, "DOTNET_ROLL_FORWARD": "Major", "GIT_CEILING_DIRECTORIES": str(out)},
            check=False,
        )
        (out / f"step-{step:02d}.log").write_text(result.stdout + result.stderr)
        step += 1
        if result.returncode:
            raise ValueError("Game build or ABI probe failed. See the recorded step log.")
        return result.stdout

    run(["dotnet", "build", str(root / PROJECT), "--artifacts-path", str(out / "probe"), "-v:q"])
    probe = next((out / "probe/bin").rglob("Probe.dll"))
    runtime = str(Path(native["runtime"]) / "dotnet")

    def inspect(artifact: Path) -> dict[str, Any]:
        output = run([runtime, str(probe), "fingerprint", str(artifact)])
        return dict(json.loads(output.strip().splitlines()[-1]))

    original_sources = source_inventory(old)
    builds: list[dict[str, Any]] = []
    for name in ("candidate", "independent-build"):
        candidate = out / name
        shutil.copytree(old, candidate, ignore=shutil.ignore_patterns(".git", "bin", "obj"))
        for step_patch in spec["patches"]:
            run(
                [
                    "git",
                    "apply",
                    "-v",
                    "--no-index",
                    "--whitespace=error-all",
                    str(source / step_patch),
                ],
                candidate,
            )
        sources = source_inventory(candidate)
        changed = sorted(
            k
            for k in original_sources.keys() | sources.keys()
            if original_sources.get(k) != sources.get(k)
        )
        if changed != changed_files(spec):
            raise ValueError("The game patch changed an undeclared source file")
        # Reuse the parent's Godot reference and runtime DLLs, as v60 and v61 did.
        for part in ("bin/Release/net9.0", "obj/Release/net9.0/ref"):
            directory = Path("src/GodotStubs") / part
            shutil.copytree(old / directory, candidate / directory)
        run(
            [
                "dotnet",
                "build",
                "src/Sts2Headless/Sts2Headless.csproj",
                "-c",
                "Release",
                "-v:q",
                "-p:BuildProjectReferences=false",
                "-p:EnableSourceControlManagerQueries=false",
            ],
            candidate,
        )
        artifact = candidate / "src/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"
        checked = inspect(artifact)
        game_hash = _sha_file(candidate / "lib/sts2.dll")
        stub = candidate / "src/Sts2Headless/bin/Release/net9.0/GodotSharp.dll"
        if game_hash != first["runtime_sts2_sha256"]:
            raise ValueError("Frozen game assembly changed")
        if _sha_file(stub) != first["godot_stub_sha256"]:
            raise ValueError("Pinned Godot support library changed")
        builds.append(
            {
                "candidate": str(candidate.relative_to(root)),
                "artifact_sha256": checked["sha256"],
                "artifact_mvid": checked["mvid"],
                "godot_stub_sha256": _sha_file(stub),
                "runtime_sts2_sha256": game_hash,
            }
        )
    if {k: v for k, v in builds[0].items() if k != "candidate"} != {
        k: v for k, v in builds[1].items() if k != "candidate"
    }:
        raise ValueError("Independent game builds disagree")
    if builds[0]["artifact_sha256"] == first["artifact_sha256"]:
        raise ValueError("The patch did not change the game build")
    parent_build(root)  # host v61 is still byte for byte what its report recorded
    return write(
        out / "report.json",
        {
            "schema_version": spec["report_schema"],
            "status": spec["status"],
            "parent_report_id": parent["report_id"],
            "parent_candidate": first["candidate"],
            "builds": builds,
            "candidate_inventory": _inventory(root / builds[0]["candidate"]),
            "changed_production_source_files": changed_files(spec),
            "sources": {
                **{p: _sha_file(source / p) for p in spec["patches"]},
                PROJECT: _sha_file(root / PROJECT),
                "src/spireshift/entity_game_build.py": _sha_file(Path(__file__).resolve()),
            },
            "evidence": {
                str(path.relative_to(root)): _sha_file(path)
                for path in sorted(out.glob("step-*.log"))
            },
            "new_games": 0,
            "optimizer_updates": 0,
        },
    )


def declaration(root: Path, path: str) -> dict[str, Any]:
    """Read a game-build declaration and check its patch bytes."""
    doc: dict[str, Any] = json.loads((root / path).read_text())
    if (
        doc.get("schema_version") != SCHEMA
        or set(doc) != {"schema_version", "label", "purpose", "replaces", "build", "evidence"}
        or set(doc["replaces"]) != {"report", "report_id", "candidate", *PINS}
        or set(doc["build"]) != {"report", "report_id", "patch", "patch_sha256"}
    ):
        raise ValueError("Unexpected game build declaration")
    if _sha_file(root / doc["build"]["patch"]) != doc["build"]["patch_sha256"]:
        raise ValueError("The declared game patch bytes changed")
    return doc


def built(root: Path, doc: dict[str, Any]) -> dict[str, Any]:
    """The declared build's report, checked against the declaration and the files on disk."""
    new, old = doc["build"], doc["replaces"]
    if not new["report_id"]:
        raise ValueError("The declared game build has not been built and pinned yet")
    spec = SPECS.get(new["patch"])
    if spec is None:
        raise ValueError("The declared game build names an unknown patch")
    report = identified(root / new["report"])
    first = report["builds"][0]
    if (
        report["report_id"] != new["report_id"]
        or report["schema_version"] != spec["report_schema"]
        or report["status"] != spec["status"]
        or report["parent_report_id"] != old["report_id"]
        or report["changed_production_source_files"] != changed_files(spec)
        or report["sources"].get(new["patch"]) != new["patch_sha256"]
        or any(p not in report["sources"] for p in spec["patches"])
        or len(report["builds"]) != 2
        or {k: v for k, v in first.items() if k != "candidate"}
        != {k: v for k, v in report["builds"][1].items() if k != "candidate"}
    ):
        raise ValueError("The game build report does not match its declaration")
    if _inventory(_private_path(root, first["candidate"])) != report["candidate_inventory"]:
        raise ValueError("The declared game build changed on disk")
    return report


def apply(
    root: Path, ctx: dict[str, Any], path: str | None, source: Path | None = None
) -> dict[str, Any]:
    """The context with its game build pins replaced as declared (unchanged when None).

    ``source`` is a checkout holding the declaration and its patch (default ``root``):
    the add-on build reads a newer declaration from its own checkout while the builds
    themselves sit in the working tree that plays the games.
    """
    if path is None:
        return ctx
    doc = declaration(root if source is None else source, path)
    old, native = doc["replaces"], ctx["native"]
    if Path(native["candidate"]).resolve() != (root / old["candidate"]).resolve() or any(
        native["build"][key] != old[key] for key in PINS
    ):
        raise ValueError("The frozen game build is not the one this declaration replaces")
    report = built(root, doc)
    first = report["builds"][0]
    frozen_dlls = ("runtime_sts2_sha256", "godot_stub_sha256")
    if any(native["build"][key] != first[key] for key in frozen_dlls):
        raise ValueError("Frozen game or Godot support DLL differs")
    swapped = {
        **native,
        "candidate": _private_path(root, first["candidate"]),
        "candidate_before": report["candidate_inventory"],
        "build": {**native["build"], **{key: first[key] for key in PINS}},
    }
    return {**ctx, "native": swapped}


def identity(root: Path, path: str | None) -> dict[str, Any] | None:
    """What a progress record keeps about the game build a run plays with."""
    if path is None:
        return None
    doc = declaration(root, path)
    return {"declaration": path, "label": doc["label"], **doc["build"]}


if __name__ == "__main__":
    import sys

    here = Path.cwd()
    # This script's own checkout (src/spireshift/ -> repository root) holds the patch.
    checkout = Path(__file__).resolve().parents[2]
    # ``v63`` builds the event-facts build, ``v64`` the reward-release build, ``v65`` the
    # combat-start build, ``v66`` the Lord's Parasol build, ``v67`` the queue-lock build,
    # ``v68`` the damage-preview build, ``v69`` the load-reset build;
    # otherwise v62 (an optional folder may follow).
    args = sys.argv[1:]
    named = {
        "v63": EVENT_PATCH,
        "v64": REWARD_PATCH,
        "v65": COMBAT_START_PATCH,
        "v66": PARASOL_PATCH,
        "v67": QUEUE_PATCH,
        "v68": DAMAGE_PATCH,
        "v69": LOAD_RESET_PATCH,
    }
    chosen = named.get(args[0], PATCH) if args else PATCH
    args = args[1:] if args[:1] and args[0] in named else args
    folder = args[0] if args else SPECS[chosen]["workspace"]
    result = build(here, here / folder, checkout, chosen)
    print(json.dumps({k: result[k] for k in ("status", "report_id", "builds")}, indent=1))
