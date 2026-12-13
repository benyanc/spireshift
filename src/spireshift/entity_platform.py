"""Run the entity player's games on Linux (a cloud machine or a container on the Mac).

On the Mac this module changes nothing: ``apply`` returns the worker context as it is,
and the game runs on the pinned osx-arm64 runtime and frozen node, inside the macOS
sandbox, exactly as before.

On Linux the repository and the frozen game archive are mounted at the same absolute
paths as on the Mac (see docs/linux-cloud-v1.md), so every pinned path, hash and
recipe check still runs unchanged against the same files. Only the programs that
execute differ: the game host runs on the Linux build of the same .NET runtime
(9.0.7), the projection and converter on the Linux build of the same node (24.22.1),
and the macOS ``sandbox-exec`` launcher is a small shim (the container is the
isolation; there is no personal game profile in it). Those three, and the Python,
torch and machine kind, are declared in ``configs/entity-learning/<platform>.json``
and checked here, byte for byte, before any game starts. The game assembly, host
build, Godot stub and helper add-on are the same files the Mac uses, and the node
worker still checks their fingerprints when it starts each game.

The declaration is chosen with ``SPIRESHIFT_PLATFORM`` (the container image sets it).
It must be unset on the Mac and set on Linux, so a run can never quietly mix the two.

The frozen-input chain that builds a worker's context also checks the machine it runs
on (system, kernel, Python and node executables, numpy files), so it refuses any
machine but the Mac that recorded it, by design. Linux therefore never rebuilds that
context. On the Mac, ``snapshot`` builds it exactly as a game worker and the trainer's
guard do, and saves it with the list of every file the build read and its SHA-256
(about 16,000 files, 3.2 GB: recipes, evidence, game archive, host and add-on builds,
frozen code). On Linux the trainer re-hashes that whole list at start and end (as the
Mac guard re-checks its frozen inputs), and workers load the saved context. A changed
or missing file stops the run; a new plan, host, game build or add-on needs a new
snapshot from the Mac.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
from pathlib import Path
from typing import Any

ENVIRONMENT = "SPIRESHIFT_PLATFORM"
# Beside the code that reads them (src/spireshift -> configs/entity-learning).
DECLARATIONS = Path(__file__).resolve().parents[2] / "configs/entity-learning"
SCHEMA = "spireshift-linux-platform-v1"
MACHINES = {"x86_64": "amd64", "amd64": "amd64", "aarch64": "arm64", "arm64": "arm64"}


def name() -> str | None:
    """The declared platform: None on the Mac, the declaration's name on Linux."""
    chosen = os.environ.get(ENVIRONMENT) or None
    if sys.platform == "darwin":
        if chosen is not None:
            raise ValueError(f"{ENVIRONMENT} is for Linux only; unset it on the Mac")
        return None
    if not sys.platform.startswith("linux"):
        raise ValueError(f"Unsupported platform {sys.platform}")
    if chosen is None:
        raise ValueError(f"Set {ENVIRONMENT} to a declared Linux platform (see the container)")
    return chosen


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def declaration(chosen: str) -> dict[str, Any]:
    if Path(chosen).name != chosen:
        raise ValueError("Name a platform declaration, not a path")
    doc: dict[str, Any] = json.loads((DECLARATIONS / f"{chosen}.json").read_text())
    if doc.get("schema_version") != SCHEMA or doc.get("name") != chosen:
        raise ValueError(f"{chosen} is not a {SCHEMA} declaration")
    return doc


def machine() -> str:
    found = MACHINES.get(platform.machine().lower())
    if found is None:
        raise ValueError(f"Unsupported machine {platform.machine()}")
    return found


def check() -> dict[str, Any] | None:
    """Verify the declared Linux tools; None on the Mac. Returns the tools to use."""
    chosen = name()
    if chosen is None:
        return None
    doc = declaration(chosen)
    arch = machine()
    tools = doc["machines"].get(arch)
    if tools is None:
        raise ValueError(f"{chosen} declares no tools for {arch}")
    for label, pin in tools["files"].items():
        path = Path(pin["path"])
        if not path.is_file() or sha256(path) != pin["sha256"]:
            raise ValueError(f"Linux tool {label} ({path}) is missing or changed")
    import torch

    if torch.__version__.split("+")[0] != doc["torch"]:
        raise ValueError(f"torch {torch.__version__} is not the declared {doc['torch']}")
    if platform.python_version() != doc["python"]:
        raise ValueError(f"Python {platform.python_version()} is not the declared {doc['python']}")
    return {
        "name": chosen,
        "machine": arch,
        "runtime": tools["runtime"],
        "node": tools["node"],
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
    }


SNAPSHOTS = Path("artifacts/entity-learning/linux-context")
SNAPSHOT_SCHEMA = "spireshift-linux-context-v1"
# Read while building the context but not frozen inputs: the interpreter and installed
# packages (Linux has its own, declared above) and the entity code being run.
SKIPPED_PARTS = (".venv", "__pycache__", "site-packages")
SKIPPED_PREFIXES = ("src/spireshift/entity_",)
# Mounted at the same path on Linux (docs/linux-cloud-v1.md).
ARCHIVES = Path.home() / "Library/Application Support/SpireShift/frozen-games"


def plan_args(plan: dict[str, Any]) -> list[str | None]:
    """The worker arguments a context depends on (entity_game.init_worker)."""
    return [plan.get(k) for k in ("projection", "host", "game_build", "adapter")]


def snapshot_key(args: list[str | None]) -> str:
    return hashlib.sha256(json.dumps(args).encode()).hexdigest()[:16]


def kept(root: Path, opened: str) -> str | None:
    """A read file as recorded: root-relative inside the repository, else absolute."""
    path = Path(opened)
    if not path.is_absolute():
        path = Path.cwd() / path
    if not path.is_file() or any(p in SKIPPED_PARTS for p in path.parts):
        return None
    try:
        rel = path.relative_to(root)
    except ValueError:
        # Outside the repository only the frozen game archive is a frozen input; the
        # rest (interpreter, uv, system files) are the Mac's own tools.
        return str(path) if path.is_relative_to(ARCHIVES) else None
    text = rel.as_posix()
    return None if text.startswith(SKIPPED_PREFIXES) else text


def manifest_files(root: Path, files: dict[str, str]) -> str:
    """Re-hash every recorded file; their combined digest, or an error on any change."""
    for rel, expected in files.items():
        path = Path(rel) if rel.startswith("/") else root / rel
        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f"Frozen input {rel} is missing or changed since the Mac snapshot")
    return hashlib.sha256(json.dumps(sorted(files.items())).encode()).hexdigest()


def snapshot(root: Path, plan_name: str) -> dict[str, Any]:
    """On the Mac: save the verified worker and guard contexts for Linux runs of a plan."""
    import pickle
    import subprocess

    if name() is not None:
        raise ValueError("Take the snapshot on the Mac, where the frozen chain verifies")
    from spireshift import entity_game
    from spireshift.entity_training import find_plan
    from spireshift.native_a8_tactical_session import frozen
    from spireshift.native_normalization_inputs_v2 import context, load

    plan = find_plan(plan_name)
    args = plan_args(plan)
    opened: set[str] = set()

    def hook(event: str, values: tuple[Any, ...]) -> None:
        if event == "open" and values and isinstance(values[0], str | bytes | os.PathLike):
            opened.add(os.fsdecode(values[0]))

    sys.addaudithook(hook)
    nice = os.nice
    os.nice = lambda _: 0  # the snapshot process plays no game
    projection, host, game_build, adapter = args
    try:
        entity_game.init_worker(str(root), projection, host, None, game_build, adapter)
    finally:
        os.nice = nice
    worker = entity_game.WORKER["ctx"]
    cfg = load(root)
    base = context(root, cfg)
    checks = frozen(root, base)
    files = {}
    for found in sorted(opened):
        rel = kept(root, found)
        if rel is not None:
            files[rel] = sha256(root / rel if not rel.startswith("/") else Path(rel))
    blob = pickle.dumps({"worker": worker, "workspace": cfg["workspace"], "frozen": checks})
    out = root / SNAPSHOTS / snapshot_key(args)
    out.mkdir(parents=True, exist_ok=True)
    (out / "context.pkl").write_bytes(blob)
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, capture_output=True, text=True
    ).stdout.strip()
    doc = {
        "schema_version": SNAPSHOT_SCHEMA,
        "plan": plan_name,
        "args": args,
        "code_commit": commit,
        "context_sha256": hashlib.sha256(blob).hexdigest(),
        "frozen_checks": checks,
        "files": files,
        "bytes": sum(
            (root / r if not r.startswith("/") else Path(r)).stat().st_size for r in files
        ),
    }
    (out / "manifest.json").write_text(json.dumps(doc, indent=1) + "\n")
    return {k: doc[k] for k in ("plan", "args", "code_commit", "bytes")} | {
        "files": len(files),
        "folder": str(out.relative_to(root)),
    }


def saved(root: Path, args: list[str | None]) -> tuple[dict[str, Any], dict[str, Any]]:
    """The Mac snapshot for these worker arguments (manifest, contents), checked."""
    import pickle

    folder = root / SNAPSHOTS / snapshot_key(args)
    if not (folder / "manifest.json").is_file():
        raise ValueError(
            f"No Linux context snapshot for {args}; on the Mac run: "
            "uv run python -m spireshift.entity_platform snapshot <plan>"
        )
    doc: dict[str, Any] = json.loads((folder / "manifest.json").read_text())
    blob = (folder / "context.pkl").read_bytes()
    if (
        doc.get("schema_version") != SNAPSHOT_SCHEMA
        or doc["args"] != args
        or hashlib.sha256(blob).hexdigest() != doc["context_sha256"]
    ):
        raise ValueError("The Linux context snapshot does not match its manifest")
    contents: dict[str, Any] = pickle.loads(blob)  # noqa: S301 - our own verified file
    return doc, contents


def worker_context(root: Path, args: list[str | None]) -> dict[str, Any]:
    """On Linux: the saved worker context with the Linux runtime and node swapped in."""
    tools = check()
    if tools is None:
        raise ValueError("worker_context is for Linux; the Mac builds its context itself")
    ctx = dict(saved(root, args)[1]["worker"])
    runtime, node = ctx["native"]["runtime"], ctx["node"]
    return {
        **ctx,
        "native": {
            **ctx["native"],
            "runtime": Path(tools["runtime"]) if isinstance(runtime, Path) else tools["runtime"],
        },
        "node": Path(tools["node"]) if isinstance(node, Path) else tools["node"],
        "platform": tools,
    }


def guard(root: Path, args: list[str | None]) -> tuple[str, str, Any]:
    """On Linux, the trainer's frozen-input guard: (workspace, digest, re-check function)."""
    if check() is None:
        raise ValueError("guard is for Linux; the Mac checks its frozen chain itself")
    doc, contents = saved(root, args)
    files = doc["files"]

    def recheck(root: Path, _: Any) -> str:
        return manifest_files(root, files)

    return contents["workspace"], recheck(root, None), recheck


def pack(root: Path, plan_name: str, traces: Path, exclude: list[str]) -> dict[str, Any]:
    """On the Mac: the files a cloud machine needs for a plan, beyond a git checkout.

    The snapshot's frozen inputs, plus every file the Linux container's processes opened
    while running the plan's check (``traces``: SPIRESHIFT_TRACE_OPENS output), minus files
    git provides and the check's own outputs (``exclude``: root-relative folders).
    Writes upload-repository.txt (root-relative) and upload-archive.txt (absolute).
    """
    import subprocess

    from spireshift.entity_training import find_plan

    args = plan_args(find_plan(plan_name))
    doc, _ = saved(root, args)
    folder = root / SNAPSHOTS / snapshot_key(args)
    tracked = set(
        subprocess.run(
            ["git", "ls-files", "-z"], cwd=root, capture_output=True, text=True, check=True
        ).stdout.split("\0")
    )
    wanted = set(doc["files"]) | {str(p.relative_to(root)) for p in folder.iterdir()}
    for trace in traces.glob("*.txt"):
        for line in trace.read_text().splitlines():
            rel = kept(root, line)
            if rel is not None:
                wanted.add(rel)
    skipped = tuple(e.rstrip("/") + "/" for e in exclude)
    repository = sorted(
        r
        for r in wanted
        if not r.startswith("/") and r not in tracked and not r.startswith(skipped)
    )
    archive = sorted(r for r in wanted if r.startswith("/"))
    (folder / "upload-repository.txt").write_text("".join(r + "\n" for r in repository))
    (folder / "upload-archive.txt").write_text("".join(r + "\n" for r in archive))
    size = sum((root / r).stat().st_size for r in repository)
    return {
        "repository_files": len(repository),
        "repository_bytes": size,
        "archive_files": len(archive),
        "archive_bytes": sum(Path(r).stat().st_size for r in archive),
        "folder": str(folder.relative_to(root)),
    }


# Game processes: 16 on the Mac (its cores and memory); a cloud machine has more.
MAC_PROCESSES = 16
LINUX_PROCESSES = 256


def most_processes() -> int:
    return MAC_PROCESSES if name() is None else LINUX_PROCESSES


def startup_slots() -> int | None:
    """How many games may start at once on Linux (SPIRESHIFT_STARTUP_SLOTS, default one
    per 4 cores); None on the Mac, which keeps entity_game.STARTUP_SLOTS. The gate only
    orders startups and never changes a game."""
    if name() is None:
        return None
    chosen = os.environ.get("SPIRESHIFT_STARTUP_SLOTS")
    return int(chosen) if chosen else max(3, (os.cpu_count() or 4) // 4)


def describe() -> dict[str, Any]:
    """Where a run plays (reports only)."""
    tools = check()
    return {"name": "macos", "machine": machine()} if tools is None else tools


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["snapshot", "pack", "check"])
    parser.add_argument("plan", nargs="?")
    parser.add_argument("--traces", type=Path, help="pack: SPIRESHIFT_TRACE_OPENS folder")
    parser.add_argument("--exclude", action="append", default=[], help="pack: output folders")
    parsed = parser.parse_args()
    here = Path.cwd()
    if parsed.command == "snapshot":
        print(json.dumps(snapshot(here, parsed.plan), indent=1))
    elif parsed.command == "pack":
        print(json.dumps(pack(here, parsed.plan, parsed.traces, parsed.exclude), indent=1))
    else:
        print(json.dumps(describe(), indent=1))
