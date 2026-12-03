"""Build the game host with the card-reward hand-off repair over support build 60.

Build 60's host answered a card reward (pick, Skip or another alternative) by
signalling the game thread, sleeping a fixed 50 ms and reading the screen again.
The game thread clears its pending reward only after it wakes, so on a busy Mac
the host could read the old reward back as current; the first answer still landed
and the player's next answer failed with "No native card reward selection is
pending" (all 190 such main-v6 failures; see docs/entity-card-reward-handoff-v61.md).
The repair waits, up to five seconds, for that exact pending reward to be taken.

``production`` builds the repaired host (v61). The two ``test-*`` variants add a
test-only 250 ms delay to the game thread after it is signalled, on build 60 and on
v61, so the old failure and the repair can be shown on demand. Test builds are
marked ``training_allowed: false``; entity_host refuses them outside the check.

Only ``src/Sts2Headless/RunSimulator.cs`` changes. The game (``lib/sts2.dll``), the
Godot support library, the compiler and the runtime stay the pinned ones; two
independent builds must produce the same assembly. Build 60 itself is never edited.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from spireshift.engine_learning import identified
from spireshift.engine_qualification import _inventory, _sha_file
from spireshift.native_win4_game import write
from spireshift.native_win5_build import source_inventory

PARENT = "artifacts/native-win-curriculum/soul-nexus-build-v60"
PARENT_SCHEMA = "native-headless-soul-nexus-build-v60"
TOOLCHAIN_REPORT = "artifacts/native-entry-text-repair/native-build-v56/report.json"
PROBE = "backend-patches/godot-node-index-v1/Probe.csproj"
FIX = "backend-patches/card-reward-handoff-v1/card-reward-handoff.patch"
SLOW = "backend-patches/card-reward-handoff-v1/slow-game-thread-test.patch"
CHANGED_FILE = "Sts2Headless/RunSimulator.cs"
SCHEMA = "native-headless-card-reward-handoff-build-v61"
VARIANTS: dict[str, dict[str, Any]] = {
    "production": {
        "workspace": "artifacts/native-win-curriculum/card-reward-handoff-build-v61",
        "patches": [FIX],
        "status": "card_reward_handoff_built",
        "training_allowed": True,
    },
    "test-v60-slow": {
        "workspace": "artifacts/native-win-curriculum/card-reward-handoff-test-v60-slow",
        "patches": [SLOW],
        "status": "test_only_slow_game_thread_built",
        "training_allowed": False,
    },
    "test-v61-slow": {
        "workspace": "artifacts/native-win-curriculum/card-reward-handoff-test-v61-slow",
        "patches": [FIX, SLOW],
        "status": "test_only_slow_game_thread_built",
        "training_allowed": False,
    },
}


def attempts(root: Path, variant: str) -> list[Path]:
    """This variant's workspaces in attempt order: the plain name, then -t2, -t3, ..."""
    base = root / VARIANTS[variant]["workspace"]
    found: list[Path] = []
    n = 1
    while True:
        folder = base if n == 1 else base.with_name(f"{base.name}-t{n}")
        if not folder.exists():
            return found
        found.append(folder)
        n += 1


def finished(root: Path, variant: str) -> str:
    """The one attempt of a variant that finished (wrote its report), as a root path."""
    done = [f for f in attempts(root, variant) if (f / "report.json").exists()]
    if len(done) != 1:
        raise ValueError(f"Expected exactly one finished {variant} host build, found {len(done)}")
    return str((done[0] / "report.json").relative_to(root))


def parent_build(root: Path) -> tuple[dict[str, Any], dict[str, Any], Path]:
    """Build 60's report, its single agreed build, and its unchanged candidate."""
    report = identified(root / PARENT / "report.json")
    if report["schema_version"] != PARENT_SCHEMA or report["status"] != "soul_nexus_bridge_built":
        raise ValueError("The parent must be support build 60")
    build = report["builds"][0]
    candidate = root / build["candidate"]
    if _inventory(candidate) != report["candidate_inventory"]:
        raise ValueError("Support build 60's candidate changed since it was built")
    return report, build, candidate


def played_context(root: Path) -> dict[str, Any]:
    """The context the entity games play with, which must bind build 60."""
    from spireshift.native_normalization_inputs_v2 import context, load

    ctx = context(root, load(root))
    _, build, candidate = parent_build(root)
    native = ctx["native"]
    if (
        Path(native["candidate"]).resolve() != candidate.resolve()
        or native["build"]["artifact_sha256"] != build["artifact_sha256"]
        or native["build"]["artifact_mvid"] != build["artifact_mvid"]
    ):
        raise ValueError("The entity games no longer play support build 60")
    return ctx


def build(root: Path, variant: str, source: Path | None = None) -> dict[str, Any]:
    """Build one variant into its own new workspace under ``root``.

    ``source`` is the checkout holding this script and the patches (default ``root``):
    the build can run from a checkout of this branch while the outputs land beside
    build 60 in the working tree that plays the games. Patches are recorded by their
    repository path and bytes, so the played tree must later hold the same files.
    """
    spec = VARIANTS[variant]
    source = root if source is None else source
    # A stopped attempt is kept as it is; the next one gets its own -tN folder.
    if any((f / "report.json").exists() for f in attempts(root, variant)):
        raise ValueError(f"The {variant} host is already built; preserved, not rebuilt")
    tried = len(attempts(root, variant))
    out = root / spec["workspace"]
    if tried:
        out = out.with_name(f"{out.name}-t{tried + 1}")
    parent, parent_artifact, old = parent_build(root)
    ctx = played_context(root)
    expected_game = parent_artifact["runtime_sts2_sha256"]
    expected_stub = parent_artifact["godot_stub_sha256"]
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
            timeout=170,
            # The workspace sits inside this repository's ignored artifacts/ tree. Without
            # a ceiling, `git apply` in a candidate finds the outer repository, treats the
            # patch paths as relative to its root and skips them while exiting 0.
            env={**os.environ, "DOTNET_ROLL_FORWARD": "Major", "GIT_CEILING_DIRECTORIES": str(out)},
            check=False,
        )
        (out / f"step-{step:02d}.log").write_text(result.stdout + result.stderr)
        step += 1
        if result.returncode:
            raise ValueError("Host build or ABI probe failed. Preserve the recorded step.")
        return result.stdout

    run(["dotnet", "build", str(root / PROBE), "--artifacts-path", str(out / "probe"), "-v:q"])
    probe = next((out / "probe/bin").rglob("Probe.dll"))
    runtime = str(Path(ctx["native"]["runtime"]) / "dotnet")

    def inspect(artifact: Path) -> dict[str, Any]:
        output = run([runtime, str(probe), "fingerprint", str(artifact)])
        return dict(json.loads(output.strip().splitlines()[-1]))

    original_sources = source_inventory(old)
    builds: list[dict[str, Any]] = []
    for name in ("candidate", "independent-build"):
        candidate = out / name
        shutil.copytree(old, candidate, ignore=shutil.ignore_patterns(".git", "bin", "obj"))
        for patch in spec["patches"]:
            run(
                ["git", "apply", "-v", "--no-index", "--whitespace=error-all", str(source / patch)],
                candidate,
            )
        sources = source_inventory(candidate)
        changed = sorted(
            k
            for k in original_sources.keys() | sources.keys()
            if original_sources.get(k) != sources.get(k)
        )
        if changed != [CHANGED_FILE]:
            raise ValueError("The host patch changed an undeclared source file")
        # Reuse build 60's Godot stub outputs: rebuilding would stamp this checkout's
        # revision into the otherwise unchanged support library.
        for directory in ("bin/Release/net9.0", "obj/Release/net9.0/ref"):
            stub_dir = Path("src/GodotStubs") / directory
            shutil.copytree(old / stub_dir, candidate / stub_dir)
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
        if game_hash != expected_game:
            raise ValueError("Frozen game assembly changed")
        stub = candidate / "src/Sts2Headless/bin/Release/net9.0/GodotSharp.dll"
        if _sha_file(stub) != expected_stub:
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
        raise ValueError("Independent host builds disagree")
    if builds[0]["artifact_sha256"] == parent_artifact["artifact_sha256"]:
        raise ValueError("The patched host is byte-identical to build 60")
    if _inventory(old) != parent["candidate_inventory"]:
        raise ValueError("Support build 60's candidate changed during the build")
    this = Path(__file__).resolve()
    return write(
        out / "report.json",
        {
            "schema_version": SCHEMA,
            "variant": variant,
            "status": spec["status"],
            "training_allowed": spec["training_allowed"],
            "parent_report": f"{PARENT}/report.json",
            "parent_report_id": parent["report_id"],
            "parent_artifact_sha256": parent_artifact["artifact_sha256"],
            "builds": builds,
            "candidate_inventory": _inventory(root / builds[0]["candidate"]),
            "changed_production_source_files": [CHANGED_FILE],
            "patches": {patch: _sha_file(source / patch) for patch in spec["patches"]},
            "sources": {
                PROBE: _sha_file(root / PROBE),
                "backend-patches/godot-node-index-v1/Program.cs": _sha_file(
                    root / "backend-patches/godot-node-index-v1/Program.cs"
                ),
                "src/spireshift/entity_host_build.py": _sha_file(this),
            },
            "evidence": {
                str(path.relative_to(root)): _sha_file(path)
                for path in sorted(out.glob("step-*.log"))
            },
            "new_games": 0,
            "optimizer_updates": 0,
        },
    )


if __name__ == "__main__":
    chosen = sys.argv[1:] or ["production"]
    if any(v not in VARIANTS for v in chosen):
        raise SystemExit(f"Variants: {', '.join(VARIANTS)}")
    # This script's own checkout (src/spireshift/ -> repository root) holds the patches.
    here = Path(__file__).resolve().parents[2]
    for v in chosen:
        result = build(Path.cwd(), v, here)
        print(
            json.dumps(
                {
                    "variant": v,
                    "report": finished(Path.cwd(), v),
                    "status": result["status"],
                    "report_id": result["report_id"],
                    "artifact_sha256": result["builds"][0]["artifact_sha256"],
                }
            )
        )
