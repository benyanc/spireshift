"""Swap the frozen game host build for a declared, labelled newer build.

The frozen learning context pins one host build (support build 60: the patched
sts2-cli program that runs the game). A plan may name a declaration in
``configs/entity-learning/`` that replaces exactly that build with a newer one built
from it by ``entity_host_build``. Only the host candidate folder, its inventory and
its assembly fingerprint change; the game assembly, Godot support library, runtime
and everything else stay as frozen. The frozen context and its recipe files are
never edited: the swap happens in memory, in each game process, and the native
worker still checks the running host's assembly hash against the swapped pin.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from spireshift.core.manifest import manifest_identifier
from spireshift.engine_learning import identified
from spireshift.engine_native import _private_path
from spireshift.engine_qualification import _inventory, _sha_file

SCHEMA = "entity-host-v1"
BUILD_SCHEMA = "native-headless-card-reward-handoff-build-v61"
KEYS = ("artifact_sha256", "artifact_mvid", "godot_stub_sha256", "runtime_sts2_sha256")


def declaration(root: Path, path: str) -> dict[str, Any]:
    """Read a declaration and check it names the declared production build."""
    doc: dict[str, Any] = json.loads((root / path).read_text())
    if (
        doc.get("schema_version") != SCHEMA
        or set(doc) != {"schema_version", "label", "purpose", "replaces", "host", "evidence"}
        or set(doc["replaces"]) != {"report", "report_id", "artifact_sha256"}
        or set(doc["host"]) != {"report", "report_id", "artifact_sha256", "patches"}
    ):
        raise ValueError("Unexpected host declaration")
    for patch, sha in doc["host"]["patches"].items():
        if _sha_file(root / patch) != sha:
            raise ValueError("The declared host patch bytes changed")
    return doc


def built(root: Path, report_path: str, *, allow_test: bool = False) -> dict[str, Any]:
    """A host build report whose candidate is still exactly what was built."""
    report = identified(root / report_path)
    if report["schema_version"] != BUILD_SCHEMA:
        raise ValueError("Not a card-reward hand-off host build")
    if not report["training_allowed"] and not allow_test:
        raise ValueError("A test-only host build cannot play learning or test games")
    first = report["builds"][0]
    if any(first[k] != b[k] for b in report["builds"] for k in KEYS):
        raise ValueError("The host build's independent builds disagree")
    for patch, sha in report["patches"].items():
        if _sha_file(root / patch) != sha:
            raise ValueError("The host build's patch bytes changed")
    if _inventory(root / first["candidate"]) != report["candidate_inventory"]:
        raise ValueError("The host build's candidate changed since it was built")
    return report


def swap(root: Path, ctx: dict[str, Any], report: dict[str, Any]) -> dict[str, Any]:
    """The context playing ``report``'s host instead of the build it was made from."""
    native = ctx["native"]
    pin = native["build"]
    if pin["artifact_sha256"] != report["parent_artifact_sha256"]:
        raise ValueError("The frozen host is not the build this one replaces")
    first = report["builds"][0]
    if any(first[k] != pin[k] for k in ("godot_stub_sha256", "runtime_sts2_sha256")):
        raise ValueError("The game or Godot support library would change")
    swapped = {
        **native,
        "candidate": _private_path(root, first["candidate"]),
        "candidate_before": report["candidate_inventory"],
        "build": {**pin, **{k: first[k] for k in KEYS}},
    }
    return {**ctx, "native": swapped}


def apply(root: Path, ctx: dict[str, Any], path: str | None) -> dict[str, Any]:
    """The context with its host build replaced as declared (unchanged when None)."""
    if path is None:
        return ctx
    doc = declaration(root, path)
    old, new = doc["replaces"], doc["host"]
    if ctx["native"]["build"]["artifact_sha256"] != old["artifact_sha256"]:
        raise ValueError("The frozen host is not the one this declaration replaces")
    report = built(root, new["report"])
    if (
        report["report_id"] != new["report_id"]
        or report["builds"][0]["artifact_sha256"] != new["artifact_sha256"]
        or report["patches"] != new["patches"]
        or report["parent_report_id"] != old["report_id"]
    ):
        raise ValueError("The host build is not the declared one")
    return swap(root, ctx, report)


def identity(root: Path, path: str | None) -> dict[str, Any] | None:
    """What a progress record keeps about the host a run plays with."""
    if path is None:
        return None
    doc = declaration(root, path)
    return {"declaration": path, "label": doc["label"], **doc["host"]}


def played(result: dict[str, Any]) -> dict[str, Any]:
    """One hand-off check game: outcome, reward decisions and a play fingerprint.

    The fingerprint covers every decision's answer factors, behavior log-probability
    (6 places) and public facts, so two hosts that play a world identically agree.
    """
    steps = result.get("steps") or []
    rows = [
        [[action for _, action in s["factors"]], round(s["log_probability"], 6), s["facts"]]
        for s in steps
    ]
    kinds = Counter(str(s["facts"].get("kind")) for s in steps)
    return {
        **{k: result.get(k) for k in ("seed", "status", "maximum_floor", "decisions", "error")},
        "completed_acts": result.get("completed_acts"),
        "reward_decisions": {k: v for k, v in sorted(kinds.items()) if "reward" in k},
        "fingerprint": manifest_identifier({"steps": rows}) if rows else None,
    }


def handoff_verdict(hosts: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Counts the hand-off check is read by (see Trainer.handoff for the expectation)."""
    old = ("No native card reward selection is pending", "No exact reward alternative is pending")

    def failed(name: str) -> int:
        return sum(g["status"] == "failed" for g in hosts[name])

    def same(a: str, b: str) -> int:
        return sum(
            x["status"] != "failed" and x["fingerprint"] == y["fingerprint"]
            for x, y in zip(hosts[a], hosts[b], strict=True)
        )

    return {
        "games": len(hosts["v60"]),
        "v60_slow_old_card_reward_errors": sum(
            g["status"] == "failed" and any(e in str(g["error"]) for e in old)
            for g in hosts["v60-slow"]
        ),
        "failed": {name: failed(name) for name in hosts},
        "v61_plays_as_v60": same("v60", "v61"),
        "v61_slow_plays_as_v61": same("v61", "v61-slow"),
    }
