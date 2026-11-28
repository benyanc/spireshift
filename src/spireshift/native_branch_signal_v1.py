"""Paired branch advantages at between-fight decisions (measurement only).

For each declared fresh world the frozen model first plays one ordinary,
independently verified normal-start game. At its rest sites that offer
Smith, its card rewards and its affordable shop removals, fresh native
workers replay that exact game, deliver one fixed legal option at the
decision, and then let the same model play on with one of N shared sampling
streams until the end of Act 1 or death. Every option at a decision uses the
same N streams, so the outcome difference between options is a paired,
low-variance estimate of that decision's effect under the model's own play.

No rule chooses anything: the forced option enumerates the native legal
menu, and every later choice is the model's own sample. The outcomes are
privileged future information. They are a measurement here: never training
labels, PPO experience or a policy-strength claim, and outside the
128-CPU-second whole-run objective. Zero optimizer updates.
"""

from __future__ import annotations

import argparse
import gzip
import json
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from spireshift.core.manifest import manifest_identifier
from spireshift.engine_learning import identified
from spireshift.engine_native import _running_games, _shared_snapshot
from spireshift.engine_qualification import _sha_file
from spireshift.native_a8_boss_checks import SHARED_PROFILE
from spireshift.native_a8_tactical_session import frozen
from spireshift.native_combat_intent_model import using_intent_encoder
from spireshift.native_cycle_guard_v2 import using_cycle_guard
from spireshift.native_lookahead_diagnostic_v1 import HEAD_POLICY, STARTUP
from spireshift.native_normalization_inputs_v2 import context, load
from spireshift.native_normalized_actor_v1 import load as load_state
from spireshift.native_normalized_actor_v1 import using_correction_scoring
from spireshift.native_qualified_learning_worker_v1 import LearningWorker
from spireshift.native_qualified_learning_worker_v3 import play as plain_play
from spireshift.native_systematic_selectors_v2 import SelectorBridge
from spireshift.native_win4_game import write
from spireshift.native_win4_plan import AnswerPolicy

SCHEMA = "native-paired-branch-signal-v1"
METHOD = "raw"
PLANS: dict[str, dict[str, Any]] = {
    "control": {
        "area": "artifacts/native-branch-signal/control-v3",
        "worlds": ["SP1RESH1FTA8PBR003"],
        "players": [2],
        "streams": 2,
        "parallel": 4,
        "max_points_per_game": 3,
        "deadline_seconds": 280,
    },
    "panel": {
        "area": "artifacts/native-branch-signal/panel-v1",
        "worlds": [f"SP1RESH1FTA8PBR{i:03d}" for i in range(101, 107)],
        "players": [2, 3],
        "streams": 8,
        "parallel": 6,
        "max_points_per_game": 6,
        "deadline_seconds": 3 * 3600,
    },
}
PROBE_WALL_SECONDS = 120


def records(path: Path) -> Any:
    with gzip.open(path, "rt") as stream:
        for line in stream:
            yield json.loads(line)


def options(frame: dict[str, Any]) -> tuple[str, list[str]] | None:
    """The decision family and every legal option label it compares, or None."""
    public = frame["public_input"]
    labels = [c["label"] for c in public["candidates"]]
    family = frame["source_family"]
    if family == "rest_site" and "Smith" in labels and "Rest" in labels:
        return "rest_site", [label for label in labels if not label.startswith("Discard ")]
    if family == "card_reward_selection":
        return "card_reward", [label for label in labels if not label.startswith("Discard ")]
    if family == "shop_inventory":
        surface = public["context"]["interaction"]["content"]["surface"]
        removal = surface.get("card_removal") or {}
        close = [label for label in labels if label == "Close shop inventory"]
        remove = [label for label in labels if label.startswith("Choose a card to remove")]
        if removal.get("can_purchase") and remove and close:
            return "shop_removal", remove + close
    return None


def points(directory: Path, limit: int) -> list[dict[str, Any]]:
    """Decision points in a verified source game, in play order."""
    found: list[dict[str, Any]] = []
    frame = None
    index = 0
    for row in records(directory / "shared-public.jsonl.gz"):
        if row["kind"] == "policy_input":
            frame = row["frame"]
        elif row["kind"] == "policy_choice" and frame is not None:
            public = frame["public_input"]
            if public["context"]["persistent"]["run"]["act"] == 1:
                chosen = options(frame)
                if chosen is not None:
                    family, labels = chosen
                    picked = public["candidates"][row["choice"]["action_index"]]["label"]
                    # The model's own pick is always compared, even outside the family set.
                    labels = labels if picked in labels else [*labels, picked]
                    found.append(
                        {
                            "index": index,
                            "family": family,
                            "options": labels,
                            "default": picked,
                            "public_input_id": row["choice"]["public_input_id"],
                            "floor": public["context"]["persistent"]["run"]["floor"],
                            "hp": public["context"]["persistent"]["player"]["hp"],
                            "max_hp": public["context"]["persistent"]["player"]["max_hp"],
                        }
                    )
            index += 1
            frame = None
    # Rest sites and removals first (rare in play), then card rewards, in play order.
    ranked = sorted(found, key=lambda p: (p["family"] == "card_reward", p["index"]))[:limit]
    return sorted(ranked, key=lambda p: p["index"])


class BranchPolicy(AnswerPolicy):
    """The frozen model, with one native option delivered at one decision."""

    def __init__(self, core: Any, at: int, label: str, stream: str) -> None:
        super().__init__(core)
        self.at, self.label, self.stream = at, label, stream
        self.rows = 0

    def choose(self, frame: dict[str, Any]) -> dict[str, Any]:
        if self.rows == self.at + 1 and not self.planning and self.core.pending is None:
            self.core.chooser.seed = self.stream
        choice = super().choose(frame)
        if self.rows == self.at:
            labels = [c["label"] for c in frame["public_input"]["candidates"]]
            if labels.count(self.label) != 1:
                raise ValueError("The forced option is not uniquely on the replayed menu")
            index = labels.index(self.label)
            choice["action_index"] = index
            choice["bound_action_id"] = frame["actions"][index]["bound_action_id"]
            choice["branch_forced"] = True
        self.rows += 1
        return choice


class Probe:
    def __init__(self, ctx: dict[str, Any], model: Any, out: Path) -> None:
        self.ctx, self.model, self.out = ctx, model, out
        self.lock = threading.Lock()
        self.seconds = 0.0
        self.native_cpu = 0.0

    def run(self, seed: str, point: dict[str, Any], label: str, stream: int) -> dict[str, Any]:
        started = time.monotonic()
        start = {"kind": "natural_training", "save_path": None, "seed": seed}
        name = f"{seed[-3:]}-d{point['index']:04d}-o{point['options'].index(label)}-s{stream:02d}"
        variant = seed if stream == 0 else f"{seed}|branch-stream{stream:02d}"
        target = self.out / "probes" / name
        target.mkdir(parents=True)
        core = HEAD_POLICY(self.ctx, start, "own_policy", self.model).core
        chooser = BranchPolicy(core, point["index"], label, variant)
        root = self.ctx["qualification"].root
        limits = self.ctx["config"]["plan"]
        with STARTUP:
            native = LearningWorker(self.ctx, target / "worker")
            converter = SelectorBridge(
                root,
                [self.ctx["node"], str(root / "scripts/engine-shared-input-v16.mjs")],
                target / "converter.log",
            )
        boundary = time.monotonic() + PROBE_WALL_SECONDS
        result: dict[str, Any] = {"option": label, "stream": stream}
        try:
            current = native.request("mount", seed=seed, timeout=25)
            while True:
                frame = converter.project(current["snapshot"], current["reads"], None, boundary)
                public = frame["public_input"]
                run = public["context"]["persistent"]["run"]
                if frame["terminal"]:
                    result.update(status="died", act1_clear=False)
                    break
                if run["act"] >= 2:
                    result.update(status="act1_cleared", act1_clear=True)
                    break
                context = public["context"]["interaction"]["content"].get("context", {})
                if (
                    time.monotonic() > boundary
                    or chooser.decisions >= limits["maximum_decisions"]
                    or context.get("round", 0) > limits["maximum_rounds_per_fight"]
                ):
                    result.update(status="capped", act1_clear=False)
                    break
                if (
                    chooser.rows == point["index"]
                    and manifest_identifier(public) != point["public_input_id"]
                ):
                    raise ValueError("The replayed prefix differs from the source game")
                choice = chooser.choose(frame)
                binding = frame["actions"][choice["action_index"]]
                successor = native.request(
                    "step",
                    snapshot_id=current["snapshot"]["snapshot_id"],
                    action_index=binding["raw_index"],
                    timeout=20,
                )
                receipt = {
                    "binding_id": frame["binding_id"],
                    "delivery": "delivered",
                    "delivery_domain": successor["delivery_domain"],
                    "bound_action_id": binding["bound_action_id"],
                    "runtime_instance_id": frame["observation"]["runtime_instance_id"],
                    "before_snapshot_id": frame["observation"]["snapshot_id"],
                    "successor_snapshot_id": successor["snapshot"]["snapshot_id"],
                }
                chooser.acknowledge(receipt)
                converter.commit(choice, receipt, boundary)
                current = successor
            alive = result["status"] != "died"
            result["floor"] = run["floor"]
            result["hp"] = public["context"]["persistent"]["player"]["hp"] if alive else 0
            result["native_cpu_seconds"] = current["usage"]["native_cpu_seconds"]
            shutdown = native.close()
            converter.close()
            if shutdown.get("clean_exit") is not True or shutdown.get("runtime_errors"):
                raise ValueError("A probe worker did not shut down cleanly; preserve it")
        finally:
            converter.stop()
            native.stop()
        if chooser.rows <= point["index"]:
            raise ValueError("A probe ended before its branch point; preserve it")
        shutil.rmtree(target)  # determined by its declaration; failures stay intact
        with self.lock:
            self.seconds += time.monotonic() - started
            self.native_cpu += result["native_cpu_seconds"]
        return result


def outcome(result: dict[str, Any]) -> float:
    """Act 1 clear dominates; otherwise floor reached, then HP as a small tie-break."""
    return float((100.0 if result["act1_clear"] else 0.0) + result["floor"] + result["hp"] / 1000)


def summarize(
    point: dict[str, Any], rows: list[dict[str, Any]], streams: int, source: dict[str, Any]
) -> dict[str, Any]:
    by = {label: [r for r in rows if r["option"] == label] for label in point["options"]}
    table = {
        label: {
            "act1_clears": sum(r["act1_clear"] for r in values),
            "mean_floor": sum(r["floor"] for r in values) / streams,
            "mean_outcome": sum(outcome(r) for r in values) / streams,
        }
        for label, values in by.items()
    }
    default = point["default"]
    paired = {}
    for label, values in by.items():
        if label == default:
            continue
        base = {r["stream"]: outcome(r) for r in by[default]}
        diffs = [outcome(r) - base[r["stream"]] for r in values]
        paired[label] = {
            "better_streams": sum(d > 0 for d in diffs),
            "worse_streams": sum(d < 0 for d in diffs),
            "mean_difference": sum(diffs) / streams,
        }
    best = max(table, key=lambda label: table[label]["mean_outcome"])
    # Stream 0 of the model's own pick is the source game itself, continued.
    (own,) = [r for r in by[default] if r["stream"] == 0]
    cleared = (source.get("completed_acts") or 0) >= 1
    if own["act1_clear"] != cleared or (not cleared and own["floor"] != source["maximum_floor"]):
        raise ValueError("The unforced replay does not reproduce the source game")
    return {**point, "options_table": table, "paired_vs_default": paired, "best_option": best}


def run(root: Path, name: str) -> dict[str, Any]:
    plan = PLANS[name]
    cfg = load(root)
    base = context(root, cfg)
    ctx = {**base, "config": {"plan": cfg["game_limits"]}}
    before = frozen(root, base)
    profile = _shared_snapshot(Path.home() / SHARED_PROFILE)
    out = root / plan["area"]
    if (out / "report.json").exists():
        return identified(out / "report.json")
    if out.exists() or _running_games():
        raise ValueError("Preserve existing measurement evidence and close STS2/other workers")
    out.mkdir(parents=True)
    deadline = time.monotonic() + plan["deadline_seconds"]
    decisions: list[dict[str, Any]] = []
    sources = []
    with using_correction_scoring(), using_cycle_guard():
        for p in plan["players"]:
            path = root / cfg["workspace"] / "chunks" / f"fit-p{p}-{METHOD}-r064/shared.json"
            source_sha = _sha_file(path)
            state, identifier = load_state(path)
            probe = Probe(ctx, state.model, out)
            for i, seed in enumerate(plan["worlds"], 1):
                task = {
                    "key": f"{name}-{i:04d}-p{p}-source",
                    "seed": seed,
                    "seed_id": i,
                    "player": p,
                    "round": 1,
                    "partition": "control",
                    "arm": "shared",
                }
                target = out / task["key"]
                target.mkdir()
                result = plain_play(ctx, task, target, state, deadline)
                found = points(target, plan["max_points_per_game"])
                sources.append(
                    {
                        "player": p,
                        "seed": seed,
                        "outcome": result["outcome"],
                        "maximum_floor": result["maximum_floor"],
                        "points": len(found),
                    }
                )
                jobs = [
                    (point, label, s)
                    for point in found
                    for label in point["options"]
                    for s in range(plan["streams"])
                ]
                with using_intent_encoder(), ThreadPoolExecutor(plan["parallel"]) as pool:
                    rows = list(
                        pool.map(
                            probe.run,
                            [seed] * len(jobs),
                            [j[0] for j in jobs],
                            [j[1] for j in jobs],
                            [j[2] for j in jobs],
                        )
                    )
                for point in found:
                    mine = [
                        r
                        for r, job in zip(rows, jobs, strict=True)
                        if job[0]["index"] == point["index"]
                    ]
                    decisions.append(
                        {
                            "player": p,
                            "seed": seed,
                            "state_id": identifier,
                            **summarize(point, mine, plan["streams"], result),
                        }
                    )
                (out / "progress.json").write_text(json.dumps(decisions, indent=1) + "\n")
                print(json.dumps(sources[-1]), flush=True)
            if _sha_file(path) != source_sha or load_state(path) != (state, identifier):
                raise ValueError("A frozen final state or its full Adam changed")
            sources[-1]["probe_seconds_player_total"] = round(probe.seconds, 1)
    if frozen(root, base) != before or _shared_snapshot(Path.home() / SHARED_PROFILE) != profile:
        raise ValueError("Frozen inputs or personal profile changed")
    return write(
        out / "report.json",
        {
            "schema_version": SCHEMA,
            "plan": name,
            "settings": {k: v for k, v in plan.items() if k != "area"},
            "source_games": sources,
            "decisions": decisions,
            "privileged": True,
            "training_labels": 0,
            "optimizer_updates": 0,
            "counts_against_whole_run_objective": False,
            "frozen_checks": before,
            "sources": {
                p: _sha_file(root / p)
                for p in (
                    "src/spireshift/native_branch_signal_v1.py",
                    "src/spireshift/native_lookahead_diagnostic_v1.py",
                    "src/spireshift/native_cycle_guard_v2.py",
                )
            },
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", choices=sorted(PLANS))
    args = parser.parse_args()
    report = run(Path.cwd(), args.plan)
    print(json.dumps({k: v for k, v in report.items() if k not in {"decisions", "sources"}}))
