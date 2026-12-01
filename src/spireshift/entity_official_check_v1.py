"""Entity player: headless simulator vs the real game, through Act 1 elites and bosses.

Backlog item 4 (docs/entity-official-check-v1.md). Diagnostic only: no optimizer update,
no training data, no promotion. The frozen entity player (main-v2 development EMA of
round 150) makes every choice in both hosts; no game action is chosen by rule.

Stages, each resumable and preserved on failure (never retried):

1. ``scan``: replay the sealed round-150 development panel headlessly (same weights,
   greedy, same worlds) and check every game reproduces its saved floor and outcome. The
   scan names each world's Act 1 boss and the fight that ended it.
2. ``select``: a declared rule picks boss wins, boss deaths and run-ending elites.
3. ``native``: record each chosen game headlessly, every input and choice, until the
   first Act 2 decision (wins: boss death, reward screen and act change included) or
   the ending (deaths).
4. ``official``: play the same seed in the real game (v0.111.0, headless, isolated
   profile) with the same player, comparing every input with the headless record. A
   different input is recorded and play continues; a different *choice* stops the case.

Run it only while no other game or training is running (scripts/check-entity-official-v1.sh).
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from spireshift.engine_qualification import _sha_file
from spireshift.entity_official_compare_v1 import (
    CheckedPolicy,
    StopRule,
    select_cases,
    summarize,
)

SCHEMA = "entity-official-check-v1"
PLAN: dict[str, Any] = {
    "area": "artifacts/entity-official-check/v1",
    "source_weights": "artifacts/entity-learning/main-v2/weights/ema-r0150.pt",
    "weights_sha256": "04f36ed98fab821503298b69c2759f6e3b3194056a1caea2edef62c8a39c1469",
    "model_id": "sha256:d0e9065d1bf9975e87efc6cd2145faaa8eaa151900e1768ab65335484de017cc",
    "panel": {"progress": "artifacts/entity-learning/main-v2/progress.json", "round": 150},
    "world_prefix": "SP1RESH1FTA8ED",
    "worlds": 128,
    "stream_label": "dev",
    "maximum_decisions": 3000,
    "scan_processes": 4,
    "rule": {
        "boss_wins_per_boss": 2,
        "boss_losses_per_boss": 1,
        "elite_encounters": 3,
        "maximum_cases": 14,
    },
    "native_wall_seconds": 1200,
    "official_wall_seconds": 1800,
    "official_cpu_seconds": 900,
}


def write(path: Path, value: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=1) + "\n")
    tmp.replace(path)


def seeds() -> list[str]:
    return [f"{PLAN['world_prefix']}{i:04d}" for i in range(1, PLAN["worlds"] + 1)]


def stream(seed: str) -> str:
    return f"{seed}|entity-{PLAN['stream_label']}"


class Check:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.area = root / PLAN["area"]
        self.weights = self.area / "weights-ema-r0150.pt"

    # ----- guards ---------------------------------------------------------------------
    def preflight(self) -> None:
        from spireshift.engine_native import _running_games

        if _running_games():
            raise ValueError("Close STS2 and stop any training run first (native workers seen)")
        self.area.mkdir(parents=True, exist_ok=True)
        if not self.weights.exists():
            source = self.root / PLAN["source_weights"]
            if _sha_file(source) != PLAN["weights_sha256"]:
                raise ValueError("The round-150 development weights changed or are missing")
            tmp = self.weights.with_suffix(".tmp")
            tmp.write_bytes(source.read_bytes())
            tmp.replace(self.weights)
        if _sha_file(self.weights) != PLAN["weights_sha256"]:
            raise ValueError("The copied weights differ from the declared file")

    def guards(self) -> tuple[Any, Any, Any]:
        from spireshift.entity_training import Trainer

        trainer = Trainer(self.root, "main-v2")
        self.trainer = trainer
        return trainer.guards()

    def recorded_panel(self) -> dict[str, dict[str, Any]]:
        progress = json.loads((self.root / PLAN["panel"]["progress"]).read_text())
        panel = next(d for d in progress["development"] if d["round"] == PLAN["panel"]["round"])
        if panel["model_id"] != PLAN["model_id"]:
            raise ValueError("The saved panel was played by different weights")
        return {g["seed"]: g for g in panel["games_detail"]}

    # ----- stage 1: headless scan -----------------------------------------------------
    def scan(self) -> dict[str, Any]:
        path = self.area / "scan.json"
        if path.exists():
            saved: dict[str, Any] = json.loads(path.read_text())
            return saved
        from spireshift.entity_game import episode, init_worker

        if (self.area / "probes").exists():
            raise ValueError("An earlier scan stopped part way; preserved, inspect it first")
        recorded = self.recorded_panel()
        jobs = [
            {
                "kind": "run",
                "seed": seed,
                "stream": stream(seed),
                "tag": f"scan-{i:04d}",
                "model_path": str(self.weights),
                "out": str(self.area),
                "greedy": True,
                "record": False,
                "maximum_decisions": PLAN["maximum_decisions"],
            }
            for i, seed in enumerate(seeds(), 1)
        ]
        began = time.monotonic()
        pool = ProcessPoolExecutor(
            PLAN["scan_processes"],
            mp_context=multiprocessing.get_context("spawn"),
            initializer=init_worker,
            initargs=(str(self.root),),
        )
        try:
            results = list(pool.map(episode, jobs))
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
        rows = []
        for result in results:
            saved_game = recorded[result["seed"]]
            same = (
                result["status"] == saved_game["status"]
                and result.get("maximum_floor") == saved_game["maximum_floor"]
                and result.get("completed_acts") == saved_game["completed_acts"]
                and result.get("model_id") == PLAN["model_id"]
            )
            rows.append(
                {
                    "seed": result["seed"],
                    "status": result["status"],
                    "maximum_floor": result.get("maximum_floor"),
                    "completed_acts": result.get("completed_acts"),
                    "fights": result.get("fights", []),
                    "error": result.get("error"),
                    "recorded": saved_game,
                    "reproduced": same,
                    "decisions": result.get("decisions"),
                }
            )
        report = {
            "schema_version": SCHEMA,
            "stage": "scan",
            "weights_sha256": PLAN["weights_sha256"],
            "games": len(rows),
            "reproduced": sum(r["reproduced"] for r in rows),
            "failed": sum(r["status"] == "failed" for r in rows),
            "act1_boss_wins": sum((r["completed_acts"] or 0) >= 1 for r in rows),
            "seconds": round(time.monotonic() - began, 1),
            "rows": rows,
            "optimizer_updates": 0,
            "training_data": False,
        }
        write(path, report)
        return report

    def cases(self, scan: dict[str, Any]) -> list[dict[str, Any]]:
        path = self.area / "cases.json"
        if path.exists():
            saved: list[dict[str, Any]] = json.loads(path.read_text())["cases"]
            return saved
        chosen = select_cases(scan["rows"], PLAN["rule"])
        write(path, {"rule": PLAN["rule"], "cases": chosen})
        return chosen

    # ----- stage 3: headless record ---------------------------------------------------
    def native(self, case: dict[str, Any], directory: Path) -> dict[str, Any]:
        from spireshift.entity_game import WORKER, load_player
        from spireshift.entity_policy import Core, EntityAnswer
        from spireshift.native_flow_live_v12 import append
        from spireshift.native_lookahead_diagnostic_v1 import STARTUP, fight_step
        from spireshift.native_qualified_learning_worker_v1 import LearningWorker
        from spireshift.native_systematic_selectors_v2 import SelectorBridge

        ctx, root = WORKER["ctx"], WORKER["root"]
        player = load_player(str(self.weights), True)
        answer = EntityAnswer(Core(player, stream(case["seed"]), None))
        directory.mkdir(parents=True)
        frames_path = directory / "frames.jsonl.gz"
        with STARTUP:
            native = LearningWorker(ctx, directory / "worker")
            converter = SelectorBridge(
                root,
                [ctx["node"], str(root / "scripts/engine-shared-input-v16.mjs")],
                directory / "converter.log",
            )
        boundary = time.monotonic() + PLAN["native_wall_seconds"]
        rule = StopRule()
        fights: list[dict[str, Any]] = []
        inside, here, fight = False, None, None
        choices, reason = 0, None
        try:
            current = native.request("mount", seed=case["seed"], timeout=25)
            while True:
                frame = converter.project(current["snapshot"], current["reads"], None, boundary)
                public = frame["public_input"]
                if frame["terminal"]:
                    if fight is not None and fight["won"] is None:
                        fight["won"] = False
                    reason = "ending"
                    append(frames_path, {"kind": "final_observation", "frame": frame})
                    break
                now, here = fight_step(public, inside, here)
                persistent = public["context"]["persistent"]
                if now and not inside:
                    context = public["context"]["interaction"]["content"]["context"]
                    fight = {
                        "type": context.get("encounter_type"),
                        "enemies": sorted({e["definition_id"] for e in context["enemies"]}),
                        "floor": persistent["run"]["floor"],
                        "won": None,
                    }
                    fights.append(fight)
                if fight is not None and fight["won"] is None and not now and inside:
                    fight["won"] = True
                    rule.note_fight_end(fight)
                inside = now
                if rule.stop(public):
                    reason = "first_act2_decision"
                    append(frames_path, {"kind": "final_observation", "frame": frame})
                    break
                if time.monotonic() > boundary or choices >= PLAN["maximum_decisions"]:
                    raise ValueError("Headless record capped before its stopping point")
                append(frames_path, {"kind": "policy_input", "frame": frame})
                choice = answer.choose(frame)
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
                answer.acknowledge(receipt)
                converter.commit(choice, receipt, boundary)
                append(frames_path, {"kind": "policy_choice", "choice": choice, "receipt": receipt})
                choices += 1
                current = successor
            shutdown = native.close()
            converter.close()
            if shutdown.get("clean_exit") is not True or shutdown.get("runtime_errors"):
                raise ValueError("The headless worker did not shut down cleanly")
        finally:
            converter.stop()
            native.stop()
        report = {
            "case": case,
            "status": "recorded",
            "stop": reason,
            "choices": choices,
            "fights": fights,
            "optimizer_updates": 0,
        }
        write(directory / "report.json", report)
        return report

    # ----- stage 4: real game ---------------------------------------------------------
    def official(self, case: dict[str, Any], native_dir: Path, directory: Path) -> dict[str, Any]:
        from spireshift.entity_game import WORKER, load_player
        from spireshift.entity_official_session_v1 import official_prefix
        from spireshift.entity_policy import Core, EntityAnswer
        from spireshift.native_flow_verification_v12 import records

        rows = list(records(native_dir / "frames.jsonl.gz"))
        frames = [r["frame"] for r in rows if r["kind"] in {"policy_input", "final_observation"}]
        choices = [r["choice"]["action_index"] for r in rows if r["kind"] == "policy_choice"]
        ctx = WORKER["ctx"]
        player = load_player(str(self.weights), True)
        policy = CheckedPolicy(
            EntityAnswer(Core(player, stream(case["seed"]), None)), frames, choices
        )
        context = {**ctx, "config": {"node": ctx["node"], "maximum_decisions": len(choices)}}
        deadline = time.monotonic() + PLAN["official_wall_seconds"]
        official = official_prefix(
            context, case, directory, policy, deadline, PLAN["official_cpu_seconds"]
        )
        summary = summarize(frames, policy.frames, policy.differences, policy.diverged)
        report = {
            "case": case,
            "status": "choice_diverged"
            if policy.diverged is not None
            else "compared"
            if official["status"] == "official_prefix_pass"
            else "blocked",
            "official_ended_early": policy.ended_early,
            "official_status": official["status"],
            "official_error": official.get("error"),
            "official_checks": official["checks"],
            "different_states": policy.different_states,
            "summary": summary,
            "optimizer_updates": 0,
            "training_data": False,
        }
        write(directory / "comparison.json", report)
        return report

    # ----- driver ---------------------------------------------------------------------
    def run(self, stage: str, limit: int | None) -> dict[str, Any]:
        self.preflight()
        before, profile, tools = self.guards()
        scan = self.scan()
        print(
            json.dumps({k: scan[k] for k in ("games", "reproduced", "failed", "act1_boss_wins")}),
            flush=True,
        )
        chosen = self.cases(scan)
        print(json.dumps({"cases": [c["key"] + " " + c["encounter"] for c in chosen]}), flush=True)
        if stage == "scan":
            self.trainer.check_guards(before, profile, tools)
            return {"stage": "scan", "cases": chosen}
        from spireshift.entity_game import init_worker

        init_worker(str(self.root))
        if stage == "official":
            from spireshift.entity_game import WORKER

            needed = {"qualification", "connector", "native", "working_app", "progress", "node"}
            missing = needed - set(WORKER["ctx"])
            if missing:
                raise ValueError(f"Frozen context lacks official-game inputs: {sorted(missing)}")
        results = []
        for case in chosen[:limit]:
            base = self.area / "cases" / case["key"]
            native_dir, official_dir = base / "native", base / "official"
            if (native_dir / "report.json").exists():
                native = json.loads((native_dir / "report.json").read_text())
            elif native_dir.exists():
                results.append({"case": case, "status": "earlier_attempt_preserved"})
                continue
            else:
                try:
                    native = self.native(case, native_dir)
                except (ValueError, KeyError, OSError, TimeoutError) as error:
                    write(base / "native-failure.json", {"case": case, "error": str(error)})
                    results.append({"case": case, "status": "native_failed", "error": str(error)})
                    continue
            if stage == "native":
                results.append({"case": case, "status": native["status"]})
                continue
            if (official_dir / "comparison.json").exists():
                result = json.loads((official_dir / "comparison.json").read_text())
            elif official_dir.exists():
                result = {"case": case, "status": "earlier_attempt_preserved"}
            else:
                result = self.official(case, native_dir, official_dir)
            results.append(result)
            print(json.dumps(brief(result)), flush=True)
        self.trainer.check_guards(before, profile, tools)
        report = {
            "schema_version": SCHEMA,
            "stage": stage,
            "cases": [brief(r) for r in results],
            "optimizer_updates": 0,
            "training_data": False,
            "promotion_allowed": False,
        }
        write(self.area / f"report-{stage}.json", report)
        return report


def brief(result: dict[str, Any]) -> dict[str, Any]:
    summary = result.get("summary") or {}
    return {
        "case": result["case"]["key"],
        "encounter": result["case"]["encounter"],
        "status": result["status"],
        "states": summary.get("native_states"),
        "matching_states": summary.get("matching_states"),
        "first_difference": summary.get("first_difference"),
        "choice_diverged_at": (summary.get("choice_diverged") or {}).get("index"),
        "complete_and_equal": summary.get("complete_and_equal"),
        "error": result.get("official_error") or result.get("error"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("scan", "native", "official"))
    parser.add_argument("--limit", type=int, help="only the first N chosen cases")
    args = parser.parse_args()
    report = Check(Path.cwd()).run(args.stage, args.limit)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
