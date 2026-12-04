"""Privileged best-of-N fight lookahead on the frozen native engine (diagnostic only).

At the start of each searched fight, the player replays the exact run so far in
fresh native workers and plays the fight N times with the same frozen model,
each time with a different declared sampling stream. It then follows the stream
that survived the fight with the most HP. Searched fights are Act 1 by default.
Every other decision is the plain model, unchanged.

The search sees real future outcomes, so it is privileged. Its results answer
one question: are winning lines reachable through this interface with this
model's own action distribution? They are never training labels or PPO
experience, never a policy-strength claim, and never count against the
128-CPU-second whole-run objective. The probe compute is reported separately.

The main game is an ordinary native episode with exact independent
verification. The verifier replays the recorded sampling-stream schedule, so
every delivered choice and receipt is reconstructed from native observations.
"""

from __future__ import annotations

import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from spireshift import native_a8_head_policy, native_win4_game
from spireshift.core.manifest import manifest_identifier
from spireshift.native_shared_transport import JsonLines
from spireshift.native_turn_teacher_policy import room
from spireshift.native_win4_plan import AnswerPolicy

SCHEMA = "native-privileged-fight-lookahead-diagnostic-v1"
CONTRACT = "privileged_best_of_n_fight_lookahead_diagnostic_v1"
HEAD_POLICY = native_a8_head_policy.policy
# Worker construction temporarily patches module globals; never overlap it.
STARTUP = threading.Lock()


def fight_step(
    public: dict[str, Any], in_fight: bool, current: tuple[int, int, str] | None
) -> tuple[bool, tuple[int, int, str]]:
    """Whether this public decision belongs to a combat, using public facts only."""
    interaction = public["context"]["interaction"]
    here = room(public)
    kind = interaction["kind"]
    context = interaction.get("content", {}).get("context", {})
    inside = kind == "combat_turn" or (
        in_fight and here == current and context.get("kind") in {"combat", "selection"}
    )
    return inside, here


@dataclass
class Session:
    """One main game's search state, shared by its live and replay policies."""

    context: dict[str, Any]
    start: dict[str, Any]
    model: Any
    directory: Path
    samples: int
    parallel: int
    acts: tuple[int, ...] = (1,)
    max_searches: int = 10_000
    mode: str = "live"
    schedule: dict[int, str] = field(default_factory=dict)
    target: int | None = None
    searches: list[dict[str, Any]] = field(default_factory=list)
    probe_seconds: float = 0.0
    probe_native_cpu_seconds: float = 0.0
    calls: int = 0
    expected: dict[int, dict[str, Any]] = field(default_factory=dict)
    verified_fight_ends: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)

    def factory(
        self, context: dict[str, Any], start: dict[str, Any], variant: str, model: Any
    ) -> LookaheadPolicy:
        if start["kind"] != "natural_training" or start["save_path"] is not None:
            raise ValueError("The lookahead diagnostic uses fresh normal starts only")
        self.calls += 1
        self.start = start
        if self.mode == "live" and self.calls == 2:
            self.mode = "replay"  # the episode's independent verification
        elif self.mode == "live" and self.calls > 2:
            raise ValueError("Unexpected extra policy construction")
        # The exact bound head policy (cycle-guarded navigation, routed chooser).
        core = HEAD_POLICY(context, start, variant, model).core
        return LookaheadPolicy(core, self, start["seed"])

    def variant(self, fight: int, sample: int) -> str:
        if sample == 0:
            return str(self.start["seed"])
        return f"{self.start['seed']}|lookahead-fight{fight:03d}-sample{sample:02d}"

    def stream(self, policy: LookaheadPolicy, fight: int, frame: dict[str, Any]) -> str:
        if fight in self.schedule:
            return self.schedule[fight]
        act = frame["public_input"]["context"]["persistent"]["run"]["act"]
        if self.mode != "live" or act not in self.acts or len(self.searches) >= self.max_searches:
            return str(self.start["seed"])
        best = self.search(fight, frame, policy.decisions)
        self.schedule[fight] = best
        return best

    def fight_end(self, policy: LookaheadPolicy, fight: int, frame: dict[str, Any]) -> None:
        """The main game must reproduce the chosen sample's fight exactly."""
        best = self.expected.get(fight)
        if self.mode != "live" or best is None:
            return
        hp = frame["public_input"]["context"]["persistent"]["player"]["hp"]
        if (
            not best["alive"]
            or hp != best["hp"]
            or policy.decisions != best["fight_start_decisions"] + best["fight_decisions"]
        ):
            raise ValueError("The main game did not reproduce its chosen fight; stop")
        self.verified_fight_ends += 1

    def search(self, fight: int, frame: dict[str, Any], decisions: int) -> str:
        started = time.monotonic()
        public_id = manifest_identifier(frame["public_input"])
        jobs = [(fight, k, self.variant(fight, k)) for k in range(self.samples)]
        with ThreadPoolExecutor(max_workers=self.parallel) as pool:
            results = list(pool.map(lambda job: self.probe(*job), jobs))
        for result in results:
            if (
                result["fight_start_input_id"] != public_id
                or result["fight_start_decisions"] != decisions
            ):
                raise ValueError("A replayed prefix differs from the main game; stop")
        best = max(results, key=lambda r: (r["alive"], r["hp"], -r["sample"]))
        self.expected[fight] = best
        persistent = frame["public_input"]["context"]["persistent"]
        combat = frame["public_input"]["context"]["interaction"]["content"]["context"]
        self.searches.append(
            {
                "fight": fight,
                "act": persistent["run"]["act"],
                "floor": persistent["run"]["floor"],
                "encounter_type": combat.get("encounter_type"),
                "enemies": sorted({e["definition_id"] for e in combat.get("enemies", [])}),
                "hp_at_start": persistent["player"]["hp"],
                "decisions_before": decisions,
                "samples": [
                    {k: r[k] for k in ("sample", "alive", "hp", "fight_decisions", "status")}
                    for r in results
                ],
                "chosen_sample": best["sample"],
                "base_sample_alive": results[0]["alive"],
                "any_sample_alive": any(r["alive"] for r in results),
                "wall_seconds": round(time.monotonic() - started, 2),
            }
        )
        return str(best["stream"])

    def probe(self, fight: int, sample: int, stream: str) -> dict[str, Any]:
        """Replay the run so far, then play one fight with one sampling stream."""
        started = time.monotonic()
        probe = Session(
            self.context,
            self.start,
            self.model,
            self.directory,
            self.samples,
            self.parallel,
            self.acts,
            self.max_searches,
            mode="probe",
            schedule={**self.schedule, fight: stream},
            target=fight,
        )
        target = self.directory / "probes" / f"fight{fight:03d}-sample{sample:02d}"
        target.mkdir(parents=True)
        root = self.context["qualification"].root
        limits = self.context["config"]["plan"]
        chooser = probe.factory(self.context, self.start, "own_policy", self.model)
        with STARTUP:
            native = native_win4_game.worker(self.context, target / "worker")
            converter = JsonLines(
                root,
                [self.context["node"], str(root / "scripts/engine-shared-input-v16.mjs")],
                target / "converter.log",
            )
        boundary = time.monotonic() + limits["probe_wall_seconds"]
        result: dict[str, Any] = {"sample": sample, "stream": stream}
        try:
            current = native.request("mount", seed=self.start["seed"], timeout=25)
            while True:
                frame = converter.project(current["snapshot"], current["reads"], None, boundary)
                public = frame["public_input"]
                if frame["terminal"]:
                    victory = bool(frame.get("ending", {}).get("victory"))
                    result.update(alive=victory, status="terminal")
                    break
                inside, _ = fight_step(public, chooser.in_fight, chooser.room)
                if chooser.fight == fight and not inside:
                    result.update(alive=True, status="fight_won")
                    break
                rounds = public["context"]["interaction"]["content"].get("context", {})
                if (
                    time.monotonic() > boundary
                    or chooser.decisions >= limits["maximum_decisions"]
                    or rounds.get("round", 0) > limits["maximum_rounds_per_fight"]
                ):
                    result.update(alive=False, status="capped")
                    break
                choice = chooser.choose(frame)
                if chooser.fight == fight and "fight_start_input_id" not in result:
                    result["fight_start_input_id"] = manifest_identifier(public)
                    result["fight_start_decisions"] = chooser.decisions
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
            result["hp"] = public["context"]["persistent"]["player"]["hp"] if result["alive"] else 0
            result["fight_decisions"] = chooser.decisions - result.get("fight_start_decisions", 0)
            result["native_cpu_seconds"] = current["usage"]["native_cpu_seconds"]
            shutdown = native.close()
            converter.close()
            if shutdown.get("clean_exit") is not True or shutdown.get("runtime_errors"):
                raise ValueError("A probe worker did not shut down cleanly; preserve it")
        finally:
            converter.stop()
            native.stop()
        # A clean probe is fully determined by its declared schedule; keep its
        # summary and drop the bulky worker journal. Failed probes stay intact.
        shutil.rmtree(target)
        if "fight_start_input_id" not in result:
            raise ValueError("A probe ended before reaching its fight")
        with self.lock:
            self.probe_seconds += time.monotonic() - started
            self.probe_native_cpu_seconds += result["native_cpu_seconds"]
        return result


class LookaheadPolicy(AnswerPolicy):
    """The frozen model, with a declared sampling stream per searched fight."""

    def __init__(self, core: Any, session: Session, base: str) -> None:
        super().__init__(core)
        self.session, self.base = session, base
        self.fight = -1
        self.in_fight = False
        self.room: tuple[int, int, str] | None = None

    def choose(self, frame: dict[str, Any]) -> dict[str, Any]:
        if not self.planning and self.core.pending is None:
            inside, here = fight_step(frame["public_input"], self.in_fight, self.room)
            if inside and not self.in_fight:
                self.fight += 1
                self.core.chooser.seed = self.session.stream(self, self.fight, frame)
            elif not inside and self.in_fight:
                self.core.chooser.seed = self.base
                self.session.fight_end(self, self.fight, frame)
            self.in_fight, self.room = inside, here
        return super().choose(frame)


def play(
    ctx: dict[str, Any],
    task: dict[str, Any],
    directory: Path,
    state: Any,
    deadline: float,
    *,
    samples: int,
    parallel: int,
    acts: tuple[int, ...] = (1,),
    max_searches: int = 10_000,
) -> dict[str, Any]:
    """One main game with fight lookahead, verified and summarized."""
    from unittest.mock import patch

    from spireshift.native_qualified_learning_worker_v3 import play as plain_play

    session = Session(ctx, {}, state.model, directory, samples, parallel, acts, max_searches)
    started = time.monotonic()
    from spireshift import native_qualified_learning_verification_v2 as verification

    with (
        patch.object(native_a8_head_policy, "policy", session.factory),
        # The independent verifier binds the head policy by name at import.
        patch.object(verification, "policy", session.factory),
    ):
        result = plain_play(ctx, task, directory, state, deadline)
    alive_chosen = sum(1 for best in session.expected.values() if best["alive"])
    if session.mode != "replay" or session.calls != 2:
        raise ValueError("The lookahead game was not independently re-verified")
    if session.verified_fight_ends != alive_chosen:
        raise ValueError("A chosen surviving fight was not reproduced by the main game")
    return {
        **result,
        "lookahead_contract": CONTRACT,
        "lookahead_samples": samples,
        "lookahead_acts": list(acts),
        "lookahead_schedule": {str(k): v for k, v in sorted(session.schedule.items())},
        "searches": session.searches,
        "main_reproduced_chosen_fights": session.verified_fight_ends,
        "chosen_fights_survived": alive_chosen,
        "probe_count": sum(len(s["samples"]) for s in session.searches),
        "probe_wall_seconds_summed": round(session.probe_seconds, 1),
        "probe_native_cpu_seconds": round(session.probe_native_cpu_seconds, 2),
        "main_wall_seconds": round(time.monotonic() - started, 1),
        "privileged": True,
        "training_labels": 0,
        "optimizer_updates": 0,
        "counts_against_whole_run_objective": False,
    }
