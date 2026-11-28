"""Privileged turn-by-turn lookahead in elite and boss fights (diagnostic only).

Version 1 (``native_lookahead_diagnostic_v1``) chose one sampling stream for a
whole fight; with best-of-8 it still survived only 1 of 10 bosses. Version 2
keeps that whole-fight search for normal fights. In elite and boss fights it
searches every player turn instead: N fresh native replays of the run so far
each play the current turn and the rest of the fight with their own sampling
stream. The main game commits only the current turn of the stream that
survived the fight with the most HP, then searches again at the next turn.

Every choice is still the frozen model's own sample over the full legal menu;
only the declared sampling stream changes. The search sees real future
outcomes, so it is privileged: never training labels, PPO experience or a
policy-strength claim, and outside the 128-CPU-second whole-run objective.
The main game is independently re-verified from its recorded schedule and
must reach exactly the state each chosen probe reached at the next turn or
fight end.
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
from spireshift.native_lookahead_diagnostic_v1 import HEAD_POLICY, STARTUP, fight_step
from spireshift.native_shared_transport import JsonLines
from spireshift.native_win4_plan import AnswerPolicy

SCHEMA = "native-privileged-turn-lookahead-diagnostic-v2"
CONTRACT = "privileged_best_of_n_turn_lookahead_elite_boss_diagnostic_v2"
TURN_TYPES = ("elite", "boss")
SENTINEL = 100_000


def combat_round(public: dict[str, Any]) -> int | None:
    interaction = public["context"]["interaction"]
    if interaction["kind"] != "combat_turn":
        return None
    value = interaction["content"]["context"].get("round")
    return value if type(value) is int else None


def enemy_hp(public: dict[str, Any]) -> int:
    """Visible enemy HP left, ignoring the native death-phase sentinel."""
    enemies = public["context"]["interaction"]["content"]["context"].get("enemies", [])
    return sum(e["hp"] for e in enemies if 0 < e["hp"] < SENTINEL)


def score(result: dict[str, Any]) -> tuple[int, int, int, int, int]:
    """Survive with the most HP; otherwise deal the most damage, then last longest."""
    if result["alive"]:
        return (1, result["hp"], 0, 0, -result["sample"])
    left = result["enemy_hp_left"]
    return (
        0,
        0,
        -(left if left is not None else SENTINEL),
        result["last_round"],
        -result["sample"],
    )


def key(fight: int, round_number: int | None) -> str:
    return f"f{fight:03d}" if round_number is None else f"f{fight:03d}r{round_number:02d}"


@dataclass
class Session:
    context: dict[str, Any]
    start: dict[str, Any]
    model: Any
    directory: Path
    samples: int
    parallel: int
    acts: tuple[int, ...] = (1, 2, 3)
    mode: str = "live"
    schedule: dict[str, str] = field(default_factory=dict)
    target: str | None = None
    continuation: str | None = None
    searches: list[dict[str, Any]] = field(default_factory=list)
    expected: dict[str, Any] | None = None
    verified_boundaries: int = 0
    probe_seconds: float = 0.0
    probe_native_cpu_seconds: float = 0.0
    calls: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)

    def factory(
        self, context: dict[str, Any], start: dict[str, Any], variant: str, model: Any
    ) -> TurnPolicy:
        if start["kind"] != "natural_training" or start["save_path"] is not None:
            raise ValueError("The lookahead diagnostic uses fresh normal starts only")
        self.calls += 1
        self.start = start
        if self.mode == "live" and self.calls == 2:
            self.mode = "replay"  # the episode's independent verification
        elif self.mode == "live" and self.calls > 2:
            raise ValueError("Unexpected extra policy construction")
        core = HEAD_POLICY(context, start, variant, model).core
        return TurnPolicy(core, self, start["seed"])

    def variant(self, point: str, sample: int) -> str:
        if sample == 0:
            return str(self.start["seed"])
        return f"{self.start['seed']}|lookahead-{point}-sample{sample:02d}"

    def boundary(self, policy: TurnPolicy, frame: dict[str, Any], fight_end: bool) -> None:
        """The main game must reach exactly the chosen probe's next boundary.

        A turn search ends at the next turn or the fight's end; a whole-fight
        search ends only at the fight's end.
        """
        expected = self.expected
        if self.mode != "live" or expected is None or not (fight_end or expected["turns"]):
            return
        self.expected = None
        if (
            manifest_identifier(frame["public_input"]) != expected["next_input_id"]
            or policy.decisions != expected["next_decisions"]
        ):
            raise ValueError("The main game did not reproduce its chosen probe; stop")
        self.verified_boundaries += 1

    def stream(self, policy: TurnPolicy, frame: dict[str, Any], new_fight: bool) -> str:
        fight, rnd = policy.fight, policy.round
        public = frame["public_input"]
        act = public["context"]["persistent"]["run"]["act"]
        kind = public["context"]["interaction"]["content"]["context"].get("encounter_type")
        turns = kind in TURN_TYPES
        for point in (key(fight, rnd), key(fight, None)):
            if point in self.schedule:
                return self.schedule[point]
        if self.mode == "probe":
            target_fight = int(str(self.target)[1:4])
            return str(self.continuation) if fight == target_fight else str(self.start["seed"])
        if self.mode != "live" or act not in self.acts or not (turns or new_fight):
            return str(self.start["seed"])
        point = key(fight, rnd if turns else None)
        best = self.search(point, frame, policy.decisions, turns)
        self.schedule[point] = best["stream"]
        self.expected = best if best["next_input_id"] else None
        return str(best["stream"])

    def search(
        self, point: str, frame: dict[str, Any], decisions: int, turns: bool
    ) -> dict[str, Any]:
        started = time.monotonic()
        public_id = manifest_identifier(frame["public_input"])
        jobs = [(point, k, self.variant(point, k), turns) for k in range(self.samples)]
        with ThreadPoolExecutor(max_workers=self.parallel) as pool:
            results = list(pool.map(lambda job: self.probe(*job), jobs))
        for result in results:
            if result["start_input_id"] != public_id or result["start_decisions"] != decisions:
                raise ValueError("A replayed prefix differs from the main game; stop")
        chosen: dict[str, Any] = max(results, key=score)
        best = {**chosen, "turns": turns}
        persistent = frame["public_input"]["context"]
        combat = persistent["interaction"]["content"]["context"]
        self.searches.append(
            {
                "point": point,
                "scope": "turn" if turns else "fight",
                "act": persistent["persistent"]["run"]["act"],
                "floor": persistent["persistent"]["run"]["floor"],
                "round": combat.get("round"),
                "encounter_type": combat.get("encounter_type"),
                "enemies": sorted({e["definition_id"] for e in combat.get("enemies", [])}),
                "hp_at_start": persistent["persistent"]["player"]["hp"],
                "decisions_before": decisions,
                "samples": [
                    {
                        k: r[k]
                        for k in ("sample", "alive", "hp", "enemy_hp_left", "last_round", "status")
                    }
                    for r in results
                ],
                "chosen_sample": best["sample"],
                "base_sample_alive": results[0]["alive"],
                "any_sample_alive": any(r["alive"] for r in results),
                "wall_seconds": round(time.monotonic() - started, 2),
            }
        )
        return best

    def probe(self, point: str, sample: int, stream: str, turns: bool) -> dict[str, Any]:
        """Replay the run so far, then play the rest of the fight with one stream."""
        started = time.monotonic()
        probe = Session(
            self.context,
            self.start,
            self.model,
            self.directory,
            self.samples,
            self.parallel,
            self.acts,
            mode="probe",
            schedule=dict(self.schedule),
            target=point,
            continuation=stream,
        )
        fight = int(point[1:4])
        start_round = int(point[5:]) if turns else None
        target = self.directory / "probes" / f"{point}-sample{sample:02d}"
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
        result: dict[str, Any] = {
            "sample": sample,
            "stream": stream,
            "next_input_id": None,
            "enemy_hp_left": None,
            "last_round": 0,
        }
        try:
            current = native.request("mount", seed=self.start["seed"], timeout=25)
            while True:
                frame = converter.project(current["snapshot"], current["reads"], None, boundary)
                public = frame["public_input"]
                started_point = "start_input_id" in result
                if frame["terminal"]:
                    result.update(alive=bool(frame.get("ending", {}).get("victory")))
                    result["status"] = "terminal"
                    break
                inside, _ = fight_step(public, chooser.in_fight, chooser.room)
                ended = chooser.fight == fight and not inside
                rnd = combat_round(public)
                if chooser.fight == fight and rnd is not None:
                    result["enemy_hp_left"] = enemy_hp(public)
                    result["last_round"] = rnd
                if (
                    started_point
                    and result["next_input_id"] is None
                    and (ended or (start_round is not None and rnd not in (None, start_round)))
                ):
                    result["next_input_id"] = manifest_identifier(public)
                    result["next_decisions"] = chooser.decisions
                if ended:
                    result.update(alive=True, status="fight_won")
                    break
                context = public["context"]["interaction"]["content"].get("context", {})
                if (
                    time.monotonic() > boundary
                    or chooser.decisions >= limits["maximum_decisions"]
                    or context.get("round", 0) > limits["maximum_rounds_per_fight"]
                ):
                    result.update(alive=False, status="capped")
                    break
                choice = chooser.choose(frame)
                if (
                    not started_point
                    and chooser.fight == fight
                    and (start_round is None or chooser.round == start_round)
                ):
                    result["start_input_id"] = manifest_identifier(public)
                    result["start_decisions"] = chooser.decisions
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
            result["native_cpu_seconds"] = current["usage"]["native_cpu_seconds"]
            shutdown = native.close()
            converter.close()
            if shutdown.get("clean_exit") is not True or shutdown.get("runtime_errors"):
                raise ValueError("A probe worker did not shut down cleanly; preserve it")
        finally:
            converter.stop()
            native.stop()
        if "start_input_id" not in result:
            raise ValueError("A probe ended before reaching its search point; preserve it")
        # A clean probe is fully determined by its declared schedule; keep its
        # summary and drop the bulky worker journal. Failed probes stay intact.
        shutil.rmtree(target)
        with self.lock:
            self.probe_seconds += time.monotonic() - started
            self.probe_native_cpu_seconds += result["native_cpu_seconds"]
        return result


class TurnPolicy(AnswerPolicy):
    """The frozen model, with a declared sampling stream per fight or turn."""

    def __init__(self, core: Any, session: Session, base: str) -> None:
        super().__init__(core)
        self.session, self.base = session, base
        self.fight = -1
        self.round: int | None = None
        self.in_fight = False
        self.room: tuple[int, int, str] | None = None

    def choose(self, frame: dict[str, Any]) -> dict[str, Any]:
        if not self.planning and self.core.pending is None:
            public = frame["public_input"]
            inside, here = fight_step(public, self.in_fight, self.room)
            rnd = combat_round(public)
            if inside and not self.in_fight:
                self.fight += 1
                self.round = rnd
                self.core.chooser.seed = self.session.stream(self, frame, True)
            elif inside and rnd is not None and rnd != self.round:
                self.session.boundary(self, frame, False)
                self.round = rnd
                self.core.chooser.seed = self.session.stream(self, frame, False)
            elif not inside and self.in_fight:
                self.session.boundary(self, frame, True)
                self.core.chooser.seed = self.base
                self.round = None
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
    acts: tuple[int, ...] = (1, 2, 3),
) -> dict[str, Any]:
    """One main game with turn lookahead in elite/boss fights, verified."""
    from unittest.mock import patch

    from spireshift import native_qualified_learning_verification_v2 as verification
    from spireshift.native_qualified_learning_worker_v3 import play as plain_play

    session = Session(ctx, {}, state.model, directory, samples, parallel, acts)
    started = time.monotonic()
    with (
        patch.object(native_a8_head_policy, "policy", session.factory),
        patch.object(verification, "policy", session.factory),
    ):
        result = plain_play(ctx, task, directory, state, deadline)
    if session.mode != "replay" or session.calls != 2:
        raise ValueError("The lookahead game was not independently re-verified")
    return {
        **result,
        "lookahead_contract": CONTRACT,
        "lookahead_samples": samples,
        "lookahead_acts": list(acts),
        "lookahead_schedule": dict(sorted(session.schedule.items())),
        "searches": session.searches,
        "main_reproduced_probe_boundaries": session.verified_boundaries,
        "probe_count": sum(len(s["samples"]) for s in session.searches),
        "probe_wall_seconds_summed": round(session.probe_seconds, 1),
        "probe_native_cpu_seconds": round(session.probe_native_cpu_seconds, 2),
        "main_wall_seconds": round(time.monotonic() - started, 1),
        "privileged": True,
        "training_labels": 0,
        "optimizer_updates": 0,
        "counts_against_whole_run_objective": False,
    }
