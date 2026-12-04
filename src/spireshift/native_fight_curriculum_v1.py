"""Full-fight elite/boss curriculum: PPO on copies from many complete fights.

Starts. The frozen round-64 raw-correction final plays ordinary, verified
normal-start games on declared fresh training worlds. Every elite and boss it
enters becomes a start, reached later by exact replay of that clean game with
the same frozen model and stream (each replay checks the identical public input
at the start). Failed, capped or uncertain games supply no starts.

Fights. From each sampled start a trainable copy plays the complete fight to
a win or death, many times with different declared sampling streams: 64
attempts per boss start and 16 per elite start by default. The copy owns
every choice over the full legal menu, with the effect-free cycle guard.

Credit. Each fight earns a declared fight training score: a win is worth 1
plus half the HP fraction kept. A loss is worth half the fraction of the
enemies' starting HP removed. A decision's advantage is its fight's score minus
the mean score of all attempts from the same start. PPO then updates the
copy's trainable actor correction (the frozen reference actor never learns).
The critic and its Adam weights stay fixed: value learning rate and value
coefficient are zero, so whole-run value estimates are not refit on fight
scores.

This is a privileged, training-only curriculum (it starts mid-run). Its
outcomes stay separate from normal-start evaluation. Held-out starts from
separate worlds and fresh normal-start full runs compare the final copy
with the frozen original. Final-test worlds, development panels and earlier
failed cells are never used. The original, source and final states with full
Adam stay immutable; only the copies learn.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import multiprocessing
import random
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, cast

from spireshift.core.manifest import manifest_identifier
from spireshift.engine_learning import identified
from spireshift.engine_native import _running_games, _shared_snapshot
from spireshift.engine_qualification import _sha_file
from spireshift.native_a8_boss_checks import SHARED_PROFILE
from spireshift.native_a8_head_policy import OwnedDecision
from spireshift.native_a8_head_policy import save as save_state
from spireshift.native_a8_head_training import gradient, step
from spireshift.native_a8_own_ppo import Decision, Factor
from spireshift.native_a8_tactical_session import frozen
from spireshift.native_combat_intent_model import CombatIntentState, using_intent_encoder
from spireshift.native_compact_training import PackedRow
from spireshift.native_cycle_guard_v2 import using_cycle_guard
from spireshift.native_lookahead_diagnostic_v1 import HEAD_POLICY, STARTUP, fight_step
from spireshift.native_normalization_inputs_v2 import context, load
from spireshift.native_normalized_actor_v1 import load as load_state
from spireshift.native_normalized_actor_v1 import using_correction_scoring
from spireshift.native_policy_updates import SETTINGS as BASE_SETTINGS
from spireshift.native_qualified_learning_worker_v1 import LearningWorker
from spireshift.native_qualified_learning_worker_v3 import play as plain_play
from spireshift.native_systematic_selectors_v2 import SelectorBridge
from spireshift.native_win4_game import write
from spireshift.native_win4_plan import AnswerPolicy

SCHEMA = "native-full-fight-curriculum-v1"
METHOD = "raw"
TYPES = ("elite", "boss")
SENTINEL = 100_000
SETTINGS: dict[str, Any] = {**BASE_SETTINGS, "value_learning_rate": 0.0, "value_coefficient": 0.0}
PROBE_WALL_SECONDS = 180
# A few isolated failures (e.g. a native end-turn timeout) are recorded and the
# run continues; more than this fraction of a batch stops it for inspection.
MAX_FAILED_FRACTION = 0.05
PLANS: dict[str, dict[str, Any]] = {
    # control-v1/v2 (worlds FCT001/002, FCH001, FCE001) are preserved. v3 uses
    # fresh worlds and two rounds so an interruption after round 1 tests resume.
    "control": {
        "area": "artifacts/native-fight-curriculum/control-v3",
        "players": [2],
        "train_worlds": ["SP1RESH1FTA8FCT003", "SP1RESH1FTA8FCT004"],
        "heldout_worlds": ["SP1RESH1FTA8FCH002"],
        "full_run_worlds": ["SP1RESH1FTA8FCE002"],
        "rounds": 2,
        "boss_starts_per_round": 1,
        "elite_starts_per_round": 1,
        "attempts": {"boss": 4, "elite": 4},
        "heldout_attempts": 2,
        "processes": 4,
        "deadline_seconds": None,
    },
    "panel": {
        "area": "artifacts/native-fight-curriculum/panel-v2",
        "players": [2, 3],
        # About 1 in 3 source games reaches its Act 1 boss, so 900 training worlds
        # give a few hundred distinct boss starts and many more elite starts.
        "train_worlds": [f"SP1RESH1FTA8FCT{i:04d}" for i in range(1001, 1901)],
        "heldout_worlds": [f"SP1RESH1FTA8FCH{i:03d}" for i in range(101, 197)],
        "full_run_worlds": [f"SP1RESH1FTA8FCE{i:03d}" for i in range(101, 229)],
        "rounds": 40,
        "boss_starts_per_round": 8,
        "elite_starts_per_round": 16,
        "attempts": {"boss": 64, "elite": 16},
        "heldout_attempts": 16,
        # Separate processes: threads in one process plateau at ~2.5 cores; 12
        # processes measured 1.2 s per fight vs 3.5 s with threads on 14 cores.
        "processes": 12,
        "deadline_seconds": None,
    },
    # Short boss-only test (owner-approved options 1+3): continue training the
    # finished panel-v2-p3 copy (full Adam) on boss starts only, with a 3x actor
    # learning rate. Reuses that run's verified starts; no new source games and
    # no full runs. Held-out bosses compare the starting copy with the final one
    # on new paired streams.
    # Pipeline check for the boss plan: one tiny round, one held-out try per boss.
    "boss-control": {
        "area": "artifacts/native-fight-curriculum/boss-control-v1",
        "players": [3],
        "continue_from": "artifacts/native-fight-curriculum/panel-v2-p{p}",
        "train_worlds": [],
        "heldout_worlds": [],
        "full_run_worlds": [],
        "rounds": 1,
        "boss_starts_per_round": 1,
        "elite_starts_per_round": 0,
        "attempts": {"boss": 4, "elite": 0},
        "heldout_attempts": 1,
        "heldout_types": ["boss"],
        "stream_label": "bosscontrol",
        "ppo": {"actor_learning_rate": 0.003},
        "processes": 12,
        "deadline_seconds": None,
    },
    "boss": {
        "area": "artifacts/native-fight-curriculum/boss-v1",
        "players": [3],
        "continue_from": "artifacts/native-fight-curriculum/panel-v2-p{p}",
        "train_worlds": [],
        "heldout_worlds": [],
        "full_run_worlds": [],
        "rounds": 24,
        "boss_starts_per_round": 16,
        "elite_starts_per_round": 0,
        "attempts": {"boss": 64, "elite": 0},
        "heldout_attempts": 32,
        "heldout_types": ["boss"],
        "stream_label": "boss",
        "ppo": {"actor_learning_rate": 0.003},
        "processes": 12,
        "deadline_seconds": None,
    },
}


def records(path: Path) -> Any:
    with gzip.open(path, "rt") as stream:
        for line in stream:
            yield json.loads(line)


def enemy_hp(public: dict[str, Any]) -> int:
    enemies = public["context"]["interaction"]["content"]["context"].get("enemies", [])
    return sum(e["hp"] for e in enemies if 0 < e["hp"] < SENTINEL)


def fight_score(result: dict[str, Any]) -> float:
    """Declared fight training score; never a victory probability."""
    if result["won"]:
        return float(1.0 + 0.5 * result["hp_end"] / max(1, result["max_hp"]))
    start = max(1, result["enemy_hp_start"])
    return float(0.5 * max(0.0, 1.0 - result["enemy_hp_left"] / start))


def fight_starts(directory: Path, seed: str) -> list[dict[str, Any]]:
    """Every elite and boss entry in a verified source game, by journal row."""
    found: list[dict[str, Any]] = []
    frame, index, inside, here = None, 0, False, None
    for row in records(directory / "shared-public.jsonl.gz"):
        if row["kind"] == "policy_input":
            frame = row["frame"]
        elif row["kind"] == "policy_choice" and frame is not None:
            public = frame["public_input"]
            now, here = fight_step(public, inside, here)
            if now and not inside:
                combat = public["context"]["interaction"]["content"]["context"]
                kind = combat.get("encounter_type")
                if kind in TYPES:
                    found.append(
                        {
                            "seed": seed,
                            "index": index,
                            "type": kind,
                            "public_input_id": row["choice"]["public_input_id"],
                            "act": public["context"]["persistent"]["run"]["act"],
                            "floor": public["context"]["persistent"]["run"]["floor"],
                            "hp": public["context"]["persistent"]["player"]["hp"],
                            "enemies": sorted({e["definition_id"] for e in combat["enemies"]}),
                        }
                    )
            inside = now
            index += 1
            frame = None
    return found


class FightPolicy(AnswerPolicy):
    """Replay with the frozen source model, then fight with the trainable copy."""

    def __init__(self, core: Any, start: dict[str, Any], copy: Any, stream: str) -> None:
        super().__init__(core)
        self.start, self.copy, self.stream = start, copy, stream
        self.rows = 0
        self.fighting = False
        self.factors: list[Factor] = []
        self.state: tuple[float, ...] | None = None
        self.logp = 0.0
        self.decisions_out: list[Decision] = []
        self.last: tuple[Factor, tuple[float, ...], float] | None = None

    def scored(self) -> Any:
        """The chooser trial that scored the latest choice.

        While a multi-card answer is being built, AnswerPolicy.pending is the
        planning policy itself (not its pending tuple), so read through it.
        """
        owner = self.trial if self.trial is not None else self.core
        pending = owner.pending
        if pending is None:
            raise ValueError("A fight choice has no scored trial")
        return pending[2]

    def choose(self, frame: dict[str, Any]) -> dict[str, Any]:
        if self.rows == self.start["index"]:
            if self.planning or self.core.pending is not None:
                raise ValueError("A fight start cannot fall inside an unfinished answer")
            if manifest_identifier(frame["public_input"]) != self.start["public_input_id"]:
                raise ValueError("The replayed prefix differs from the source game")
            # Same navigation memory; the copy owns every later choice.
            self.core.model = self.core.chooser.model = self.model = self.copy
            self.core.chooser.seed = self.stream
            self.fighting = True
        choice = super().choose(frame)
        self.rows += 1
        if self.fighting:
            if choice["model_id"] != self.copy.model_id:
                raise ValueError("A fight decision was not made by the trainable copy")
            rows, state, effective, forced = self.scored().last
            if (
                forced
                or effective["candidates"][choice["effective_action_index"]]
                != frame["public_input"]["candidates"][choice["action_index"]]
            ):
                raise ValueError("Fight experience requires the copy's exact sampled menu")
            packed = tuple(cast(dict[int, float], PackedRow(row)) for row in rows)
            self.last = (
                Factor(packed, choice["effective_action_index"]),
                tuple(state),
                float(choice["log_probability"]),
            )
        return choice

    def acknowledge(self, receipt: dict[str, Any]) -> None:
        super().acknowledge(receipt)
        if not self.fighting or self.last is None:
            return
        factor, state, logp = self.last
        self.last = None
        if not self.factors:
            self.state = state
        self.factors.append(factor)
        self.logp += logp
        if receipt["delivery_domain"] == "native":
            assert self.state is not None
            self.decisions_out.append(
                Decision(tuple(self.factors), self.state, self.logp, 0.0, 0.0)
            )
            self.factors, self.state, self.logp = [], None, 0.0


@dataclass
class Runner:
    ctx: dict[str, Any]
    source: Any
    out: Path

    def fight(self, start: dict[str, Any], copy: Any, stream: str, tag: str) -> dict[str, Any]:
        began = time.monotonic()
        seed = start["seed"]
        game = {"kind": "natural_training", "save_path": None, "seed": seed}
        core = HEAD_POLICY(self.ctx, game, "own_policy", self.source).core
        chooser = FightPolicy(core, start, copy, stream)
        target = self.out / "probes" / tag
        target.mkdir(parents=True)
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
        result: dict[str, Any] = {"stream": stream, "enemy_hp_start": None, "enemy_hp_left": 0}
        inside, here = False, None
        try:
            current = native.request("mount", seed=seed, timeout=25)
            while True:
                frame = converter.project(current["snapshot"], current["reads"], None, boundary)
                public = frame["public_input"]
                player = public["context"]["persistent"]["player"]
                if frame["terminal"]:
                    result.update(won=False, status="died", hp_end=0)
                    break
                now, here = fight_step(public, inside, here)
                if chooser.fighting and not now:
                    result.update(won=True, status="won", hp_end=player["hp"])
                    break
                inside = now
                if chooser.fighting or chooser.rows == start["index"]:
                    left = enemy_hp(public)
                    if result["enemy_hp_start"] is None:
                        result["enemy_hp_start"] = left
                    if public["context"]["interaction"]["kind"] == "combat_turn":
                        result["enemy_hp_left"] = left
                    result["max_hp"] = player["max_hp"]
                context = public["context"]["interaction"]["content"].get("context", {})
                if (
                    time.monotonic() > boundary
                    or chooser.decisions >= limits["maximum_decisions"]
                    or context.get("round", 0) > limits["maximum_rounds_per_fight"]
                ):
                    result.update(won=False, status="capped", hp_end=0)
                    break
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
            result["native_cpu_seconds"] = current["usage"]["native_cpu_seconds"]
            shutdown = native.close()
            converter.close()
            if shutdown.get("clean_exit") is not True or shutdown.get("runtime_errors"):
                raise ValueError("A fight worker did not shut down cleanly; preserve it")
        finally:
            converter.stop()
            native.stop()
        if not chooser.fighting or result["enemy_hp_start"] is None:
            raise ValueError("A fight ended before its start; preserve it")
        if chooser.planning or chooser.factors:
            raise ValueError("A fight ended inside an unfinished answer; preserve it")
        shutil.rmtree(target)  # determined by its declaration; failures stay intact
        result["score"] = fight_score(result)
        result["decisions"] = chooser.decisions_out
        result["seconds"] = time.monotonic() - began
        return result


# Worker processes. Each loads the frozen inputs once, binds the same
# correction-scoring, cycle-guard and intent-encoder contracts as the parent,
# and returns plain picklable results.
WORKER: dict[str, Any] = {}


def init_worker(root: str) -> None:
    path = Path(root)
    cfg = load(path)
    base = context(path, cfg)
    stack = ExitStack()
    for manager in (using_correction_scoring(), using_cycle_guard(), using_intent_encoder()):
        stack.enter_context(manager)
    WORKER.update(
        stack=stack,
        cfg=cfg,
        ctx={**base, "config": {"plan": cfg["game_limits"]}},
        states={},
    )


def worker_state(path: str) -> Any:
    states = WORKER["states"]
    if path not in states:
        states[path] = load_state(Path(path))[0]
    return states[path]


def pack(decision: Decision) -> tuple[Any, ...]:
    factors = tuple(
        (
            tuple(
                (bytes(cast(PackedRow, r).positions), bytes(cast(PackedRow, r).amounts))
                for r in f.rows
            ),
            f.action,
        )
        for f in decision.factors
    )
    return (factors, decision.state, decision.old_log_probability)


def unpack(packed: tuple[Any, ...]) -> Decision:
    factors, state, logp = packed
    rebuilt = []
    for rows, action in factors:
        restored = []
        for positions, amounts in rows:
            row = PackedRow.__new__(PackedRow)
            row.positions = memoryview(positions).cast("H")
            row.amounts = memoryview(amounts).cast("d")
            restored.append(cast(dict[int, float], row))
        rebuilt.append(Factor(tuple(restored), action))
    return Decision(tuple(rebuilt), tuple(state), logp, 0.0, 0.0)


def failed_fight(tag: str, stream: str, error: BaseException) -> dict[str, Any]:
    """A fight that raised (e.g. a native timeout): recorded, never fitted or replayed."""
    return {
        "stream": stream,
        "tag": tag,
        "status": "failed",
        "won": False,
        "score": None,
        "error": f"{type(error).__name__}: {error}",
        "decisions": [],
    }


def fight_job(job: tuple[str, str, dict[str, Any], str, str, str]) -> dict[str, Any]:
    out, source, start, copy, stream, tag = job
    runner = Runner(WORKER["ctx"], worker_state(source).model, Path(out))
    try:
        result = runner.fight(start, worker_state(copy).model, stream, tag)
    except Exception as error:  # noqa: BLE001 - one stuck fight must not end the run
        # Runner.fight stops its native worker and converter in `finally`, so the
        # next fight starts a fresh game process. Its probe directory is kept.
        failure = failed_fight(tag, stream, error)
        probe = Path(out) / "probes" / tag
        if probe.is_dir():
            (probe / "failure.json").write_text(json.dumps(failure, indent=1) + "\n")
        return failure
    result["decisions"] = [pack(d) for d in result["decisions"]]
    return result


def task(key: str, seed: str, i: int, p: int) -> dict[str, Any]:
    return {
        "key": key,
        "seed": seed,
        "seed_id": i,
        "player": p,
        "round": 1,
        "partition": "control",
        "arm": "shared",
    }


def game_job(job: tuple[str, str, str, int, int, bool]) -> dict[str, Any]:
    """One verified normal-start game; source games are compacted after start extraction.

    Each game writes result.json when it finishes (clean or failed). On resume a
    game with result.json is reused; a directory without one was interrupted and
    counts as failed. A world is never played twice.
    """
    target_name, state_path, seed, i, p, source = job
    target = Path(target_name)
    done = target / "result.json"
    if done.exists():
        return cast(dict[str, Any], json.loads(done.read_text()))
    if target.exists():
        return {
            "game": {"seed": seed, "outcome": "failed", "error": "interrupted; preserved"},
            "starts": [],
        }
    target.mkdir()
    try:
        result = plain_play(
            WORKER["ctx"], task(target.name, seed, i, p), target, worker_state(state_path), math.inf
        )
    except Exception as error:  # noqa: BLE001 - recorded in the denominator, kept on disk
        failed = {
            "game": {
                "seed": seed,
                "outcome": "failed",
                "error": f"{type(error).__name__}: {error}",
            },
            "starts": [],
        }
        done.write_text(json.dumps(failed) + "\n")
        return failed
    keys = ("outcome", "maximum_floor", "completed_acts", "bosses_reached", "bosses_cleared")
    summary = {"seed": seed, **{k: result.get(k) for k in keys}}
    if not source:
        done.write_text(json.dumps({"game": summary}) + "\n")
        return {"game": summary}
    starts = fight_starts(target, seed) if result["outcome"] in {"win", "loss"} else []
    # Keep the verified report, start and verification receipts. Each start is
    # reproduced later by exact replay and checked by its public input id.
    for bulky in ("shared-public.jsonl.gz", "worker"):
        item = target / bulky
        if item.is_dir():
            shutil.rmtree(item)
        elif item.exists():
            item.unlink()
    done.write_text(json.dumps({"game": summary, "starts": starts}) + "\n")
    return {"game": summary, "starts": starts}


def fit(
    state: Any,
    examples: list[OwnedDecision],
    seed: int,
    deadline: float,
    settings: dict[str, Any] | None = None,
) -> tuple[Any, dict[str, Any]]:
    ppo = SETTINGS if settings is None else settings
    advantages = [e.decision.advantage for e in examples]
    mean = math.fsum(advantages) / len(advantages)
    std = math.sqrt(math.fsum((a - mean) ** 2 for a in advantages) / len(advantages))
    work: dict[str, Any] = {"decisions": len(examples), "raw_advantage_std": std, "updates": 0}
    if std <= 1e-8:
        work["stop_reason"] = "no_centered_credit"
        return state, work
    prepared = [
        replace(e, decision=replace(e.decision, advantage=(e.decision.advantage - mean) / std))
        for e in examples
    ]
    size = int(ppo["minibatch_decisions"])
    epochs = int(ppo["epochs"])
    initial_kl = math.fsum(
        len(b) * gradient(state, b, ppo).kl / len(prepared)
        for o in range(0, len(prepared), size)
        if (b := prepared[o : o + size])
    )
    if abs(initial_kl) > 1e-6:
        raise ValueError("Recorded behavior probabilities do not reconstruct; stop")
    current, rng, indices = state, random.Random(seed), list(range(len(prepared)))
    work["stop_reason"] = "epoch_limit"
    for epoch in range(1, epochs + 1):
        rng.shuffle(indices)
        for offset in range(0, len(indices), size):
            if time.monotonic() >= deadline:
                raise TimeoutError("Preserve the unfinished fit at its deadline")
            batch = [prepared[i] for i in indices[offset : offset + size]]
            updated = step(current, gradient(current, batch, ppo), ppo)
            current = CombatIntentState(updated.model, updated.actor_adam, None, updated.value_adam)
            work["updates"] += 1
        kl = math.fsum(
            len(b) * gradient(current, b, ppo).kl / len(prepared)
            for o in range(0, len(prepared), size)
            if (b := prepared[o : o + size])
        )
        work.update(epochs=epoch, behavior_kl=kl)
        if kl > ppo["target_kl"]:
            work["stop_reason"] = "behavior_kl_limit"
            break
    if current.model.value_weights != state.model.value_weights:
        raise ValueError("The critic must stay fixed under fight scores")
    if current.model.actor.reference != state.model.actor.reference:
        raise ValueError("The frozen reference actor changed")
    return current, work


def summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for kind in TYPES:
        mine = [r for r in rows if r["type"] == kind]
        clean = [r for r in mine if r["status"] != "failed"]
        if mine:
            out[kind] = {
                "fights": len(mine),
                "won": sum(r["won"] for r in mine),
                # Mean over fights that finished; failed fights stay in "fights".
                "mean_score": round(math.fsum(r["score"] for r in clean) / len(clean), 4)
                if clean
                else None,
                "capped": sum(r["status"] == "capped" for r in mine),
                "failed": len(mine) - len(clean),
            }
    return out


def full_run_summary(games: list[dict[str, Any]]) -> dict[str, Any]:
    finished = [x for x in games if x["outcome"] != "failed"]
    return {
        "games": len(games),
        "wins": sum(x["outcome"] == "win" for x in games),
        "act1_clears": sum((x.get("completed_acts") or 0) >= 1 for x in games),
        "act2_clears": sum((x.get("completed_acts") or 0) >= 2 for x in games),
        "mean_floor": round(sum(x["maximum_floor"] for x in finished) / len(finished), 3)
        if finished
        else None,
        "capped": sum(x["outcome"] == "capped" for x in games),
        "failed": len(games) - len(finished),
        "games_detail": games,
    }


def start_key(s: dict[str, Any]) -> str:
    return f"{s['seed']}#{s['index']}"


def next_attempt(out: Path, name: str, legacy_prefix: str | None = None) -> int:
    """Number this attempt of a round or phase; earlier unfinished attempts stay recorded.

    A rerun never reuses an earlier attempt's sampling streams, so no failed or
    interrupted fight is ever replayed exactly.
    """
    folder = out / "attempts"
    folder.mkdir(exist_ok=True)
    earlier = sorted(folder.glob(f"{name}-attempt*.json"))
    if not earlier and legacy_prefix and any((out / "probes").glob(f"{legacy_prefix}*")):
        # Runs from before attempt records: preserved probes prove an interrupted attempt.
        (folder / f"{name}-attempt1.json").write_text(
            json.dumps({"status": "interrupted", "inferred_from": "preserved probes"}) + "\n"
        )
        earlier = [folder / f"{name}-attempt1.json"]
    for item in earlier:
        if json.loads(item.read_text())["status"] == "started":
            item.write_text(json.dumps({"status": "interrupted"}) + "\n")
    k = len(earlier) + 1
    (folder / f"{name}-attempt{k}.json").write_text(json.dumps({"status": "started"}) + "\n")
    return k


def finish_attempt(out: Path, name: str, k: int, **facts: Any) -> None:
    path = out / "attempts" / f"{name}-attempt{k}.json"
    path.write_text(json.dumps({"status": "completed", **facts}) + "\n")


def suffix(k: int) -> str:
    """Attempt 1 keeps the original stream names; reruns get new ones."""
    return "" if k == 1 else f"-try{k}"


def check_failures(results: list[dict[str, Any]], what: str) -> list[dict[str, Any]]:
    failed = [
        {k: r[k] for k in ("tag", "stream", "error")} for r in results if r["status"] == "failed"
    ]
    if len(failed) > MAX_FAILED_FRACTION * len(results):
        # Many failures point to a shared defect, not one stuck fight: stop to inspect.
        raise ValueError(f"{len(failed)}/{len(results)} {what} fights failed; preserved, stop")
    return failed


def run(root: Path, name: str, players: list[int] | None = None) -> dict[str, Any]:
    plan: dict[str, Any] = dict(PLANS[name])
    if players is not None:
        if not set(players) <= set(plan["players"]):
            raise ValueError("Choose declared players only")
        plan["players"] = players
        plan["area"] = f"{plan['area']}-p{'-'.join(map(str, players))}"
    settings = {**SETTINGS, **plan.get("ppo", {})}
    label = plan.get("stream_label", "fight")
    cfg = load(root)
    base = context(root, cfg)
    before = frozen(root, base)
    profile = _shared_snapshot(Path.home() / SHARED_PROFILE)
    out = root / plan["area"]
    if (out / "report.json").exists():
        return identified(out / "report.json")
    if _running_games():
        raise ValueError("Close STS2 and other native workers first")
    # Resume: an existing area continues after its last completed round. Any
    # other leftover state is preserved and refused.
    progress: dict[str, Any] = {"players": {}}
    if out.exists():
        if not (out / "progress.json").exists():
            raise ValueError("Preserve existing curriculum evidence: no progress record to resume")
        progress = json.loads((out / "progress.json").read_text())
        progress.setdefault("resumes", []).append(time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    out.mkdir(parents=True, exist_ok=True)
    # No whole-run time limit (owner choice); each fight keeps its own watchdog.
    deadline = math.inf

    def log(entry: dict[str, Any]) -> None:
        print(json.dumps(entry), flush=True)
        (out / "progress.json").write_text(json.dumps(progress, indent=1) + "\n")

    (out / "progress.json").write_text(json.dumps(progress, indent=1) + "\n")

    pool = ProcessPoolExecutor(
        plan["processes"],
        mp_context=multiprocessing.get_context("spawn"),
        initializer=init_worker,
        initargs=(str(root),),
    )
    try:
        with using_correction_scoring(), using_cycle_guard():
            for p in plan["players"]:
                path = root / cfg["workspace"] / "chunks" / f"fit-p{p}-{METHOD}-r064/shared.json"
                source = str(path)
                source_sha = _sha_file(path)
                original, original_id = load_state(path)
                mine: dict[str, Any] = progress["players"].get(str(p)) or {
                    "source_state_id": original_id,
                    "rounds": [],
                }
                if mine["source_state_id"] != original_id:
                    raise ValueError("The resumed area was trained from a different source state")
                if "full_runs" in mine:
                    continue  # this player finished before the interruption
                progress["players"][str(p)] = mine
                starts: dict[str, list[dict[str, Any]]] = {}
                init, init_path, init_sha = original, source, source_sha
                if plan.get("continue_from"):
                    # Continue the finished copy of an earlier run; that run and its
                    # files stay unchanged, and its verified starts are reused.
                    prev = root / plan["continue_from"].format(p=p)
                    earlier = identified(prev / "report.json")["players"][str(p)]
                    if earlier["source_state_id"] != original_id:
                        raise ValueError("The earlier run used a different source state")
                    last = earlier["rounds"][-1]
                    init_path = str(prev / f"p{p}-round{last['round']:02d}.json")
                    init, init_id = load_state(Path(init_path))
                    if init_id != last["state_id"]:
                        raise ValueError("The earlier final copy differs from its record")
                    init_sha = _sha_file(Path(init_path))
                    mine["continued_from"] = {
                        "area": plan["continue_from"].format(p=p),
                        "round": last["round"],
                        "state_id": init_id,
                    }
                    for part in ("train", "heldout"):
                        mine.setdefault(f"{part}_starts", earlier[f"{part}_starts"])
                        if not (out / f"p{p}-{part}-starts.json").exists():
                            shutil.copyfile(
                                prev / f"p{p}-{part}-starts.json", out / f"p{p}-{part}-starts.json"
                            )
                if all(f"{x}_starts" in mine for x in ("train", "heldout")):
                    for label in ("train", "heldout"):
                        starts[label] = json.loads((out / f"p{p}-{label}-starts.json").read_text())
                        counts = {k: sum(s["type"] == k for s in starts[label]) for k in TYPES}
                        if counts != mine[f"{label}_starts"]:
                            raise ValueError("Saved fight starts differ from the progress record")
                else:
                    for label in ("train", "heldout"):
                        jobs = [
                            (str(out / f"p{p}-{label}-source-{i:04d}"), source, seed, i, p, True)
                            for i, seed in enumerate(plan[f"{label}_worlds"], 1)
                        ]
                        found = list(pool.map(game_job, jobs))
                        starts[label] = [s for f in found for s in f["starts"]]
                        mine[f"{label}_source_games"] = [f["game"] for f in found]
                        mine[f"{label}_starts"] = {
                            k: sum(s["type"] == k for s in starts[label]) for k in TYPES
                        }
                        (out / f"p{p}-{label}-starts.json").write_text(
                            json.dumps(starts[label]) + "\n"
                        )
                    log({"player": p, **{f"{x}_starts": mine[f"{x}_starts"] for x in starts}})
                pools = {k: [s for s in starts["train"] if s["type"] == k] for k in TYPES}
                per_round = {
                    "boss": plan["boss_starts_per_round"],
                    "elite": plan["elite_starts_per_round"],
                }
                rng = random.Random(
                    f"fight-curriculum-{p}" if label == "fight" else f"fight-{label}-{p}"
                )
                current, current_path = init, init_path
                # Completed rounds: reload and check each saved copy and its full Adam.
                for i, entry in enumerate(mine["rounds"], 1):
                    if entry["round"] != i:
                        raise ValueError("Completed rounds are not contiguous")
                    current_path = str(out / f"p{p}-round{i:02d}.json")
                    current, sid = load_state(Path(current_path))
                    if sid != entry["state_id"]:
                        raise ValueError(f"Saved round {i} state differs from its record")
                done = len(mine["rounds"])
                if done:
                    print(json.dumps({"player": p, "resuming_after_round": done}), flush=True)
                for r in range(1, plan["rounds"] + 1):
                    # Sample every round, including completed ones, so the start
                    # sequence is identical to an uninterrupted run.
                    chosen = []
                    for kind in TYPES:
                        if pools[kind]:
                            chosen += rng.sample(
                                pools[kind], min(per_round[kind], len(pools[kind]))
                            )
                    if r <= done:
                        recorded = mine["rounds"][r - 1].get("starts")
                        if recorded and [x["start"] for x in recorded] != [
                            start_key(s) for s in chosen
                        ]:
                            raise ValueError(f"Round {r} start sampling does not reproduce")
                        continue
                    began = time.monotonic()
                    round_name = f"p{p}-r{r:02d}"
                    k = next_attempt(out, round_name, legacy_prefix=f"{round_name}-")
                    stale = out / f"p{p}-round{r:02d}.json"
                    if stale.exists():
                        # Saved by an attempt that stopped before recording it: keep it aside.
                        stale.rename(out / "attempts" / f"{round_name}-attempt{k - 1}-state.json")
                    jobs6 = [
                        (
                            str(out),
                            source,
                            s,
                            current_path,
                            f"{s['seed']}|{label}-r{r:02d}-a{a:03d}{suffix(k)}",
                            f"{round_name}-{s['seed'][-4:]}-{s['index']:04d}-a{a:03d}{suffix(k)}",
                        )
                        for s in chosen
                        for a in range(plan["attempts"][s["type"]])
                    ]
                    examples: list[OwnedDecision] = []
                    rows = []
                    per_start = []
                    results = list(pool.map(fight_job, jobs6))
                    failed = check_failures(results, f"round {r}")
                    for s in chosen:
                        group = [
                            res for res, job in zip(results, jobs6, strict=True) if job[2] is s
                        ]
                        clean = [g for g in group if g["status"] != "failed"]
                        for g in group:
                            rows.append(
                                {
                                    "type": s["type"],
                                    **{k2: g[k2] for k2 in ("won", "score", "status")},
                                }
                            )
                        per_start.append(
                            {
                                "start": start_key(s),
                                "type": s["type"],
                                "hp": s["hp"],
                                "enemies": s["enemies"],
                                "attempts": len(group),
                                "failed": len(group) - len(clean),
                                "won": sum(g["won"] for g in clean),
                            }
                        )
                        if not clean:
                            continue
                        # Group mean over finished fights only; failed fights add no credit.
                        mean = math.fsum(g["score"] for g in clean) / len(clean)
                        for g in clean:
                            examples.extend(
                                OwnedDecision(True, replace(unpack(d), advantage=g["score"] - mean))
                                for d in g["decisions"]
                            )
                    fight_seconds = math.fsum(g.get("seconds", 0.0) for g in results)
                    del results
                    current, work = fit(current, examples, 1000 * p + r, deadline, settings)
                    del examples
                    current_path = str(out / f"p{p}-round{r:02d}.json")
                    sid = save_state(Path(current_path), current)
                    entry = {
                        "player": p,
                        "round": r,
                        "attempt": k,
                        "state_id": sid,
                        "training": summary(rows),
                        "fit": work,
                        "round_wall_seconds": round(time.monotonic() - began, 1),
                        "fight_seconds_summed": round(fight_seconds, 1),
                        "failed_fights": failed,
                        "starts": per_start,
                    }
                    mine["rounds"].append(entry)
                    log({key: v for key, v in entry.items() if key != "starts"})
                    finish_attempt(out, round_name, k, state_id=sid)
                # Held-out starts: paired streams, frozen original vs final copy.
                if "heldout_fights" not in mine:
                    k = next_attempt(out, f"p{p}-heldout")
                    evaluation: dict[str, Any] = {"attempt": k, "failed_fights": []}
                    first = (
                        ("start", init_path) if plan.get("continue_from") else ("original", source)
                    )
                    types = plan.get("heldout_types", list(TYPES))
                    heldout = [s for s in starts["heldout"] if s["type"] in types]
                    stream = "heldout" if label == "fight" else f"{label}-heldout"
                    for arm, model_path in (first, ("final", current_path)):
                        jobs6 = [
                            (
                                str(out),
                                source,
                                s,
                                model_path,
                                f"{s['seed']}|{stream}-a{a:03d}{suffix(k)}",
                                f"p{p}-{arm}-{s['seed'][-3:]}-{s['index']:04d}-a{a:03d}{suffix(k)}",
                            )
                            for s in heldout
                            for a in range(plan["heldout_attempts"])
                        ]
                        results = list(pool.map(fight_job, jobs6))
                        evaluation["failed_fights"] += check_failures(results, f"held-out {arm}")
                        evaluation[arm] = summary(
                            [
                                {
                                    "type": job[2]["type"],
                                    **{key: v for key, v in res.items() if key != "decisions"},
                                }
                                for res, job in zip(results, jobs6, strict=True)
                            ]
                        )
                        # Per-start results, so the paired comparison can be tested by start.
                        evaluation[f"{arm}_by_start"] = {
                            start_key(s): [
                                {key: res[key] for key in ("stream", "status", "won", "score")}
                                for res, job in zip(results, jobs6, strict=True)
                                if job[2] is s
                            ]
                            for s in heldout
                        }
                        del results
                    mine["heldout_fights"] = evaluation
                    log(
                        {
                            "player": p,
                            "heldout_fights": {
                                key: v for key, v in evaluation.items() if "by_start" not in key
                            },
                        }
                    )
                    finish_attempt(out, f"p{p}-heldout", k)
                # Fresh normal-start full runs, frozen original vs final copy. Each
                # finished game is reused on resume; an interrupted one counts as
                # failed and its world is not played again.
                full = {}
                full_arms = (("original", source), ("final", current_path))
                for arm, model_path in full_arms if plan["full_run_worlds"] else ():
                    jobs = [
                        (str(out / f"p{p}-fullrun-{arm}-{i:04d}"), model_path, seed, i, p, False)
                        for i, seed in enumerate(plan["full_run_worlds"], 1)
                    ]
                    full[arm] = [f["game"] for f in pool.map(game_job, jobs)]
                mine["full_runs"] = {arm: full_run_summary(g) for arm, g in full.items()}
                mine["fight_seconds_summed"] = round(
                    math.fsum(e.get("fight_seconds_summed", 0.0) for e in mine["rounds"]), 1
                )
                mine["fight_seconds_rounds_counted"] = sum(
                    "fight_seconds_summed" in e for e in mine["rounds"]
                )
                log(
                    {
                        "player": p,
                        "full_runs": {
                            a: {key: v for key, v in s.items() if key != "games_detail"}
                            for a, s in mine["full_runs"].items()
                        },
                    }
                )
                if _sha_file(Path(init_path)) != init_sha:
                    raise ValueError("The earlier copy this run continued from changed")
                if _sha_file(path) != source_sha or load_state(path) != (original, original_id):
                    raise ValueError("A frozen source state or its full Adam changed")
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    if frozen(root, base) != before or _shared_snapshot(Path.home() / SHARED_PROFILE) != profile:
        raise ValueError("Frozen inputs or personal profile changed")
    return write(
        out / "report.json",
        {
            "schema_version": SCHEMA,
            "plan": name,
            "settings": {k: v for k, v in plan.items() if k != "area"},
            "ppo_settings": settings,
            "fight_score": "win: 1 + 0.5*hp_kept_fraction; loss: 0.5*enemy_hp_removed_fraction",
            "advantage": (
                "fight score minus the mean score of finished attempts from the same start;"
                " failed fights are recorded and excluded"
            ),
            "players": progress["players"],
            "privileged_training_curriculum": True,
            "normal_start_evaluation_separate": True,
            "promotion_allowed": False,
            "frozen_checks": before,
            "sources": {
                p: _sha_file(root / p)
                for p in (
                    "src/spireshift/native_fight_curriculum_v1.py",
                    "src/spireshift/native_lookahead_diagnostic_v1.py",
                    "src/spireshift/native_cycle_guard_v2.py",
                )
            },
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", choices=sorted(PLANS))
    parser.add_argument("--players", type=int, nargs="+")
    args = parser.parse_args()
    report = run(Path.cwd(), args.plan, args.players)
    print(json.dumps({k: v for k, v in report.items() if k not in {"players", "sources"}}))
