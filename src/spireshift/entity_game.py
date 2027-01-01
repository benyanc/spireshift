"""Native episodes for the entity player: full runs and practice fights.

Full runs start from ordinary normal starts and run to the game's ending or a
declared cap. Practice fights reach an elite or boss start from a verified
training game by exact replay with the frozen source model (the same check of
the public input at the start as the fight curriculum), then the entity player
owns every choice until the fight ends. Replayed prefix choices are never
experience.

Each episode records, per native decision, the guarded public menus the player
scored (compressed), its choices, behavior log-probability and value, and
public progress facts. It also times the native step, the public projection,
the model and the rest, so throughput limits are measured, not guessed.
"""

from __future__ import annotations

import base64
import copy
import fcntl
import json
import math
import os
import shutil
import time
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any

import torch

from spireshift.core.manifest import manifest_identifier
from spireshift.entity_choice_fast import (
    CONVERTER_V2,
    POOLED,
    SPEEDUPS,
    SPEEDUPS_V4,
    UNSCORED_SINGLES,
    EntityConverterBridge,
    FastGuardV3,
    ScreenIds,
    fast_core,
    fast_pair_core,
    fast_replay_core,
    new_fast_guard,
)
from spireshift.entity_encoder import ENCODER_V3, pack_encoded
from spireshift.entity_map import MapMemory, without_memory
from spireshift.entity_model import EntityPolicy, ModelConfig
from spireshift.entity_policy import (
    Chooser,
    Core,
    EntityAnswer,
    HoldPairChooser,
    PairChooser,
    Player,
    ReplayChooser,
    Step,
    effective_digest,
    pack,
    pair_chooser,
    potion_answers,
    replay_core,
)
from spireshift.entity_pooled_game import PooledGame
from spireshift.entity_themes import deck_names
from spireshift.native_cycle_guard_v2 import CycleGuard, using_cycle_guard
from spireshift.native_cycle_guard_v3 import new_guard
from spireshift.native_win4_plan import AnswerPolicy

SCHEMA = "entity-native-episode-v1"
RUN_WALL_SECONDS = 3600
FIGHT_WALL_SECONDS = 300
# A practice fight from the player's own game first replays that game's recorded
# answers up to the fight (up to a few thousand menus for an Act 3 boss).
OWN_FIGHT_WALL_SECONDS = 900
PRACTICE = frozenset({"fight", "own_fight"})
# At most this many games start at once across all worker processes. Starting many
# at the same moment on a memory-tight Mac stalls them past the game's own 15 s
# start deadline; the gate only orders startups and never changes a game.
STARTUP_SLOTS = 3
# Scheduling priority only: a game's moves and results do not depend on it.
GAME_NICENESS = 10
WORKER: dict[str, Any] = {}


def init_worker(
    root: str,
    projection: str | None = None,
    host: str | None = None,
    test_host_report: str | None = None,
    game_build: str | None = None,
    adapter: str | None = None,
) -> None:
    """Load frozen inputs once per process and bind the same contracts as the parent.

    ``projection`` names a declared newer player projection (see entity_projection);
    ``host`` a declared newer game host build (see entity_host); None keeps the frozen
    one. ``test_host_report`` is only for the hand-off check: it plays a host build
    report directly, test-only builds included, and never with ``host``. ``game_build``
    a declared game build made from the host (see entity_game_build), applied after it.
    Any host other than host60 then loads the helper add-on re-pinned to it, from the
    declared re-pin ``adapter`` (entity_adapter's v1 declaration when None).
    """
    from spireshift import entity_adapter, entity_host
    from spireshift.entity_game_build import apply as apply_build
    from spireshift.entity_projection import apply
    from spireshift.native_combat_intent_model import using_intent_encoder
    from spireshift.native_normalization_inputs_v2 import context, load
    from spireshift.native_normalized_actor_v1 import using_correction_scoring

    torch.set_num_threads(1)
    # Game processes (this worker and the game and converter it starts, which inherit
    # it) run at lower CPU priority, so an overlapped learner is never starved by them.
    os.nice(GAME_NICENESS)
    path = Path(root)
    cfg = load(path)
    base = apply(path, context(path, cfg), projection)
    if test_host_report is not None:
        if host is not None:
            raise ValueError("Name a declared host or a test host report, not both")
        report = entity_host.built(path, test_host_report, allow_test=True)
        base = entity_host.swap(path, base, report)
    else:
        base = entity_host.apply(path, base, host)
    base = apply_build(path, base, game_build)
    # A newer host needs the helper add-on re-pinned to it (see entity_adapter).
    base = entity_adapter.apply(path, base, adapter or entity_adapter.DECLARATION)
    stack = ExitStack()
    for manager in (using_correction_scoring(), using_cycle_guard(), using_intent_encoder()):
        stack.enter_context(manager)
    WORKER.update(stack=stack, root=path, ctx={**base, "config": {"plan": cfg["game_limits"]}})
    # Practice-fight prefixes then replay on the input as the frozen setup showed it.
    WORKER["newer_inputs"] = projection is not None or game_build is not None
    WORKER.setdefault("players", {})
    WORKER.setdefault("sources", {})


def load_player(path: str, greedy: bool) -> Player:
    players: dict[tuple[str, bool], Player] = WORKER["players"]
    key = (path, greedy)
    if key not in players:
        players.clear()  # one live weight file per process at a time
        saved = torch.load(path, map_location="cpu", weights_only=False)
        module = EntityPolicy(ModelConfig(**saved["config"]))
        module.load_state_dict(saved["weights"])
        players[key] = Player(module, greedy)
        if players[key].model_id != saved["model_id"]:
            raise ValueError("Saved entity weights differ from their recorded identity")
    return players[key]


def quick_player(player: Player) -> Player:
    """The same weights behind the faster reading of each screen (game speedups v4)."""
    from spireshift.entity_reading_fast import QuickPlayer

    return QuickPlayer(player)


def load_source(path: str) -> Any:
    from spireshift.native_normalized_actor_v1 import load as load_state

    sources: dict[str, Any] = WORKER["sources"]
    if path not in sources:
        sources[path] = load_state(Path(path))[0].model
    return sources[path]


class BranchAnswer(EntityAnswer):
    """The entity player at a branch point. Its first decision is one of the pair's two
    answers, drawn from the policy without replacement (``PairChooser``; a plain chooser
    draws independently); every later draw comes from a stream both branches share
    (common random numbers). ``weight`` keeps the pair's credit weight."""

    def __init__(self, core: Core, common: str, situated: bool = False) -> None:
        super().__init__(core)
        self.common: str | None = common
        self.weight: float | None = None
        # main-v26: later draws keyed by the situation, not a running count.
        self.situated = situated

    def acknowledge(self, receipt: dict[str, Any]) -> None:
        super().acknowledge(receipt)
        if self.common is not None and self.steps:
            chooser = self.core.chooser
            assert isinstance(chooser, Chooser)
            if isinstance(chooser, PairChooser):
                self.weight = chooser.weight
            chooser.seed, chooser.draws = self.common, 0
            chooser.situated = self.situated
            self.common = None


def recorded_source(
    player: Player, job: dict[str, Any], ids: ScreenIds | None = None
) -> AnswerPolicy:
    """Replays the player's own recorded game (see ReplayChooser) up to the start.
    ``ids``: the game speedups' exact faster choice path (entity_choice_fast)."""
    recorded = [(str(d), int(a)) for d, a in job["start"]["recorded"]]
    if ids is not None:
        fast = new_fast_guard(job.get("cycle_guard", "v2"), ids)
        return AnswerPolicy(fast_replay_core(player, fast, recorded, ids))  # type: ignore[arg-type]
    guard = new_guard(job.get("cycle_guard", "v2"))
    return AnswerPolicy(replay_core(player, guard, recorded))  # type: ignore[arg-type]


class Switch:
    """Frozen source replay up to the start row, then the entity player."""

    def __init__(
        self,
        source: AnswerPolicy | None,
        start: dict[str, Any] | None,
        entity: Any,
        view: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    ):
        """``view`` maps each replayed frame to the input the source model was recorded
        with (see entity_frozen_view) when the game build or projection is newer."""
        self.source, self.start = source, start
        self.entity_factory = entity
        self.view = view
        self.player: EntityAnswer | None = None if source is not None else entity(None)
        self.rows = 0

    @property
    def active(self) -> EntityAnswer | AnswerPolicy:
        if self.player is not None:
            return self.player
        assert self.source is not None
        return self.source

    def choose(self, frame: dict[str, Any]) -> dict[str, Any]:
        if self.player is None:
            assert self.source is not None and self.start is not None
            replayed = frame if self.view is None else self.view(frame)
            if self.rows == self.start["index"]:
                if self.source.planning or self.source.core.pending is not None:
                    raise ValueError("A fight start cannot fall inside an unfinished answer")
                navigation = self.source.core.chooser.navigation
                if "lent" in self.start:
                    # main-v39: the fight has a human's deck, so no recorded screen exists
                    # for it; the map screen before it was checked as every replay is.
                    pass
                elif "effective_digest" in self.start:
                    # A start from the player's own recorded game: the guarded menu at the
                    # start must be the recorded one, after every recorded answer replayed.
                    chooser = self.source.core.chooser
                    if not isinstance(chooser, ReplayChooser) or chooser.position != len(
                        chooser.recorded
                    ):
                        raise ValueError("The recorded prefix was not replayed exactly")
                    effective = copy.deepcopy(navigation).view(replayed["public_input"])[0]
                    if effective_digest(pack(effective)) != self.start["effective_digest"]:
                        raise ValueError("The replayed prefix differs from the recorded game")
                elif manifest_identifier(replayed["public_input"]) != self.start["public_input_id"]:
                    raise ValueError("The replayed prefix differs from the source game")
                guard = copy.deepcopy(navigation) if isinstance(navigation, CycleGuard) else None
                self.player = self.entity_factory(guard)
            else:
                self.rows += 1
                return self.source.choose(replayed)
        self.rows += 1
        return self.active.choose(frame)

    def acknowledge(self, receipt: dict[str, Any]) -> None:
        self.active.acknowledge(receipt)


def branch_answer(
    player: Player, job: dict[str, Any], guard: CycleGuard, ids: ScreenIds | None = None
) -> BranchAnswer:
    """The player at a branch point: its side of the pair's two different answers."""
    if ids is not None and isinstance(guard, FastGuardV3):
        return BranchAnswer(
            fast_pair_core(player, job, guard, ids),
            job["common_stream"],
            bool(job.get("situated_draws")),
        )
    core = Core(player, job["stream"], guard)
    core.chooser = pair_chooser(player, job, guard)
    return BranchAnswer(core, job["common_stream"], bool(job.get("situated_draws")))


def packed_episode(job: dict[str, Any]) -> bytes:
    """``episode(job)``, compressed as a saved game is (``entity_round_games.pack``).

    Training rounds play through this: while one round's games return, the learner is
    still learning from the round before, and holding the returned games compressed
    (unpacked only when their round is learned from) keeps the two rounds' data from
    filling the Mac's memory together. Unpacking gives back exactly ``episode(job)``."""
    from spireshift.entity_round_games import pack

    return pack(episode(job))


def episode(job: dict[str, Any]) -> dict[str, Any]:
    """Play one declared episode in this worker; failures are returned, never retried."""
    from spireshift.entity_fight import fight_rule, hp_rule
    from spireshift.entity_frozen_view import frozen_frame
    from spireshift.entity_save_start import saving_worker
    from spireshift.native_lookahead_diagnostic_v1 import HEAD_POLICY, STARTUP
    from spireshift.native_qualified_learning_worker_v1 import LearningWorker
    from spireshift.native_systematic_selectors_v2 import SelectorBridge

    ctx, root = WORKER["ctx"], WORKER["root"]
    began = time.monotonic()
    seed, stream, kind = job["seed"], job["stream"], job["kind"]
    target = Path(job["out"]) / "probes" / job["tag"]
    timing = {"native": 0.0, "project": 0.0, "model": 0.0, "commit": 0.0}
    created = False
    gate = ExitStack()
    tracer = Tracer(job.get("trace") == "screens") if job.get("trace") else None
    try:
        fight_step = fight_rule(job.get("fight_rule"))  # main-v29: which choices are in a fight
        enemy_hp = hp_rule(job.get("enemy_hp_rule"))  # main-v30: a boss's later forms count
        player = load_player(job["model_path"], job.get("greedy", False))
        # Encoder v3 players (main-v12) also see the act map remembered from the map
        # screen (entity_map); older players see the screens as the game sends them.
        facts = bool(job.get("damage_facts"))
        if facts and (player.module.config.encoder != ENCODER_V3 or job["kind"] == "fight"):
            raise ValueError("Damage facts need encoder v3 and the player's own games")
        memory = MapMemory(facts) if player.module.config.encoder == ENCODER_V3 else None
        # Game speedups (entity_choice_fast, converter v18): exact faster bookkeeping.
        # main-v32: how often a training run tries any answer outside fights.
        explore_any = float(job.get("explore_any") or 0.0) if kind == "run" else 0.0
        # main-v33: the same at single menus, in place of ``explore_any`` there.
        explore_menus: dict[str, float] = (
            dict(job.get("explore_menus") or {}) if kind == "run" else {}
        )
        # main-v35: this training game's card theme (entity_themes); its forced card picks.
        theme = str(job.get("theme") or "") if kind == "run" else ""
        theme_rate = float(job["theme_rate"]) if theme else 0.0
        speedups = job.get("speedups")
        if speedups not in (None, SPEEDUPS, *UNSCORED_SINGLES):
            raise ValueError("Declare known game speedups")
        skip_single = speedups in UNSCORED_SINGLES
        # Speedup v3 (entity_pooled_game): this process's game program is kept for its next
        # game; v4 reads screens faster besides. Games that keep their whole record, or
        # start over in a second program, play on the v2 path.
        pooled = speedups in POOLED and not job.get("keep_record") and job.get("reroll") is None
        if skip_single and not pooled:
            # One game is too short to repay .NET's profiling of its hot code: about 15%
            # less processor time in the game host, the same results.
            os.environ.setdefault("DOTNET_TieredPGO", "0")
        if speedups == SPEEDUPS_V4:
            player = quick_player(player)
        ids = ScreenIds(job.get("verify_screen_ids", False)) if speedups else None

        def entity_bridge(log: Path) -> EntityConverterBridge:
            if not skip_single:
                return EntityConverterBridge(root, ctx["node"], log)
            # Games that keep their record keep the conversion's evidence digests too.
            evidence = "digest" if job.get("keep_record") else "none"
            return EntityConverterBridge(root, ctx["node"], log, CONVERTER_V2, evidence)

        def entity(guard: CycleGuard | None) -> EntityAnswer:
            # Runs start with the declared guard; a practice fight keeps the source's copy.
            if ids is not None and guard is None:
                guard = new_fast_guard(job.get("cycle_guard", "v2"), ids)
            if ids is not None and isinstance(guard, FastGuardV3):
                core = fast_core(player, stream, guard, ids)
                core.chooser.skip_single = skip_single
                return EntityAnswer(core)
            own = guard if guard is not None else new_guard(job.get("cycle_guard", "v2"))
            return EntityAnswer(Core(player, stream, own))

        if kind == "fight":
            game = {"kind": "natural_training", "save_path": None, "seed": seed}
            source = HEAD_POLICY(ctx, game, "own_policy", load_source(job["source_path"]))
            view: Callable[[dict[str, Any]], dict[str, Any]] | None = (
                frozen_frame if WORKER.get("newer_inputs") else None
            )
            if memory is not None:
                older = view
                view = (
                    without_memory
                    if older is None
                    else (lambda f, older=older: older(without_memory(f)))
                )
            policy = Switch(AnswerPolicy(source.core), job["start"], entity, view)
        elif kind == "own_fight":
            temperature = float(job.get("temperature") or 1.0)

            def practiced(guard: CycleGuard | None) -> EntityAnswer:
                # main-v20: repeated boss tries draw at a sampling temperature
                # (Chooser.temperature); their recorded probabilities say so.
                answer = entity(guard)
                chooser = answer.core.chooser
                assert isinstance(chooser, Chooser)
                chooser.temperature = temperature
                return answer

            policy = Switch(
                recorded_source(player, job, ids),
                job["start"],
                practiced if temperature != 1.0 else entity,
            )
        elif kind == "branch":

            def brancher(guard: CycleGuard | None) -> EntityAnswer:
                assert guard is not None
                answer = branch_answer(player, job, guard, ids)
                chooser = answer.core.chooser
                assert isinstance(chooser, Chooser)
                chooser.skip_single = skip_single
                return answer

            policy = Switch(recorded_source(player, job, ids), job["start"], brancher)
        elif kind == "run":
            explore = float(job.get("explore_removal") or 0.0)
            finish = bool(job.get("finish_removal"))
            finish_rate = float(job.get("finish_rate") or 0.0)

            def runner(guard: CycleGuard | None) -> EntityAnswer:
                # main-v19: a training run may draw the shop's card removal more often
                # (Chooser.explore_removal); its recorded probabilities say so. main-v25:
                # a removal it takes is finished (Chooser.finish_removal); main-v31: with
                # at least this probability (Chooser.finish_rate); main-v32: every answer
                # of a menu outside fights is tried now and then (Chooser.explore_any);
                # main-v33: more often at some menus (Chooser.explore_menus).
                answer = entity(guard)
                chooser = answer.core.chooser
                assert isinstance(chooser, Chooser)
                chooser.explore_removal = explore
                chooser.finish_removal = finish
                chooser.finish_rate = finish_rate
                chooser.explore_any = explore_any
                chooser.explore_menus = explore_menus
                chooser.theme, chooser.theme_rate = theme, theme_rate
                return answer

            explores = explore or finish or finish_rate or explore_any or explore_menus or theme
            policy = Switch(None, None, runner if explores else entity)
        else:
            raise ValueError("Declare a full run or a practice fight")
        # Save starts (entity_save_start): a side game loads its source game's room-entry
        # save and carries over the replay bookkeeping as it stood there.
        resume = job.get("resume")
        if job.get("lent") is not None:
            # main-v39: a practice fight with a human's deck exists only from the save: a
            # full replay would play the player's own deck under the human's name.
            from spireshift.entity_boss_decks import swapped

            if resume is None or "lent" not in job["start"]:
                raise ValueError("A fight with a lent deck starts from a room-entry save")
            lent = job["lent"]
            save = swapped(resume["save"], lent["arm"], lent["human"], lent["salt"])
            resume = {**resume, "save": save}
        carried: dict[str, Any] | None = None
        if resume is not None:
            from spireshift.entity_save_start import adopt_prefix, unpack_state

            if kind not in ("branch", "own_fight") or ids is None:
                raise ValueError("Only side games on the game speedups start from saves")
            carried = unpack_state(resume["state"], player, ids)
            if not 0 < resume["row"] <= job["start"]["index"]:
                raise ValueError("A save start lies after its side game's start")
            adopt_prefix(carried["source"], job["start"]["recorded"])
            policy.source = carried["source"]
            policy.rows = resume["row"]
            memory = carried["memory"]
        target.mkdir(parents=True)
        created = True
        limits = ctx["config"]["plan"]
        native: Any
        converter: Any
        held: PooledGame | None = None
        if not pooled or PooledGame.needs_start(Path(job["out"])):
            gate.enter_context(startup_slot(Path(job["out"]) / "startup-slots"))
        with STARTUP:
            if pooled:
                native = converter = held = PooledGame(ctx, Path(job["out"]), target / "worker")
            else:
                native = (
                    LearningWorker(ctx, target / "worker")
                    if resume is None and job.get("reroll") is None
                    else saving_worker(ctx, target / "worker")
                )
                converter = (
                    entity_bridge(target / "converter.log")
                    if speedups
                    else SelectorBridge(
                        root,
                        [ctx["node"], str(root / "scripts/engine-shared-input-v16.mjs")],
                        target / "converter.log",
                    )
                )
        wall = {"fight": FIGHT_WALL_SECONDS, "own_fight": OWN_FIGHT_WALL_SECONDS}.get(
            kind, RUN_WALL_SECONDS
        )
        boundary = time.monotonic() + wall
        result: dict[str, Any] = {"status": None, "won": False}
        fights: list[dict[str, Any]] = []
        rest_sites: dict[str, int] = {}
        choices: dict[str, int] = {}
        # main-v12: what a full run was offered and chose outside fights (reports only).
        choice_log: list[dict[str, Any]] | None = [] if job.get("choice_log") else None
        shown_deck: dict[str, Any] | None = None  # main-v35: the last screen outside fights
        after_smith = after_removal = False
        # main-v22 (reports only): the card a branch game upgraded after answering Smith
        # at its branch menu ("cancel" when it cancelled), for Smith-or-Rest pair reports.
        smith_at_branch = False
        smith_card: str | None = None
        smith_selected: str | None = None
        inside, here, fight = False, None, None
        final_public: dict[str, Any] | None = None
        # main-v13 potion pairs: where the next elite or boss fight after the branch menu
        # ended (that fight's type comes from its first menu, owned or replayed).
        scored_at = (job.get("branch") or {}).get("score")
        # main-v26: a pair declared with mark "boss" (map pairs) is scored only after its
        # next boss fight, so both sides are scored after the same fight.
        marks = ("boss",) if (job.get("branch") or {}).get("mark") == "boss" else ("elite", "boss")
        encounter: Any = None
        if carried is not None:
            inside, here, encounter = carried["inside"], carried["here"], carried["encounter"]
        checkpoint: dict[str, Any] | None = None
        # The predictor test (entity_predictor_test): from the first move on the map, this
        # replay meets luck of its own (measurement only; training games never do).
        reroll = job.get("reroll")
        try:
            t = time.monotonic()
            current = (
                native.request("mount", seed=seed, timeout=25)
                if resume is None
                else native.request("load", seed=seed, save_json=resume["save"], timeout=30)
            )
            timing["native"] += time.monotonic() - t
            gate.close()
            while True:
                t = time.monotonic()
                frame = converter.project(current["snapshot"], current["reads"], None, boundary)
                timing["project"] += time.monotonic() - t
                public = frame["public_input"]
                owned = policy.player is not None
                if kind == "own_fight" and not owned:
                    # The practiced fight's first menu is the one the player takes over, so
                    # it is recorded as the fight (the "fight" kind records the next fight
                    # it meets after taking over; kept unchanged for the earlier runs).
                    assert policy.start is not None
                    owned = policy.rows == policy.start["index"]
                if frame["terminal"]:
                    victory = (frame.get("ending") or {}).get("victory")
                    if type(victory) is not bool:
                        raise ValueError("Missing native ending evidence")
                    if kind == "run":
                        ending = native.request("ending", timeout=15)
                        if ending.get("native_ending_evidence_agrees") is not True:
                            raise ValueError("Native ending proof disagrees")
                    result.update(status="victory" if victory else "died", won=victory)
                    if fight is not None and fight["won"] is None:
                        # The game ended inside this fight (main-v14: a fight already won,
                        # before a death outside fights, stays won; a final win is a win).
                        fight["won"] = victory
                    break
                now, here = fight_step(public, inside, here)
                if memory is not None:
                    frame = memory.frame(frame, now)
                    public = frame["public_input"]
                if now and not inside:
                    context = public["context"]["interaction"]["content"].get("context") or {}
                    encounter = context.get("encounter_type")
                if now and not inside and owned:
                    context = public["context"]["interaction"]["content"]["context"]
                    fight = {
                        "type": context.get("encounter_type"),
                        "enemies": sorted({e["definition_id"] for e in context["enemies"]}),
                        "act": public["context"]["persistent"]["run"]["act"],
                        "floor": public["context"]["persistent"]["run"]["floor"],
                        "hp_start": public["context"]["persistent"]["player"]["hp"],
                        "enemy_hp_start": enemy_hp(public),
                        "enemy_hp_left": enemy_hp(public),
                        "won": None,
                        **deck_facts(public),
                    }
                    if choice_log is not None and fight["type"] == "boss":
                        fight.update(boss_deck(public))
                    fights.append(fight)
                if fight is not None and fight["won"] is None:
                    if now and public["context"]["interaction"]["kind"] == "combat_turn":
                        fight["enemy_hp_left"] = enemy_hp(public)
                        # main-v20 (reports only): potions held at the fight's latest turn.
                        fight["potions_end"] = potion_count(public)
                        # main-v21: the fight's latest combat round (a lost fight's turns
                        # survived break ties between equal enemy HP left; entity_ppo).
                        combat = public["context"]["interaction"]["content"].get("context")
                        fight["rounds"] = int((combat or {}).get("round") or 0)
                    if not now and inside:
                        player_now = public["context"]["persistent"]["player"]
                        fight.update(
                            won=True,
                            hp_end=player_now["hp"],
                            max_hp=player_now["max_hp"],
                            potions_end=potion_count(public),
                        )
                        if kind in PRACTICE:
                            final_public = public
                            result.update(status="fight_won", won=True)
                            inside = now
                            break
                        if (
                            kind == "branch"
                            and fight["type"] == "boss"
                            and job.get("branch_horizon", "boss") == "boss"
                        ):
                            # A branch is followed to the end of its next boss fight (main-v12
                            # declares "run": to the end of the game instead).
                            final_public = public
                            result.update(status="horizon")
                            inside = now
                            break
                if (
                    scored_at in ("elite_boss", "two_point")  # main-v21: "two_point" too
                    and checkpoint is None
                    and not now
                    and inside
                    and encounter in marks
                    and policy.player is not None
                ):
                    # The branch's next elite or boss fight just ended: its score is the
                    # rewards so far plus the critic's value of this menu (entity_ppo).
                    checkpoint = {"decisions": len(policy.player.steps), "public": pack(public)}
                    if job.get("branch_horizon") == "elite_boss":
                        final_public = public
                        result.update(status="horizon")
                        inside = now
                        break
                inside = now
                decisions = len(policy.player.steps) if policy.player is not None else 0
                rounds = (
                    public["context"]["interaction"]["content"].get("context", {}).get("round", 0)
                )
                if (
                    time.monotonic() > boundary
                    or decisions >= job.get("maximum_decisions", limits["maximum_decisions"])
                    or (now and rounds > limits["maximum_rounds_per_fight"])
                ):
                    final_public = public
                    result.update(status="capped", final_in_fight=now)
                    break
                t = time.monotonic()
                if (explore_any or explore_menus or theme) and policy.player is not None:
                    drawing = policy.player.core.chooser
                    assert isinstance(drawing, Chooser)
                    drawing.fighting = now
                choice = policy.choose(frame)
                timing["model"] += time.monotonic() - t
                if memory is not None:
                    memory.chosen(public, choice["action_index"])
                if policy.player is not None:
                    policy.player.facts.setdefault("in_fight", now)
                    if public["context"]["interaction"]["kind"] == "rest_site":
                        count_rest(rest_sites, public, choice["action_index"])
                        chosen = public["candidates"][choice["action_index"]].get("label")
                        after_smith = chosen == "Smith"
                        smith_at_branch = after_smith and kind == "branch" and decisions == 0
                    elif after_smith:
                        if smith_at_branch and smith_card is None:
                            smith_card, smith_selected = upgraded_card(
                                public, choice["action_index"], smith_selected
                            )
                        after_smith = count_upgrade(rest_sites, public, choice["action_index"])
                    if not now:
                        after_removal = count_choice(
                            choices, public, choice["action_index"], after_removal
                        )
                        if choice_log is not None:
                            log_choice(
                                choice_log,
                                public,
                                choice["action_index"],
                                str(policy.player.facts.get("theme") or ""),
                            )
                        if job.get("final_deck"):
                            shown_deck = public
                    if tracer is not None:
                        tracer.add(public, choice, now)
                binding = frame["actions"][choice["action_index"]]
                entered = None
                if reroll is not None and policy.player is not None:
                    from spireshift.entity_predictor_test import reroll_save

                    entered = reroll_save(native, public, choice["action_index"], reroll)
                t = time.monotonic()
                successor = native.request(
                    "step",
                    snapshot_id=current["snapshot"]["snapshot_id"],
                    action_index=binding["raw_index"],
                    timeout=20,
                )
                timing["native"] += time.monotonic() - t
                if tracer is not None and policy.player is not None:
                    tracer.delivered(successor["delivery_domain"])
                receipt = {
                    "binding_id": frame["binding_id"],
                    "delivery": "delivered",
                    "delivery_domain": successor["delivery_domain"],
                    "bound_action_id": binding["bound_action_id"],
                    "runtime_instance_id": frame["observation"]["runtime_instance_id"],
                    "before_snapshot_id": frame["observation"]["snapshot_id"],
                    "successor_snapshot_id": successor["snapshot"]["snapshot_id"],
                }
                t = time.monotonic()
                policy.acknowledge(receipt)
                converter.commit(choice, receipt, boundary)
                timing["commit"] += time.monotonic() - t
                current = successor
                if entered is not None:
                    # The same room, entered from the save with new luck, in a fresh game.
                    reroll = None
                    if native.close().get("clean_exit") is not True:
                        raise ValueError("A native worker did not shut down cleanly")
                    converter.close()
                    assert ids is not None
                    ids.clear()
                    with startup_slot(Path(job["out"]) / "startup-slots"), STARTUP:
                        native = saving_worker(ctx, target / "worker-rerolled")
                        converter = entity_bridge(target / "converter-rerolled.log")
                    current = native.request("load", seed=seed, save_json=entered, timeout=30)
            if held is not None:
                result["native_cpu_seconds"] = held.finish()
            else:
                result["native_cpu_seconds"] = current["usage"]["native_cpu_seconds"]
                shutdown = native.close()
                converter.close()
                if shutdown.get("clean_exit") is not True or shutdown.get("runtime_errors"):
                    raise ValueError("A native worker did not shut down cleanly; preserve it")
        finally:
            converter.stop()
            native.stop()
        answer = policy.player
        if answer is None:
            raise ValueError("The episode ended before the entity player's start")
        if answer.unfinished and result["status"] != "capped":
            raise ValueError("An episode ended inside an unfinished answer")
        kept = None
        if job.get("keep_record"):
            # main-v12: a few games a round keep their whole record (journals, receipts)
            # for fight logs, wins and losses alike. Nothing reads it back.
            kept = str(target)
        else:
            shutil.rmtree(target)  # determined by its declaration; failures stay on disk
        steps = answer.steps
        # main-v25: a pair side's follow-through and a three-way pair's card pick.
        paired = pair_report(answer, steps) if kind == "branch" else {}
        keep = (paired.get("pick") or {}).get("step")
        return {
            "schema_version": SCHEMA,
            "tag": job["tag"],
            "kind": kind,
            "seed": seed,
            "stream": stream,
            "model_id": player.model_id,
            "start": None if kind == "run" else start_key(job["start"]),
            **({"temperature": job["temperature"]} if job.get("temperature") else {}),
            **result,
            "fights": fights,
            "rest_sites": rest_sites,
            "choices": finished_choices(choices),
            **({} if job.get("greedy") else policy_shares(answer)),
            **({} if choice_log is None else {"choice_log": choice_log}),
            **({"theme": theme} if theme else {}),
            **({} if shown_deck is None else {"final_deck": deck_names(shown_deck)}),
            **(
                {"branch": {**job["branch"], "weight": getattr(answer, "weight", None)}}
                if "branch" in job
                else {}
            ),
            **(hold_report(answer) if (job.get("branch") or {}).get("hold") else {}),
            "decisions": len(steps),
            "steps": recorded_steps(steps, job.get("record", True), keep),
            **paired,
            "final_public": None if final_public is None else pack(final_public),
            "maximum_floor": max([s.facts["floor"] for s in steps], default=None),
            "completed_acts": completed_acts(fights),
            "seconds": time.monotonic() - began,
            "timing": timing,
            "prefix_decisions": policy.rows - sum(len(s.factors) for s in steps),
            "cycle_guard": job.get("cycle_guard", "v2"),
            **({} if not speedups else {"speedups": speedups}),
            **({} if kept is None else {"record": kept}),
            **({} if checkpoint is None else {"checkpoint": checkpoint}),
            **({} if smith_card is None else {"smith_card": smith_card}),
            **({} if tracer is None else {"trace": tracer.rows}),
        }
    except Exception as error:  # noqa: BLE001 - one stuck episode must not end the run
        failure = {
            "schema_version": SCHEMA,
            "tag": job["tag"],
            "kind": kind,
            "seed": seed,
            "stream": stream,
            "status": "failed",
            "won": False,
            "error": f"{type(error).__name__}: {error}",
            "steps": [],
            "seconds": time.monotonic() - began,
            "timing": timing,
        }
        if tracer is not None and tracer.rows:
            failure["trace"] = tracer.rows
        if created:  # never write into a folder this episode did not create
            (target / "failure.json").write_text(json.dumps(failure, indent=1) + "\n")
        return failure
    finally:
        gate.close()


TRACED_FRAMES = 64  # full rest-site and selection menus kept per traced game
SCREEN_FRAMES = 400  # every screen (fights too) kept per game by a screen check


class Tracer:
    """Compact per-choice record of a diagnostic game (reports only; never experience).

    Each row: floor, menu kind, the full candidate list outside fights, the choice,
    the public and effective input ids and how many actions the cycle guard withheld.
    When a non-fight menu of the same kind comes back on the same floor with a
    different public input, the row lists which public fields changed, which shows
    why the guard could or could not prove a round trip. The first rest-site and
    card-selection menus are also kept whole (compressed), as evidence for a fix.
    """

    def __init__(self, every_screen: bool = False) -> None:
        self.rows: list[dict[str, Any]] = []
        self.last: dict[tuple[Any, str], dict[str, Any]] = {}
        self.kept = 0
        # A screen check keeps every screen whole, fights included (reports only).
        self.every_screen = every_screen

    def add(self, public: dict[str, Any], choice: dict[str, Any], in_fight: bool) -> None:
        interaction = public["context"]["interaction"]
        floor = public["context"]["persistent"]["run"]["floor"]
        row: dict[str, Any] = {
            "floor": floor,
            "kind": interaction["kind"],
            "in_fight": in_fight,
            "public_input_id": choice.get("public_input_id"),
            "effective_input_id": choice.get("effective_input_id"),
            "withheld": choice.get("withheld_effect_free_actions"),
            "action_index": choice["action_index"],
        }
        if self.every_screen and self.kept < SCREEN_FRAMES:
            row["public"] = base64.b64encode(pack(public)).decode()
            self.kept += 1
        if not in_fight:
            row["candidates"] = [[c.get("verb"), c.get("label")] for c in public["candidates"]]
            plan = choice.get("answer_plan")
            if plan is not None:
                row["answer_factor"] = plan["factor_index"]
            key = (floor, interaction["kind"])
            earlier = self.last.get(key)
            if earlier is not None and manifest_identifier(earlier) != row["public_input_id"]:
                row["changed_since_last_visit"] = changed_paths(earlier, public)
            self.last[key] = public
            kind = interaction["kind"]
            if (
                not self.every_screen
                and self.kept < TRACED_FRAMES
                and (kind == "rest_site" or "selection" in kind)
            ):
                row["public"] = base64.b64encode(pack(public)).decode()
                self.kept += 1
        self.rows.append(row)

    def delivered(self, domain: str) -> None:
        self.rows[-1]["delivery"] = domain


def changed_paths(a: Any, b: Any, path: str = "", limit: int = 24) -> list[str]:
    """Paths of the leaves that differ between two public inputs (at most ``limit``)."""
    out: list[str] = []

    def walk(x: Any, y: Any, where: str) -> None:
        if len(out) >= limit or x == y:
            return
        if isinstance(x, dict) and isinstance(y, dict):
            for k in sorted(set(x) | set(y)):
                walk(x.get(k), y.get(k), f"{where}/{k}")
        elif isinstance(x, list) and isinstance(y, list) and len(x) == len(y):
            for i, (u, v) in enumerate(zip(x, y, strict=True)):
                walk(u, v, f"{where}/{i}")
        else:
            out.append(where or "/")

    walk(a, b, path)
    return out


def potion_count(public: dict[str, Any]) -> int:
    """Potions the player holds in this public state (reports only)."""
    return len(public["context"]["persistent"]["player"].get("potions", []))


def deck_facts(public: dict[str, Any]) -> dict[str, Any]:
    """Public deck, relic and potion counts when a fight begins (for reports only)."""
    player = public["context"]["persistent"]["player"]
    reads = public["context"].get("reads", [])
    deck = next((r["content"] for r in reads if r.get("kind") == "run_deck"), None)
    out: dict[str, Any] = {
        "max_hp_start": player["max_hp"],
        "relics": len(player.get("relics", [])),
        "potions": len(player.get("potions", [])),
    }
    if deck is not None:
        cards = deck.get("cards", [])
        out.update(
            deck_size=len(cards),
            upgraded=sum(bool(c.get("is_upgraded")) for c in cards),
            basic=sum(c.get("rarity") == "Basic" for c in cards),
            curses=sum(c.get("type") in {"Curse", "Status"} for c in cards),
        )
    return out


# Menus outside fights whose offers and answer a full run's choice log keeps (main-v12).
LOGGED_KINDS = frozenset(
    {
        "card_reward_selection",
        "card_selection",
        "native_generated_card_choice",
        "relic_choice",
        "event_option",
        "rest_site",
        "shop_inventory",
        "reward_claim",
        "treasure_room",
    }
)


def card_name(card: dict[str, Any]) -> str:
    name = str(card.get("name") or card.get("definition_id") or "?")
    return f"{name}+" if card.get("is_upgraded") and not name.endswith("+") else name


def boss_deck(public: dict[str, Any]) -> dict[str, Any]:
    """The public deck and relics when a boss fight begins, by name (reports only)."""
    reads = public["context"].get("reads", [])
    deck = next((r["content"] for r in reads if r.get("kind") == "run_deck"), None)
    player = public["context"]["persistent"]["player"]
    return {
        "deck_cards": None if deck is None else sorted(card_name(c) for c in deck.get("cards", [])),
        "relic_names": [str(r.get("name")) for r in player.get("relics", [])],
        "hp": player.get("hp"),
    }


def log_choice(
    log: list[dict[str, Any]], public: dict[str, Any], index: int, theme: str = ""
) -> None:
    """One row per answered menu outside fights of a logged kind: where, what was on
    offer (answer labels, and the cards a card menu showed) and the answer given.
    Reports only: nothing here is ever an input or a training target."""
    interaction = public["context"]["interaction"]
    kind = interaction["kind"]
    if kind not in LOGGED_KINDS:
        return
    run = public["context"]["persistent"]["run"]
    labels = [str(c.get("label") or "") for c in public["candidates"]]
    row: dict[str, Any] = {
        "act": run.get("act"),
        "floor": run.get("floor"),
        "kind": kind,
        "answers": labels,
        "chosen": labels[index] if 0 <= index < len(labels) else None,
        # main-v35: a themed game's theme reward, answered by the coin or by the player.
        **({"theme": theme} if theme else {}),
    }
    cards = (interaction.get("content") or {}).get("surface", {}).get("cards")
    if isinstance(cards, list) and cards and kind != "card_selection":
        row["cards"] = [card_name(c) for c in cards if isinstance(c, dict)]
    log.append(row)


HP_BUCKETS = ((0.4, "hp_under_40"), (0.7, "hp_40_to_69"), (math.inf, "hp_70_up"))


def hp_bucket(hp: int, max_hp: int) -> str:
    """Report band of the HP fraction (percent of max HP); never used to choose."""
    fraction = hp / max(1, max_hp)
    return next(name for limit, name in HP_BUCKETS if fraction < limit)


def count_rest(tally: dict[str, int], public: dict[str, Any], index: int) -> None:
    """Count the player's own rest-site choices, overall and by HP band (for reports only)."""
    labels = [c.get("label") for c in public["candidates"]]
    chosen = labels[index] if 0 <= index < len(labels) else None
    if "Smith" in labels:
        player = public.get("context", {}).get("persistent", {}).get("player")
        band = None if player is None else hp_bucket(player["hp"], player["max_hp"])
        tally["smith_offered"] = tally.get("smith_offered", 0) + 1
        if band is not None:
            tally[f"{band}:offered"] = tally.get(f"{band}:offered", 0) + 1
        if chosen == "Smith":
            tally["smith"] = tally.get("smith", 0) + 1
            if band is not None:
                tally[f"{band}:smith"] = tally.get(f"{band}:smith", 0) + 1
        elif chosen == "Rest":
            tally["rest_over_smith"] = tally.get("rest_over_smith", 0) + 1
            if band is not None:
                tally[f"{band}:rest"] = tally.get(f"{band}:rest", 0) + 1


def count_upgrade(tally: dict[str, int], public: dict[str, Any], index: int) -> bool:
    """After Smith: count whether the card list ended in an upgrade or a cancel.

    Returns True while the answer is unfinished: a card selected and not yet confirmed, or
    a potion used or discarded on the card list (main-v29's fix: that dropped the count, and
    the confirm after it went missing). For reports only.
    """
    verb = str(public["candidates"][index].get("verb"))
    if verb == "confirm":
        tally["smith_upgraded"] = tally.get("smith_upgraded", 0) + 1
    elif verb == "cancel":
        tally["smith_cancelled"] = tally.get("smith_cancelled", 0) + 1
    return card_menu_open(public, index, verb)


def card_menu_open(public: dict[str, Any], index: int, verb: str) -> bool:
    """After an answer on a card list: whether the list is still waiting for its confirm
    (a card was selected, or a potion on the same screen was used or discarded)."""
    if verb in ("select", "confirm", "cancel"):
        return verb == "select"
    use, discard = potion_answers(public)
    return public["context"]["interaction"]["kind"] == "card_selection" and index in (
        *use,
        *discard,
    )


def upgraded_card(
    public: dict[str, Any], index: int, selected: str | None
) -> tuple[str | None, str | None]:
    """The card an answer after Smith upgraded, once known, and the card selected so far.

    A confirm names its card ("Confirm Inflame" -> "Inflame"; a bare "Confirm" takes the
    card selected before it); a cancel gives "cancel"; a selection is remembered until
    its confirm. For reports only."""
    candidate = public["candidates"][index]
    verb = str(candidate.get("verb"))
    label = str(candidate.get("label") or "")
    name = label.split(" ", 1)[1].strip() if " " in label else ""
    if verb == "cancel":
        return "cancel", selected
    if verb == "select":
        return None, name or selected
    if verb == "confirm":
        return (name or selected or "?"), selected
    return None, selected


@contextmanager
def startup_slot(folder: Path) -> Iterator[None]:
    """Hold one of ``STARTUP_SLOTS`` cross-process file locks while a game starts."""
    folder.mkdir(parents=True, exist_ok=True)
    while True:
        for i in range(STARTUP_SLOTS):
            handle = (folder / f"slot-{i}.lock").open("a")
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                handle.close()
                continue
            try:
                yield
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)
                handle.close()
            return
        time.sleep(0.05)


REMOVAL = "Choose a card to remove"
# main-v27: where a skipped card reward stands, kept in the tally while a game plays and
# taken out before it is reported (``finished_choices``).
REOPEN_STATE = "_card_reward_after_skip"
SKIPPED, REOPENED = 1, 2


def policy_shares(answer: EntityAnswer) -> dict[str, Any]:
    """main-v29 (reports only): how often the policy itself wanted each watched answer
    (``Chooser.shares``): {name: [menus, summed probability]}."""
    shares = getattr(answer.core.chooser, "shares", None)
    if not shares:
        return {}
    return {"policy_shares": {k: [n, round(p, 6)] for k, (n, p) in sorted(shares.items())}}


def finished_choices(tally: dict[str, int]) -> dict[str, int]:
    """The choice tally without its working state (main-v27)."""
    return {k: v for k, v in tally.items() if not k.startswith("_")}


def count_choice(
    tally: dict[str, int], public: dict[str, Any], index: int, after_removal: bool
) -> bool:
    """Count card-reward skips and shop card removals the player chose (reports only).

    Returns True while a removal the player opened is still waiting for its card.
    """
    kind = public["context"]["interaction"]["kind"]
    labels = [str(c.get("label") or "") for c in public["candidates"]]
    chosen = labels[index] if 0 <= index < len(labels) else ""

    def add(key: str) -> None:
        tally[key] = tally.get(key, 0) + 1

    if after_removal:
        verb = str(public["candidates"][index].get("verb"))
        if verb == "confirm":
            add("removal_done")
        elif verb == "cancel":
            add("removal_cancelled")
        return card_menu_open(public, index, verb)
    # main-v27 (reports only): a card reward skipped and then opened again from the reward
    # list (its "card" kind reward), and whether it was then taken or skipped again.
    state = tally.pop(REOPEN_STATE, None)
    if kind == "card_reward_selection":
        add("card_reward_offered")
        if chosen == "Skip":
            add("card_reward_skipped")
            tally.setdefault("card_reward_reopened", 0)
            if state == REOPENED:
                add("card_reward_reskipped")
            tally[REOPEN_STATE] = SKIPPED
        elif state == REOPENED and chosen.startswith("Take "):
            add("card_reward_retaken")
        return False
    if kind == "reward_claim" and state is not None:
        inside = 0 <= index < len(labels)
        subject = (public["candidates"][index].get("subject") or {}) if inside else {}
        if (subject.get("properties") or {}).get("kind") == "card":
            add("card_reward_reopened")
            state = REOPENED
        tally[REOPEN_STATE] = state
        return False
    if kind == "shop_inventory" and any(x.startswith(REMOVAL) for x in labels):
        add("removal_menus")
        if chosen.startswith(REMOVAL):
            add("removal_opened")
            return True
    return False


def start_key(start: dict[str, Any]) -> str:
    # main-v39: fights with lent decks from one start are only alike within one deck.
    lent = f"|{start['lent']}" if "lent" in start else ""
    return f"{start['seed']}#{start['index']}{lent}"


def serialize(step: Step) -> dict[str, Any]:
    # Guarded menus stay as compressed public inputs, shipped with the encodings the
    # player scored; the learner re-encodes a fixed sample and requires identical arrays.
    return {
        "factors": [(blob, action) for blob, action in step.factors],
        "encoded": [pack_encoded(e) for e in step.encoded],
        "log_probability": step.log_probability,
        "value": step.value,
        "facts": step.facts,
    }


def recorded_steps(
    steps: list[Step], record: bool | str, keep: int | None = None
) -> list[dict[str, Any]]:
    """Every step whole; none (a test panel); or, for a branch, its first decision
    whole and only the public facts of the rest (the learner needs nothing more), except
    a three-way pair's card pick (step ``keep``, main-v25), also kept whole."""
    if record == "branch":
        return [serialize(s) for s in steps[:1]] + [
            serialize(s) if k == keep else {"facts": s.facts} for k, s in enumerate(steps[1:], 1)
        ]
    return [serialize(s) for s in steps] if record else []


def pair_report(answer: EntityAnswer, steps: list[Step]) -> dict[str, Any]:
    """main-v25: whether a pair side that committed to a removal, an upgrade or a card
    finished it ("follow_through"), and a three-way pair's card pick: its step (when
    it is the single native answer the chooser drew; else None), card label, the card
    pair's weight and the partner's card probability."""
    chooser = answer.core.chooser
    if not isinstance(chooser, PairChooser):
        return {}
    out: dict[str, Any] = {}
    if chooser.finished is not None:
        out["follow_through"] = "finished" if chooser.finished else "unfinished"
    if chooser.no_reclaim:
        # main-v27: reward lists where the skipped card reward was withheld (skip side).
        out["withheld_claims"] = chooser.withheld_claims
    if chooser.pair_probs is not None:
        # main-v28 (reports): the policy's probabilities of the pair's two first answers.
        out["pair_probs"] = [float(x) for x in chooser.pair_probs]
    if chooser.partner is not None and chooser.pick_draw is not None:
        k = 1 + chooser.pick_draw
        aligned = (
            0 < k < len(steps)
            and len(steps[k].factors) == 1
            and steps[k].factors[0][1] == chooser.pick_answer
        )
        out["pick"] = {
            "step": k if aligned else None,
            "card": chooser.pick_card,
            "weight": chooser.pick_weight,
            "prob": chooser.pick_prob,
        }
    return out


def hold_report(answer: EntityAnswer) -> dict[str, Any]:
    """A held drink pair's side 1: the potion it kept and on how many of its menus the
    hold removed answers (main-v14, reports only)."""
    chooser = answer.core.chooser
    if not isinstance(chooser, HoldPairChooser):
        raise ValueError("A held drink pair was not played by a holding chooser")
    return {"hold": {"kept": chooser.kept, "withheld_menus": chooser.withheld}}


def completed_acts(fights: list[dict[str, Any]]) -> int:
    return sum(1 for f in fights if f["type"] == "boss" and f["won"])
