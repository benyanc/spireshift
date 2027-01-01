"""The game speedups (entity_choice_fast, converter v18) give exactly the original answers.

Each faster piece is checked against the original computation it replaces: the trial
copy against ``copy.deepcopy``, the remembered screen ids against
``manifest_identifier``, the fast cycle guard against cycle guard v3, the replay digest
against ``effective_digest(pack(...))``, and whole lockstep games (runs, replays,
ordinary and grouped branch pairs, multi-part answers) against the original cores.
The converter's own checks are the Node tests run at the end.
"""

from __future__ import annotations

import copy
import json
import random
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from spireshift.core.manifest import manifest_identifier  # noqa: E402
from spireshift.entity_choice_fast import (  # noqa: E402
    SPEEDUPS,
    EntityConverterBridge,
    FastCore,
    FastGuardV3,
    ScreenIds,
    copy_guard,
    fast_core,
    fast_pair_core,
    fast_replay_core,
    json_digest,
    new_fast_guard,
    own_guard,
    trial_copy,
)
from spireshift.entity_game import (  # noqa: E402
    BranchAnswer,
    Switch,
    branch_answer,
    recorded_source,
)
from spireshift.entity_model import new_model  # noqa: E402
from spireshift.entity_policy import (  # noqa: E402
    Chooser,
    Core,
    EntityAnswer,
    PairChooser,
    Player,
    ReplayChooser,
    effective_digest,
    pack,
    packed_digest,
    replay_core,
)
from spireshift.native_cycle_guard_v3 import CycleGuardV3, new_guard  # noqa: E402
from spireshift.native_win4_plan import PLAN, AnswerPolicy  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from test_entity_learning import SMALL, combat, frame, receipt  # noqa: E402

POTION = {
    "role": "potion",
    "public_slot": 30,
    "properties": {"definition_id": "FIRE_POTION", "name": "Fire Potion"},
}
CANDIDATES = [
    {"verb": "activate", "label": "Buy Shrug It Off", "arguments": [], "subject": None},
    {"verb": "activate", "label": "Buy Pommel Strike", "arguments": [], "subject": None},
    {"verb": "choose", "label": "Smith", "arguments": [], "subject": None},
    {"verb": "choose", "label": "Rest", "arguments": [], "subject": None},
    {"verb": "activate", "label": "Défendre ☆ «Ω»", "arguments": [], "subject": None},
    {"verb": "use", "label": "Use Fire Potion", "arguments": [], "subject": POTION},
    {"verb": "activate", "label": "Discard Fire Potion", "arguments": [], "subject": POTION},
    {
        "verb": "activate",
        "label": "Remove a card",
        "arguments": [],
        "subject": {"role": "card_removal", "public_slot": 40},
    },
    {"verb": "activate", "label": "Leave", "arguments": [], "subject": None},
    {"verb": "cancel", "label": "Back", "arguments": [], "subject": None},
]
POTION_USE, POTION_DISCARD, REMOVAL = 5, 6, 7


def screen(rng: random.Random, number: int, picks: list[int] | None = None) -> dict[str, Any]:
    """A menu outside fights: a shop or rest-site screen with a few answers."""
    public = combat(40 + number, 0, 0, floor=3 + number % 4)
    kind = rng.choice(["shop", "rest_site", "card_reward_selection", "event"])
    public["context"]["interaction"] = {
        "kind": kind,
        "content": {"surface": {"screen": number, "note": rng.choice(["x", "é", "1.5"])}},
    }
    public["context"]["reads"] = []
    if picks is None:
        picks = rng.sample(range(len(CANDIDATES)), rng.randint(1, 5))
    public["candidates"] = [copy.deepcopy(CANDIDATES[i]) for i in picks]
    return public


def walk(seed: int, length: int = 40, pool: int = 4) -> list[tuple[dict[str, Any], bool]]:
    """A random walk over a few screens, so identical screens come back (and the cycle
    guard withholds answers), with an occasional fight screen between them."""
    rng = random.Random(seed)
    screens = [screen(rng, n) for n in range(pool)]
    frames: list[tuple[dict[str, Any], bool]] = []
    for n in range(length):
        if rng.random() < 0.15:
            frames.append((combat(60 - n, 30, 6, floor=3), True))
        else:
            frames.append((rng.choice(screens), False))
    return frames


def guard_state(guard: Any) -> dict[str, Any]:
    return {k: v for k, v in vars(guard).items() if k != "identify"}


def scored_state(chooser: Any) -> tuple[Any, ...]:
    last = chooser.last
    shown = None
    if last is not None:
        shown = (last.effective, last.action, last.log_probability, last.value, last.discard)
    return (chooser.seed, chooser.draws, chooser.potions, chooser.removals, shown)


def assert_same_steps(fast: EntityAnswer, slow: EntityAnswer) -> None:
    assert len(fast.steps) == len(slow.steps)
    for a, b in zip(fast.steps, slow.steps, strict=True):
        assert a.factors == b.factors
        assert a.log_probability == b.log_probability
        assert a.value == b.value
        assert a.facts == b.facts
        assert len(a.encoded) == len(b.encoded)
        assert all(x.same(y) for x, y in zip(a.encoded, b.encoded, strict=True))


def core_of(policy: Any) -> Any:
    return policy.active.core if isinstance(policy, Switch) else policy.core


def lockstep(
    fast: Any, slow: Any, frames: list[tuple[dict[str, Any], bool]], ids: ScreenIds
) -> list[int]:
    """Drive both policies over the same screens (each a fresh copy, as the converter
    sends), checking every answer and the committed state after every delivery."""
    chosen = []
    for n, (public, fighting) in enumerate(frames):
        answers = []
        for policy in (fast, slow):
            f = frame(copy.deepcopy(public), n)
            choice = policy.choose(f)
            player = policy.player if isinstance(policy, Switch) else policy
            if isinstance(player, EntityAnswer):
                player.facts.setdefault("in_fight", fighting)
            policy.acknowledge(receipt(f, choice, n))
            answers.append(choice)
        assert answers[0] == answers[1], f"screen {n}"
        assert ids.known == {}  # nothing is remembered from one screen to the next
        a, b = core_of(fast).chooser, core_of(slow).chooser
        assert type(a) is type(b)
        assert guard_state(a.navigation) == guard_state(b.navigation)
        assert scored_state(a) == scored_state(b)
        chosen.append(answers[0]["action_index"])
    return chosen


@pytest.fixture(scope="module")
def player() -> Player:
    return Player(new_model(SMALL, 31))


def test_screen_ids_remember_by_identity_and_stay_bounded() -> None:
    ids = ScreenIds(verify=True)
    values = [{"n": n, "s": "é"} for n in range(20)]
    for value in values:
        assert ids(value) == manifest_identifier(value)
        assert ids(value) == manifest_identifier(value)
        assert len(ids.known) <= ScreenIds.LIMIT
    assert ids.hits == 20
    equal = {"n": 0, "s": "é"}  # equal but another object: computed afresh
    before = ids.hits
    assert ids(equal) == manifest_identifier(equal) and ids.hits == before
    # A remembered object that changes is caught when verifying.
    ids.clear()
    changing: dict[str, Any] = {"a": [1]}
    ids(changing)
    changing["a"].append(2)
    with pytest.raises(ValueError, match="changed after its id"):
        ids(changing)
    # Without verifying, the memo is still exact for unchanged objects, and a copy of
    # the memo is empty (remembered screens are not game state).
    plain = ScreenIds()
    held = {"b": 1}
    plain(held)
    assert copy.deepcopy(plain).known == {} and copy.deepcopy(plain).verify is False
    assert copy.deepcopy(ids).verify is True


def test_the_fast_guard_decides_as_cycle_guard_v3() -> None:
    rng = random.Random(5)
    withheld_screens = 0
    for _ in range(300):
        minimum = rng.choice([1, 1, 2, 3])
        ids = ScreenIds(verify=True)
        fast, slow = FastGuardV3(ids, minimum), CycleGuardV3(minimum)
        screens = [screen(rng, n) for n in range(rng.randint(1, 4))]
        if rng.random() < 0.1:
            screens.append(screen(rng, 9, picks=[]))  # an empty menu
        for _ in range(30):
            public = copy.deepcopy(rng.choice(screens))
            ids.clear()
            a, b = fast.view(public), slow.view(copy.deepcopy(public))
            assert a == b and guard_state(fast) == vars(slow)
            if len(a[1]) < len(public["candidates"]):
                withheld_screens += 1
            if a[1]:
                action = rng.choice(a[1])
                fast.advance(public, action)
                slow.advance(copy.deepcopy(public), action)
                assert guard_state(fast) == vars(slow)
    assert withheld_screens > 200, withheld_screens


def test_json_digest_is_the_packed_digest() -> None:
    rng = random.Random(9)
    menus: list[Any] = [screen(rng, n) for n in range(50)]
    trial = screen(rng, 1)
    trial["context"]["interaction"]["content"] = {
        "event_id": "TRIAL",
        "text": "Entrant 41 asks: «guilty?»",
        "variables": {"EntrantNumber": 41},
    }
    menus += [trial, {"x": 1.0, "y": -0.0, "z": 1e300, "s": " 😀", "n": None}]
    for menu in menus:
        assert json_digest(menu) == effective_digest(pack(menu)) == packed_digest(menu)
    other = copy.deepcopy(trial)
    other["context"]["interaction"]["content"]["text"] = "Entrant 7 asks: «guilty?»"
    other["context"]["interaction"]["content"]["variables"]["EntrantNumber"] = 7
    assert json_digest(other) == json_digest(trial)  # the entrant number is masked


def test_trial_copy_has_the_deep_copy_state_and_is_independent(player: Player) -> None:
    ids = ScreenIds()
    core = fast_core(player, "S", FastGuardV3(ids), ids)
    answer = EntityAnswer(core)
    for n, (public, _) in enumerate(walk(1, 12)):
        f = frame(copy.deepcopy(public), n)
        answer.acknowledge(receipt(f, answer.choose(f), n))
    chooser = core.chooser
    fast, slow = trial_copy(chooser), copy.deepcopy(chooser, {id(player): player})
    assert guard_state(fast.navigation) == guard_state(slow.navigation)
    assert (fast.seed, fast.draws, fast.potions, fast.removals) == (
        slow.seed,
        slow.draws,
        slow.potions,
        slow.removals,
    )
    assert fast.model is player and fast.last is None and chooser.last is not None
    assert fast.identify is ids and getattr(fast.navigation, "identify", None) is ids
    # Changing the copy's memories leaves the original's alone.
    state = guard_state(chooser.navigation)
    snapshot = copy.deepcopy(state)
    for memory in (fast.navigation.taken, fast.navigation.withheld):
        for value in memory.values():
            value.add("new")
        memory["other"] = {"x"}
    fast.navigation.current = "elsewhere"
    fast.draws += 5
    assert guard_state(chooser.navigation) == snapshot and chooser.draws == slow.draws


def test_trial_copy_refuses_state_it_does_not_know(player: Player) -> None:
    ids = ScreenIds()
    chooser = Chooser(player, "S", FastGuardV3(ids), identify=ids)
    chooser.extra = 1  # type: ignore[attr-defined]
    with pytest.raises(ValueError, match="Unknown chooser state"):
        trial_copy(chooser)
    with pytest.raises(ValueError, match="own cycle guard"):
        trial_copy(Chooser(player, "S", CycleGuardV3()))
    guard = FastGuardV3(ids)
    guard.extra = {}  # type: ignore[attr-defined]
    with pytest.raises(ValueError, match="Unknown cycle guard state"):
        copy_guard(guard)
    with pytest.raises(ValueError, match="Unknown cycle guard state"):
        copy_guard(type("Other", (FastGuardV3,), {})(ids))
    replay = ReplayChooser(player, "r", FastGuardV3(ids), identify=ids)
    replay.last = object()  # type: ignore[assignment]
    with pytest.raises(ValueError, match="never scores"):
        trial_copy(replay)
    with pytest.raises(ValueError, match="cycle guard v3"):
        new_fast_guard("v2", ids)
    with pytest.raises(ValueError, match="own cycle guard"):
        own_guard(CycleGuardV3(), ids)


@pytest.mark.parametrize("seed", range(6))
def test_games_play_exactly_as_the_original_core(player: Player, seed: int) -> None:
    sampled = Player(player.module, greedy=seed % 2 == 1) if seed < 2 else player
    ids = ScreenIds(verify=True)
    fast = EntityAnswer(fast_core(sampled, f"S{seed}", FastGuardV3(ids), ids))
    slow = EntityAnswer(Core(sampled, f"S{seed}", new_guard("v3")))
    frames = walk(seed, 60)
    lockstep(fast, slow, frames, ids)
    assert_same_steps(fast, slow)
    guard: Any = fast.core.chooser.navigation
    assert any(guard.withheld.values()), "the walk never brought a screen back"
    assert ids.hits > 0  # the memo was used


def test_a_dropped_choice_leaves_the_committed_state_alone(player: Player) -> None:
    ids = ScreenIds(verify=True)
    fast = EntityAnswer(fast_core(player, "D", FastGuardV3(ids), ids))
    slow = EntityAnswer(Core(player, "D", new_guard("v3")))
    frames = walk(3, 10)
    lockstep(fast, slow, frames[:6], ids)
    before = (guard_state(fast.core.chooser.navigation), scored_state(fast.core.chooser))
    for policy in (fast, slow):
        f = frame(copy.deepcopy(frames[6][0]), 6)
        choice = policy.choose(f)
        with pytest.raises(ValueError, match="Uncertain or wrong-runtime"):
            policy.acknowledge({**receipt(f, choice, 6), "bound_action_id": "other"})
    after = (guard_state(fast.core.chooser.navigation), scored_state(fast.core.chooser))
    assert after == before
    assert guard_state(slow.core.chooser.navigation) == before[0]


def test_a_replay_reproduces_the_recorded_game_and_refuses_a_changed_menu(
    player: Player,
) -> None:
    frames = walk(11, 30)
    recorder = EntityAnswer(Core(player, "W|run", new_guard("v3")))
    for n, (public, fighting) in enumerate(frames):
        f = frame(copy.deepcopy(public), n)
        choice = recorder.choose(f)
        recorder.facts.setdefault("in_fight", fighting)
        recorder.acknowledge(receipt(f, choice, n))
    recorded = [(effective_digest(b), a) for s in recorder.steps for b, a in s.factors]
    ids = ScreenIds(verify=True)
    fast = AnswerPolicy(fast_replay_core(player, FastGuardV3(ids), recorded, ids))  # type: ignore[arg-type]
    slow = AnswerPolicy(replay_core(player, new_guard("v3"), recorded))  # type: ignore[arg-type]
    lockstep(fast, slow, frames, ids)
    assert isinstance(fast.core.chooser, ReplayChooser)
    assert fast.core.chooser.position == len(recorded)
    assert guard_state(fast.core.chooser.navigation) == vars(recorder.core.chooser.navigation)
    # The handed-over guard (deep copied, as the switch does) is bound to the new memo.
    handed = copy.deepcopy(fast.core.chooser.navigation)
    assert handed.identify is not ids and handed.identify.known == {}
    assert own_guard(handed, ids).identify is ids
    changed = copy.deepcopy(frames)
    changed[5] = (screen(random.Random(0), 99), False)
    errors = []
    for policy in (
        AnswerPolicy(fast_replay_core(player, FastGuardV3(ids), recorded, ids)),
        AnswerPolicy(replay_core(player, new_guard("v3"), recorded)),
    ):
        with pytest.raises(ValueError) as caught:
            for n, (public, _) in enumerate(changed):
                f = frame(copy.deepcopy(public), n)
                policy.acknowledge(receipt(f, policy.choose(f), n))
        errors.append(str(caught.value))
    assert errors[0] == errors[1] == "The replayed prefix differs from the recorded game"


def recorded_game(player: Player, frames: list[tuple[dict[str, Any], bool]]) -> EntityAnswer:
    recorder = EntityAnswer(Core(player, "W|run", new_guard("v3")))
    for n, (public, fighting) in enumerate(frames):
        f = frame(copy.deepcopy(public), n)
        choice = recorder.choose(f)
        recorder.facts.setdefault("in_fight", fighting)
        recorder.acknowledge(receipt(f, choice, n))
    return recorder


def start_at(recorder: EntityAnswer, index: int) -> dict[str, Any]:
    """A start inside the recorded game (every step there is one factor)."""
    factors = [factor for step in recorder.steps for factor in step.factors]
    return {
        "index": index,
        "recorded": [[effective_digest(b), a] for b, a in factors[:index]],
        "effective_digest": effective_digest(factors[index][0]),
    }


@pytest.mark.parametrize("group", [None, "practice", "drink", "remove"])
def test_starts_inside_a_recorded_game_switch_over_exactly(
    player: Player, group: str | None
) -> None:
    """Own-fight and branch starts as the worker builds them: the replay up to the
    start, the guard handed over, then the player (or a branch pair) from there."""
    frames = walk(21, 40)
    recorder = recorded_game(player, frames)
    index = 15
    if group in ("drink", "remove"):
        rng = random.Random(2)
        picks = [POTION_USE, POTION_DISCARD, 0, 8] if group == "drink" else [REMOVAL, 0, 1, 8]
        frames[index] = (screen(rng, 7, picks=picks), False)
        recorder = recorded_game(player, frames)
    job: dict[str, Any] = {"cycle_guard": "v3", "start": start_at(recorder, index)}
    for side in range(2 if group != "practice" else 1):
        branch = None if group == "practice" else pair_job("s", side, group)
        if branch is not None and group is None:
            branch["branch"].pop("group", None)
        ids = ScreenIds(verify=True)

        def fast_entity(guard: Any, ids: ScreenIds = ids, branch: Any = branch) -> Any:
            assert isinstance(guard, FastGuardV3) and guard.identify is not ids
            if branch is None:
                return EntityAnswer(fast_core(player, "own", guard, ids))
            return branch_answer(player, branch, guard, ids)

        def slow_entity(guard: Any, branch: Any = branch) -> Any:
            assert isinstance(guard, CycleGuardV3) and not isinstance(guard, FastGuardV3)
            if branch is None:
                return EntityAnswer(Core(player, "own", guard))
            return branch_answer(player, branch, guard)

        fast = Switch(recorded_source(player, job, ids), job["start"], fast_entity)
        slow = Switch(recorded_source(player, job), job["start"], slow_entity)
        assert isinstance(fast.source, AnswerPolicy) and isinstance(fast.source.core, FastCore)
        lockstep(fast, slow, frames, ids)
        assert fast.player is not None and slow.player is not None
        assert isinstance(fast.player.core, FastCore)
        assert fast.player.core.chooser.navigation.identify is ids
        assert_same_steps(fast.player, slow.player)
        if branch is not None:
            assert fast.player.weight == slow.player.weight is not None


def pair_frames(group: str | None, seed: int) -> list[tuple[dict[str, Any], bool]]:
    rng = random.Random(seed)
    first = {
        None: [0, 1, 2, 8],
        "drink": [POTION_USE, POTION_DISCARD, 0, 8],
        "discard": [POTION_USE, POTION_DISCARD, 3, 8],
        "remove": [REMOVAL, 0, 1, 8],
    }[group]
    return [(screen(rng, 0, picks=first), False), *walk(seed, 25)]


def pair_job(pair: str, side: int, group: str | None) -> dict[str, Any]:
    branch: dict[str, Any] = {"pair": pair, "side": side}
    if group is not None:
        branch["group"] = group
    return {
        "stream": f"{pair}-x{side}",
        "pair_streams": [f"{pair}-x0", f"{pair}-x1"],
        "common_stream": f"{pair}-common",
        "branch": branch,
    }


@pytest.mark.parametrize("group", [None, "drink", "discard", "remove"])
def test_branch_pairs_answer_and_weigh_exactly_as_the_original(
    player: Player, group: str | None
) -> None:
    for seed in range(3):
        sides: list[int] = []
        for side in range(2):
            job = pair_job(f"p{seed}", side, group)
            ids = ScreenIds(verify=True)
            fast = branch_answer(player, job, FastGuardV3(ids), ids)
            slow = branch_answer(player, job, new_guard("v3"))
            assert isinstance(fast.core, FastCore) and not isinstance(slow.core, FastCore)
            assert isinstance(fast.core.chooser, PairChooser)
            chosen = lockstep(fast, slow, pair_frames(group, seed), ids)
            assert fast.weight == slow.weight and fast.weight is not None
            assert_same_steps(fast, slow)
            sides.append(chosen[0])
        assert sides[0] != sides[1]
    # The fast path is used only with its own guard; any other guard keeps the original.
    other = branch_answer(player, pair_job("q", 0, None), new_guard("v3"), ScreenIds())
    assert isinstance(other, BranchAnswer) and not isinstance(other.core, FastCore)
    fast_pair = fast_pair_core(player, pair_job("q", 1, "drink"), FastGuardV3(ScreenIds()), ids)
    chooser: Any = fast_pair.chooser
    assert chooser.group == "drink" and chooser.side == 1


def answer_screen(prefix: list[int], last: bool, n: int) -> dict[str, Any]:
    """A card selection answered in parts (select... then confirm or cancel)."""
    public = combat(50, 0, 0, floor=5)
    public["context"]["interaction"] = {
        "kind": "card_selection",
        "content": {
            "surface": {"selection_contract": PLAN, "answer_plan": {"selected": prefix}},
        },
    }
    public["context"]["reads"] = []
    cards = [c for c in range(4) if c not in prefix]
    public["candidates"] = [
        {"verb": "select", "label": f"Select card {c}", "arguments": [], "subject": None}
        for c in cards
    ]
    if last or prefix:
        public["candidates"].append(
            {"verb": "confirm", "label": "Confirm", "arguments": [], "subject": None}
        )
    public["candidates"].append(
        {"verb": "cancel", "label": "Cancel", "arguments": [], "subject": None}
    )
    return public


def test_answers_in_several_parts_play_exactly_as_the_original(player: Player) -> None:
    ids = ScreenIds(verify=True)
    fast = EntityAnswer(fast_core(player, "M", FastGuardV3(ids), ids))
    slow = EntityAnswer(Core(player, "M", new_guard("v3")))
    rng = random.Random(4)
    n = 0
    answers = 0
    for _ in range(25):
        prefix: list[int] = []
        while True:
            public = answer_screen(prefix, len(prefix) >= 2, n)
            choices = []
            for policy in (fast, slow):
                f = frame(copy.deepcopy(public), n)
                choice = policy.choose(f)
                choices.append(choice)
                verb = public["candidates"][choice["action_index"]]["verb"]
                domain = "native" if verb in {"confirm", "cancel"} else "local_answer_factor"
                policy.acknowledge({**receipt(f, choice, n), "delivery_domain": domain})
            assert choices[0] == choices[1]
            n += 1
            label = public["candidates"][choices[0]["action_index"]]["label"]
            if not label.startswith("Select"):
                answers += 1
                break
            prefix.append(int(label.split()[-1]))
        assert fast.planning is slow.planning is False
        assert guard_state(fast.core.chooser.navigation) == guard_state(
            slow.core.chooser.navigation
        )
        assert scored_state(fast.core.chooser) == scored_state(slow.core.chooser)
        # The committed core is the planning copy: its memo and guard still share ids.
        core = fast.core
        assert isinstance(core, FastCore)
        assert core.chooser.identify is core.ids and core.chooser.navigation.identify is core.ids
        n += rng.randint(0, 1)
    assert answers == 25
    assert_same_steps(fast, slow)
    assert any(len(s.factors) > 1 for s in fast.steps)


def bridge_with(
    answer: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> tuple[EntityConverterBridge, list[dict[str, Any]]]:
    """The bridge without its process: the write is recorded, the reply is ``answer``."""
    import spireshift.native_shared_transport as transport

    sent: list[dict[str, Any]] = []
    monkeypatch.setattr(transport.JsonLines, "send", lambda self, value: sent.append(value))
    bridge = object.__new__(EntityConverterBridge)
    bridge.evidence = "digest"
    bridge.sequence = 0
    monkeypatch.setattr(
        bridge,
        "receive",
        lambda deadline: {"request_id": bridge.sequence, "ok": True, "frame": answer},
    )
    return bridge, sent


def test_the_converter_bridge_asks_for_the_digest_answer_and_checks_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    good = {"public_input": {}, "actions": [], "evidence_digest": "a" * 64}
    bridge, sent = bridge_with(good, monkeypatch)
    assert bridge.project({"s": 1}, [], None, 1e18) == good
    assert sent == [
        {
            "request_id": 1,
            "snapshot": {"s": 1},
            "reads": [],
            "navigation": None,
            "evidence": "digest",
        }
    ]
    # Commands (commit, stop) go unchanged.
    bridge.send({"command": "commit"})
    assert sent[-1] == {"command": "commit"}
    for bad in (
        {**good, "layout_evidence": {}},
        {**good, "scalar_normalization_evidence": []},
        {k: v for k, v in good.items() if k != "evidence_digest"},
        {**good, "evidence_digest": "A" * 64},
        {**good, "evidence_digest": "a" * 63},
        {**good, "evidence_digest": None},
    ):
        bridge, _ = bridge_with(bad, monkeypatch)
        with pytest.raises(ValueError, match="evidence-digest answer"):
            bridge.project({}, [], None, 1e18)


def test_main_v13_turns_the_speedups_on() -> None:
    from spireshift.entity_training import PLANS

    assert PLANS["main-v13"]["speedups"] == SPEEDUPS
    assert PLANS["control-v13"]["speedups"] == SPEEDUPS
    assert "speedups" not in PLANS["main-v12"]


@pytest.mark.parametrize(
    "script", ["engine-json-fast-v1.test.mjs", "engine-shared-input-v18.test.mjs"]
)
def test_converter_v18_node_checks(script: str) -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    result = subprocess.run(
        [node, "--test", f"scripts/{script}"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]


def test_the_digest_answer_keeps_every_field_python_reads() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    code = (
        "import {caseBank} from './scripts/engine-interface-case-bank-v1.mjs';"
        "import {newDiagnosticNavigation} from './scripts/engine-run-policy-v7.mjs';"
        "import * as v18 from './scripts/engine-shared-input-v18.mjs';"
        "const out=[];for(const item of caseBank()){try{"
        "const f=v18.sharedDecision(item.snapshot,item.reads,newDiagnosticNavigation());"
        "out.push([f,v18.answerFrame(f,'digest')]);}catch{}}"
        "process.stdout.write(JSON.stringify(out));"
    )
    result = subprocess.run(
        [node, "--input-type=module", "-e", code],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=300,
        check=True,
    )
    pairs = json.loads(result.stdout)
    assert len(pairs) > 10
    read = (
        "schema_version",
        "contract",
        "source_family",
        "public_input",
        "actions",
        "binding_id",
        "observation",
        "terminal",
        "ending",
    )
    for full, lean in pairs:
        for key in read:
            assert (key in lean) == (key in full) and lean.get(key) == full.get(key)
        assert set(full) - set(lean) == {"layout_evidence", "scalar_normalization_evidence"}


def test_the_live_check_pairs_games_and_finds_any_difference() -> None:
    from spireshift.entity_speed_check import compare, first_difference, limited, paired

    job = {"kind": "run", "seed": "S", "tag": "t", "speedups": SPEEDUPS, "stream": "x"}
    fast, old = paired(job)
    assert fast["tag"] == "t-new" and fast["verify_screen_ids"] is True
    assert fast["speedups"] == SPEEDUPS and "speedups" not in old and old["tag"] == "t-old"
    assert {k: v for k, v in fast.items() if k not in ("tag", "verify_screen_ids")} == {
        **{k: v for k, v in old.items() if k != "tag"},
        "speedups": SPEEDUPS,
    }
    steps = [{"factors": [(b"abc", 1)], "log_probability": -0.5, "value": 0.25}]
    a = {"tag": "a", "status": "died", "steps": steps, "seconds": 3.0, "speedups": SPEEDUPS}
    b = {"tag": "b", "status": "died", "steps": copy.deepcopy(steps), "seconds": 9.0}
    assert compare(a, b)["identical"] is True
    changes: list[tuple[str, Any]] = [
        ("value", 0.25000000000000006),
        ("factors", [(b"abd", 1)]),
        ("factors", [(b"abc", 2)]),
        ("extra", None),
    ]
    for key, value in changes:
        changed: dict[str, Any] = copy.deepcopy(b)
        changed["steps"][0][key] = value
        row = compare(a, changed)
        assert row["identical"] is False and row["difference"].startswith("/steps/0")
    assert compare({**a, "speedups": None}, b)["identical"] is False  # wrong path
    assert compare(a, {**b, "speedups": SPEEDUPS})["identical"] is False
    assert first_difference({"x": [1, 2]}, {"x": [1, 2]}) is None
    assert first_difference(1, 1.0) == "/: type int != float"

    def branch(pair: str, side: int, start: int, **extra: Any) -> dict[str, Any]:
        return {
            "kind": "branch",
            "seed": "S",
            "start": {"index": start},
            "branch": {"pair": pair, "side": side, "menu": "shop_inventory", **extra},
        }

    jobs = [
        branch(f"p{start}-r{k}", side, start, potion="drink")
        for start in range(4)
        for k in range(3)
        for side in (0, 1)
    ] + [branch(f"q{start}", side, 10 + start) for start in range(3) for side in (0, 1)]
    kept = limited(jobs, {"potion_drink_pair": 2, "branch": 1})
    assert len(kept) == 2 * 3 * 2 + 2  # every replay and side of each kept start
