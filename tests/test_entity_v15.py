"""main-v15: card-pick pairs compare two different cards, and a pair whose first answer
the policy is certain of no longer divides by zero."""

from __future__ import annotations

import copy
import math
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from spireshift.entity_choice_fast import (  # noqa: E402
    FastCore,
    ScreenIds,
    fast_pair_core,
    new_fast_guard,
    trial_copy,
)
from spireshift.entity_game import branch_answer  # noqa: E402
from spireshift.entity_model import new_model  # noqa: E402
from spireshift.entity_policy import (  # noqa: E402
    CONTRACT,
    PairChooser,
    PickPairChooser,
    Player,
    card_identity,
    distinct_cards,
    pack,
    pair_chooser,
    sample,
    sample_within,
    uniform,
)
from spireshift.entity_sources import distinct_pick_menu, pick_menu, select_sources  # noqa: E402
from spireshift.entity_training import PLANS, control_verdict  # noqa: E402
from spireshift.native_cycle_guard_v3 import new_guard  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from test_entity_learning import SMALL  # noqa: E402
from test_entity_speedups import lockstep  # noqa: E402
from test_entity_v12_inputs import Greedless  # noqa: E402
from test_entity_v14 import facts, outside  # noqa: E402

# --- the degenerate draw (Act 3 map menus) ----------------------------------------------


def old_sample(logs: list[float], u: float, excluded: int | None = None) -> int:
    """main-v14's draw, for checking that usable draws are unchanged."""
    scale = 1.0 if excluded is None else 1.0 - math.exp(logs[excluded])
    cumulative = 0.0
    candidates = [i for i in range(len(logs)) if i != excluded]
    for i in candidates:
        cumulative += math.exp(logs[i]) / scale
        if u < cumulative:
            return i
    return candidates[-1]


def test_a_certain_first_answer_no_longer_divides_by_zero() -> None:
    # Float32 log-softmax of a confident map menu: the first answer has log p == 0.0
    # exactly, the others are finite but tiny (main-v14 r0008-b028, Act 3 floor 33).
    logs = [0.0, -18.5, -19.0, -25.0]
    assert 1.0 - math.exp(logs[0]) == 0.0
    with pytest.raises(ZeroDivisionError):
        old_sample(logs, 0.3, excluded=0)
    drawn = Counter(sample(logs, uniform(f"k{i}"), excluded=0) for i in range(2000))
    assert set(drawn) <= {1, 2, 3} and drawn[1] > drawn[2] > drawn[3]  # the policy's order
    # Every other answer's probability underflows: the most likely of them, ties first.
    assert sample([0.0, -900.0, -800.0, -800.0], 0.7, excluded=0) == 2
    assert sample([-800.0, 0.0, -900.0, float("-inf")], 0.1, excluded=1) == 0


def test_usable_draws_are_unchanged() -> None:
    rng = random.Random(7)
    for _ in range(500):
        n = rng.randint(2, 8)
        raw = [rng.random() + 1e-3 for _ in range(n)]
        total = sum(raw)
        logs = [math.log(w / total) for w in raw]
        u = rng.random()
        assert sample(logs, u) == old_sample(logs, u)
        excluded = rng.randrange(n)
        if 1.0 - math.exp(logs[excluded]) >= 1e-6:
            assert sample(logs, u, excluded) == old_sample(logs, u, excluded)


def test_a_padded_slot_is_never_drawn() -> None:
    # Rounding can leave the cumulative sum just under u; the last real answer is taken.
    logs = [math.log(0.5), math.log(0.5) - 1e-12, float("-inf"), float("-inf")]
    assert sample(logs, 1.0 - 1e-14) == 1  # main-v14 drew padded slot 3 here
    assert sample_within([0.0, -900.0, -950.0], (1, 2), 0.5) == 1


def test_a_pair_with_a_certain_first_answer_plays_both_sides() -> None:
    logs = [-30.0, 0.0, -20.0]
    drawn = []
    for side in (0, 1):
        chooser = PairChooser(
            Greedless(),  # type: ignore[arg-type]
            "s",
            pair=("x0", "x1"),
            side=side,
        )
        drawn.append(chooser.select(logs, f"{CONTRACT}|x{side}|0"))
        assert chooser.weight is not None and 0.0 < chooser.weight < 1e-6
    assert drawn[0] == 1 and drawn[1] in (0, 2)


# --- card-pick pairs of different cards ---------------------------------------------------


def card(slot: int, definition: str, upgraded: bool = False, **extra: Any) -> dict[str, Any]:
    name = definition.split("_")[0].title() + ("+" if upgraded else "")
    return {
        "public_slot": slot,
        "role": "card",
        "label": name,
        "state": {"selected": False, "visible": True},
        "properties": {
            "definition_id": definition,
            "entity_id": {"public_slot": slot},
            "is_selected": False,
            "is_upgraded": upgraded,
            "name": name,
            "cost": "1",
            "description": "Deal 9 damage." if upgraded else "Deal 6 damage.",
            **extra,
        },
    }


def confirm(*cards: dict[str, Any]) -> dict[str, Any]:
    return {
        "verb": "confirm",
        "label": "Confirm " + ", ".join(c["label"] for c in cards),
        "subject": None,
        "arguments": [{"role": "selected_card", "name": None, "entity": c} for c in cards],
    }


def removal(*answers: dict[str, Any], prompt: str = "Choose a card to Remove.") -> dict[str, Any]:
    public = outside("card_selection", 6, potions=())
    public["context"]["interaction"]["prompt"] = prompt
    public["candidates"] = list(answers)
    return public


DECK = removal(
    confirm(card(0, "STRIKE_IRONCLAD")),
    confirm(card(1, "STRIKE_IRONCLAD")),
    confirm(card(2, "DEFEND_IRONCLAD")),
    confirm(card(3, "DEFEND_IRONCLAD")),
    confirm(card(4, "DEFEND_IRONCLAD")),
    confirm(card(5, "STRIKE_IRONCLAD", upgraded=True)),
    confirm(card(6, "BASH")),
)


def test_copies_of_one_card_are_one_answer() -> None:
    ids = [card_identity(c) for c in DECK["candidates"]]
    assert ids[0] == ids[1] and ids[2] == ids[3] == ids[4]
    assert len({ids[0], ids[2], ids[5], ids[6]}) == 4  # Strike+ is not Strike
    assert distinct_cards(DECK) == 4
    two = [confirm(card(0, "DEFEND_IRONCLAD"), card(1, "STRIKE_IRONCLAD"))]
    two.append(confirm(card(2, "STRIKE_IRONCLAD"), card(3, "DEFEND_IRONCLAD")))
    assert card_identity(two[0]) == card_identity(two[1])  # the same two cards
    enchanted = confirm(card(7, "DEFEND_IRONCLAD", enchantment="Sharp 3"))
    assert card_identity(enchanted) != ids[2]
    skip: dict[str, Any] = {"verb": "cancel", "label": "Skip", "arguments": [], "subject": None}
    assert card_identity(skip) != card_identity({**skip, "label": "Back"})


def pick_chooser(side: int) -> PickPairChooser:
    return PickPairChooser(
        Greedless(),  # type: ignore[arg-type]
        "s",
        pair=("x0", "x1"),
        side=side,
    )


def test_the_two_sides_of_a_pick_pair_pick_different_cards() -> None:
    probabilities = [0.05, 0.05, 0.3, 0.3, 0.2, 0.05, 0.05]
    logs = [math.log(p) for p in probabilities]
    cards = [card_identity(c) for c in DECK["candidates"]]
    second_cards: Counter[str] = Counter()
    for k in range(300):
        drawn, weights = [], []
        for side in (0, 1):
            chooser = pick_chooser(side)
            chooser.pair = (f"p{k}-x0", f"p{k}-x1")
            drawn.append(chooser.select_menu(DECK, logs, f"{CONTRACT}|p{k}-x{side}|0"))
            weights.append(chooser.weight)
        a, b = drawn
        assert cards[a] != cards[b]
        assert weights[0] == weights[1]
        # Side 0's draw is the plain policy's, unchanged.
        assert a == sample(logs, uniform(f"{CONTRACT}|p{k}-x0|0"))
        pa = sum(p for p, c in zip(probabilities, cards, strict=True) if c == cards[a])
        pb = sum(p for p, c in zip(probabilities, cards, strict=True) if c == cards[b])
        assert weights[0] == pytest.approx(1 / (1 / (1 - pa) + 1 / (1 - pb)))
        second_cards[cards[b]] += 1
    # Defends hold 80% of the policy: when side 0 removes a Defend, side 1 removes a card
    # that is not a Defend, never another copy (main-v14 compared Defend with Defend).
    assert len(second_cards) == 4


def test_a_pick_pair_of_unique_cards_matches_an_ordinary_pair() -> None:
    menu = removal(*(confirm(card(i, d)) for i, d in enumerate(("BASH", "ANGER", "CLASH"))))
    logs = [math.log(p) for p in (0.5, 0.3, 0.2)]
    for k in range(50):
        for side in (0, 1):
            greedless: Any = Greedless()
            plain = PairChooser(greedless, "s", pair=(f"q{k}-x0", f"q{k}-x1"), side=side)
            pick = pick_chooser(side)
            pick.pair = (f"q{k}-x0", f"q{k}-x1")
            key = f"{CONTRACT}|q{k}-x{side}|0"
            assert pick.select_menu(menu, logs, key) == plain.select(logs, key)
            assert pick.weight == pytest.approx(plain.weight)


def test_a_menu_of_one_card_is_refused_and_later_draws_are_plain() -> None:
    copies = removal(*(confirm(card(i, "DEFEND_IRONCLAD")) for i in range(3)))
    logs = [math.log(1 / 3)] * 3
    with pytest.raises(ValueError, match="two different cards"):
        pick_chooser(1).select_menu(copies, logs, f"{CONTRACT}|x1|0")
    chooser = pick_chooser(0)
    chooser.select_menu(DECK, [math.log(1 / 7)] * 7, f"{CONTRACT}|x0|0")
    assert chooser.pair is None
    assert chooser.select_menu(copies, logs, "common|3") == sample(logs, uniform("common|3"))


def test_only_declared_pick_pairs_draw_different_cards() -> None:
    def job(branch: dict[str, Any]) -> dict[str, Any]:
        return {"stream": "p-x1", "pair_streams": ["p-x0", "p-x1"], "branch": branch}

    player: Any = Greedless()
    plain = pair_chooser(player, job({"side": 1, "pick": "remove"}), new_guard("v3"))
    distinct = pair_chooser(
        player, job({"side": 1, "pick": "remove", "distinct": True}), new_guard("v3")
    )
    assert type(plain) is PairChooser and type(distinct) is PickPairChooser
    assert distinct.group is None


@pytest.fixture(scope="module")
def player() -> Player:
    return Player(new_model(SMALL, 31))


def test_pick_pairs_answer_identically_on_the_fast_and_original_paths(player: Player) -> None:
    frames = [(copy.deepcopy(DECK), False), (outside("map_navigation", 7, potions=()), False)]
    answers: list[int] = []
    for side in (0, 1):
        job = {
            "stream": f"p-x{side}",
            "pair_streams": ["p-x0", "p-x1"],
            "common_stream": "p-common",
            "branch": {"pair": "p", "side": side, "pick": "remove", "distinct": True},
        }
        ids = ScreenIds(verify=True)
        fast = branch_answer(player, job, new_fast_guard("v3", ids), ids)
        slow = branch_answer(player, job, new_guard("v3"))
        assert isinstance(fast.core, FastCore)
        chosen = lockstep(fast, slow, frames, ids)
        assert isinstance(fast.core.chooser, PickPairChooser)
        assert fast.weight == slow.weight is not None
        answers.append(chosen[0])
    cards = [card_identity(c) for c in DECK["candidates"]]
    assert cards[answers[0]] != cards[answers[1]]


def test_the_fast_trial_copy_knows_the_pick_choosers_fields(player: Player) -> None:
    ids = ScreenIds()
    job = {
        "stream": "p-x1",
        "pair_streams": ["p-x0", "p-x1"],
        "branch": {"pair": "p", "side": 1, "pick": "upgrade", "distinct": True},
    }
    chooser = fast_pair_core(player, job, new_fast_guard("v3", ids), ids).chooser
    assert isinstance(chooser, PickPairChooser)
    copied = trial_copy(chooser)
    assert type(copied) is PickPairChooser and copied.pair == ("p-x0", "p-x1")


# --- sources, plans and the control check -------------------------------------------------


def game_of(steps: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "kind": "run",
        "status": "died",
        "seed": "S1",
        "tag": "t-S1",
        "steps": [{"factors": [(pack(p), 0)], "facts": facts("card_selection")} for p in steps],
    }


def test_distinct_pick_pairs_start_only_at_menus_offering_two_different_cards() -> None:
    copies = removal(*(confirm(card(i, "DEFEND_IRONCLAD")) for i in range(3)))
    upgrade = removal(
        confirm(card(0, "STRIKE_IRONCLAD")),
        confirm(card(1, "STRIKE_IRONCLAD")),
        prompt="Choose a card to Upgrade.",
    )
    game = game_of([DECK, copies, upgrade, copy.deepcopy(DECK)])
    assert [pick_menu(game, t, "remove") for t in range(4)] == [True, True, False, True]
    assert [distinct_pick_menu(game, t, "remove") for t in range(4)] == [True, False, False, True]
    assert not distinct_pick_menu(game, 2, "upgrade")
    plan = {"pick_pairs": {"remove": 3, "upgrade": 1}, "pick_distinct": True}
    sources = select_sources([game], plan, random.Random(4), 1)
    assert sorted(s["index"] for s in sources["branches"]) == [0, 3]
    assert all(s["distinct"] is True for s in sources["branches"])
    assert sources["shortfall"] == {"pick:remove": 1, "pick:upgrade": 1}
    plain = select_sources([game], {"pick_pairs": {"remove": 3}}, random.Random(4), 1)
    assert sorted(s["index"] for s in plain["branches"]) == [0, 1, 3]
    assert not any("distinct" in s for s in plain["branches"])


def test_plans_declare_the_v15_changes_on_top_of_main_v14() -> None:
    v14, v15 = PLANS["main-v14"], PLANS["main-v15"]
    different = {k for k in set(v14) | set(v15) if v14.get(k) != v15.get(k)}
    assert different == {
        "area",
        "train_prefix",
        "continue_from",
        "learning_rate_decay",
        "pick_distinct",
    }
    assert v15["continue_from"] == {"area": "artifacts/entity-learning/main-v14", "round": "latest"}
    # The cosine continues where main-v14 stands instead of restarting.
    assert v15["learning_rate_decay"] == {**v14["learning_rate_decay"], "continue": True}
    control = PLANS["control-v15"]
    assert control["pick_distinct"] and control["continue_from"] == v15["continue_from"]
    assert control["pick_pairs"] == PLANS["control-v14"]["pick_pairs"]
    prefixes = Counter(p.get("train_prefix") for p in PLANS.values())
    assert prefixes[v15["train_prefix"]] == prefixes[control["train_prefix"]] == 1


def test_the_v15_control_check_fails_when_every_pick_pair_compared_copies() -> None:
    plan = {"rounds": 1, "pick_distinct": True}

    def round_(pairs: list[tuple[str, str]]) -> dict[str, Any]:
        return {
            "failed": [
                {"error": "ValueError: A card-pick pair's menu must offer two different cards"}
            ]
            if not pairs
            else [],
            "branches": {
                "by_menu": {"potion_drink": {"compared": 1}, "pick_remove": {"compared": 1}},
                "games": {"hold": {"kept": 1}},
                "compared_pairs": [
                    {"menu": "pick_remove", "better": a, "worse": b, "gap": 0.0} for a, b in pairs
                ],
            },
            "own_fights": {"boss": {"act1": {"fights": 1}}},
        }

    good = control_verdict(plan, {"rounds": [round_([("Confirm Bash", "Confirm Defend")])]})
    assert good["passed"] and good["pick_pairs_with_one_label"] == 0
    copies = control_verdict(plan, {"rounds": [round_([("Confirm Defend", "Confirm Defend")])]})
    assert copies["problems"] == ["every card-pick pair compared two copies of one card"]
    refused = control_verdict(plan, {"rounds": [round_([])]})
    assert refused["problems"][0].startswith("1 games failed in the code")
