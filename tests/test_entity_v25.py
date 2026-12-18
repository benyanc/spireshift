"""main-v25: pairs that compare real choices, three-way rest and removal pairs, per-type
pair weights (docs/entity-learning-v25.md)."""

from __future__ import annotations

import copy
import math
import sys
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from spireshift import entity_ppo, entity_tuning  # noqa: E402
from spireshift.entity_game import pair_report, recorded_steps  # noqa: E402
from spireshift.entity_model import new_model  # noqa: E402
from spireshift.entity_policy import (  # noqa: E402
    Chooser,
    PairChooser,
    PickPairChooser,
    Player,
    Step,
    closed_weight,
    pack,
    pair_chooser,
    restricted_probs,
)
from spireshift.entity_ppo import Prepared, Settings, branch_credit, fit, prepare  # noqa: E402
from spireshift.entity_sources import real_card_menu  # noqa: E402
from spireshift.entity_training import (  # noqa: E402
    PLANS,
    control_verdict,
    fight_entry_hp,
    v25_problems,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from test_entity_learning import SMALL  # noqa: E402
from test_entity_v9 import branch_episode, recorded_run  # noqa: E402
from test_entity_v19 import rest_site  # noqa: E402

V24 = Settings(**PLANS["main-v24"]["ppo"])
V25 = Settings(**PLANS["main-v25"]["ppo"])

REMOVE, BUY_A, BUY_B, CLOSE = 0, 1, 2, 3
CANCEL, CARD_A, CARD_B, CARD_C = 0, 1, 2, 3


def shop() -> dict[str, Any]:
    public = copy.deepcopy(rest_site())
    public["context"]["interaction"] = {"kind": "shop_inventory", "content": {}}
    public["candidates"] = [
        {
            "verb": "activate",
            "label": "Remove a card",
            "arguments": [],
            "subject": {"role": "card_removal"},
        },
        {
            "verb": "buy",
            "label": "Buy Inflame for 50 gold",
            "arguments": [],
            "subject": {"role": "card"},
        },
        {
            "verb": "buy",
            "label": "Buy Shrug It Off for 60 gold",
            "arguments": [],
            "subject": {"role": "card"},
        },
        {"verb": "close", "label": "Close", "arguments": [], "subject": None},
    ]
    return public


def card_menu() -> dict[str, Any]:
    public = copy.deepcopy(rest_site())
    public["context"]["interaction"] = {"kind": "card_selection", "content": {}}
    public["candidates"] = [
        {"verb": verb, "label": label, "arguments": [], "subject": None}
        for verb, label in (
            ("cancel", "Cancel"),
            ("confirm", "Confirm Strike"),
            ("confirm", "Confirm Defend"),
            ("confirm", "Confirm Bash"),
        )
    ]
    return public


SHOP_LOGS = [math.log(p) for p in (0.05, 0.1, 0.05, 0.8)]  # mostly closes
CARD_LOGS = [math.log(p) for p in (0.94, 0.03, 0.02, 0.01)]  # mostly cancels
REST_LOGS = [math.log(0.5), math.log(0.5)]


class ByMenu:
    """A sampled player that mostly backs out: closes shops, cancels card menus."""

    greedy = False
    model_id = "m"

    def encode(self, public: dict[str, Any]) -> Any:
        return public["context"]["interaction"]["kind"]

    def score(self, encoded: Any) -> tuple[list[float], list[float]]:
        logs = {"shop_inventory": SHOP_LOGS, "card_selection": CARD_LOGS}.get(encoded, REST_LOGS)
        return list(logs), [0.1]


def side(cls: type[PairChooser], stream: str, n: int, **extra: Any) -> PairChooser:
    pair = (f"x0-{n}", f"x1-{n}")
    return cls(ByMenu(), stream, pair=pair, **extra)  # type: ignore[arg-type]


def to_common(chooser: Chooser, common: str) -> None:
    """What BranchAnswer does after the first answer: every later draw is shared."""
    chooser.seed, chooser.draws = common, 0


# --- plans --------------------------------------------------------------------------------


def side_games(plan: dict[str, Any]) -> int:
    """Side games a full round declares (potion pairs play their replays; three-way
    pairs three sides)."""
    replays = int(plan.get("potion_replays") or 1)
    three = set(plan.get("three_way") or ())
    pairs = sum(plan["branch_points"].values()) + sum(plan["pick_pairs"].values())
    pairs += sum(plan["shop_pairs"].values()) + plan["ancient_pairs"] + plan["skip_pairs"]
    games = 2 * pairs + 2 * replays * sum(plan["potion_pairs"].values())
    games += (3 if "rest" in three else 2) * plan["rest_pairs"]
    games += (3 if "remove" in three else 2) * plan["removal_pairs"]
    return int(games)


def test_main_v25_is_main_v24_with_the_eleven_changes() -> None:
    v24, v25 = PLANS["main-v24"], PLANS["main-v25"]
    changed = {k for k in {*v24, *v25} if v24.get(k) != v25.get(k)}
    assert changed == {
        "area",
        "train_prefix",
        "continue_from",
        "ppo",
        "finish_removals",
        "real_card_pairs",
        "buy_vs_buy",
        "three_way",
        "rest_pair_hp",
        "branch_points",
        "potion_pairs",
        "skip_pairs",
        "rest_pairs",
        "removal_pairs",
        "own_fight_starts",
    }
    assert v25["continue_from"] == {"area": "artifacts/entity-learning/main-v24", "round": "latest"}
    ppo = {k for k in {*v24["ppo"], *v25["ppo"]} if v24["ppo"].get(k) != v25["ppo"].get(k)}
    assert ppo == {"type_weights"} and V25.type_weights and not V24.type_weights
    # The learning rate, pair share and scoring are unchanged.
    assert v25["live_tuning"] == v24["live_tuning"]
    assert v25["two_point_pairs"] == v24["two_point_pairs"]
    assert V25.two_point_split == V24.two_point_split == 0.5
    assert V25.branch_share == V24.branch_share == 0.3
    assert v25["save_starts"] and v25["smith_commit"]
    # Rest and removal comparisons about 4x (each three-way pair compares its group and
    # two cards), for about the same number of side games.
    assert (v24["rest_pairs"], v25["rest_pairs"]) == (8, 16)
    assert (v24["removal_pairs"], v25["removal_pairs"]) == (16, 32)
    assert v25["rest_pair_hp"] == 0.7
    assert abs(side_games(v25) - side_games(v24)) <= 0.02 * side_games(v24)
    # Act 3 boss practice from Act 1's.
    boss24, boss25 = v24["own_fight_starts"]["boss"], v25["own_fight_starts"]["boss"]
    assert boss24 == {"1": 3, "2": 18, "3": 3} and boss25 == {"1": 2, "2": 18, "3": 5}
    prefixes = [p["train_prefix"] for p in PLANS.values()]
    assert prefixes.count(v25["train_prefix"]) == 1
    control = PLANS["control-v25"]
    assert prefixes.count(control["train_prefix"]) == 1
    assert control["continue_from"] == v25["continue_from"]
    assert control["three_way"] == v25["three_way"] and control["ppo"]["type_weights"]
    for plan in (v25, control):
        values = entity_tuning.defaults(plan, Settings(**plan["ppo"]), 7.5e-5, 1.5e-5)
        assert values["rest_pairs"] == plan["rest_pairs"]


# --- choosers -----------------------------------------------------------------------------


def test_a_removal_pair_side_finishes_its_removal() -> None:
    for n in range(30):
        chooser = side(PairChooser, f"x0-{n}", n, side=0, group="remove", commit_removal=True)
        assert chooser(shop())["effective_action_index"] == REMOVE
        to_common(chooser, f"c-{n}")
        answer = chooser(card_menu())
        assert answer["effective_action_index"] in (CARD_A, CARD_B, CARD_C)
        assert chooser.finished is True and not chooser.upgrading
    # The other side never removes; without the commitment the removal side backs out.
    plain = [side(PairChooser, f"x0-{n}", n, side=0, group="remove") for n in range(30)]
    cancelled = 0
    for n, chooser in enumerate(plain):
        chooser(shop())
        to_common(chooser, f"c-{n}")
        cancelled += chooser(card_menu())["effective_action_index"] == CANCEL
    assert cancelled > 20


def three_way(n: int) -> tuple[PairChooser, PairChooser, PairChooser, int, int, int]:
    sides = [
        side(PairChooser, stream, n, side=s, group="remove", commit_removal=True, partner=0)
        for s, stream in ((0, f"x0-{n}"), (1, f"x1-{n}"), (2, f"x2-{n}"))
    ]
    firsts = [c(shop())["effective_action_index"] for c in sides]
    for c in sides:
        to_common(c, f"c-{n}")
    picks = [sides[s](card_menu())["effective_action_index"] for s in (0, 2)]
    return sides[0], sides[1], sides[2], firsts[0], firsts[1], picks[0] * 10 + picks[1]


def test_a_three_way_removal_pair_removes_two_different_cards() -> None:
    for n in range(40):
        partner, other, twin, *_ = three_way(n)
        # Side 2 repeats the removal; side 1 does something else.
        assert partner.weight == other.weight == twin.weight == pytest.approx(0.05)
        assert partner.pick_draw == twin.pick_draw == 0
        assert partner.pick_answer != twin.pick_answer
        assert {partner.pick_answer, twin.pick_answer} <= {CARD_A, CARD_B, CARD_C}
        assert partner.finished and twin.finished and other.finished is None
        assert partner.pick_weight == twin.pick_weight
        assert partner.pick_prob == twin.pick_prob
        probs = restricted_probs(CARD_LOGS, (CARD_A, CARD_B, CARD_C))
        a, b = partner.pick_answer, twin.pick_answer
        assert a is not None and b is not None
        assert partner.pick_prob == pytest.approx(probs[a])
        assert partner.pick_weight == pytest.approx(closed_weight(probs[a], probs[b]))
        assert other.pick_draw is None


def test_the_partners_card_is_the_policys_draw() -> None:
    picks = [three_way(n)[0].pick_answer for n in range(400)]
    share = sum(p == CARD_A for p in picks) / len(picks)
    assert share == pytest.approx(0.5, abs=0.08)  # 0.03 / (0.03 + 0.02 + 0.01)


def test_a_three_way_campfire_pair_smiths_two_different_cards() -> None:
    for n in range(20):
        sides = [
            side(PairChooser, f"x{s}-{n}", n, side=s, group="rest", commit_upgrade=True, partner=1)
            for s in (0, 1, 2)
        ]
        firsts = [c(rest_site())["effective_action_index"] for c in sides]
        assert firsts == [0, 1, 1]  # Rest, Smith, Smith
        for c in sides:
            to_common(c, f"c-{n}")
        cards = [sides[s](card_menu())["effective_action_index"] for s in (1, 2)]
        assert cards[0] != cards[1] and CANCEL not in cards
        assert sides[0].upgrading is False and sides[0].pick_draw is None


def test_card_pairs_compare_two_real_cards() -> None:
    for n in range(40):
        answers = []
        for s in (0, 1):
            chooser = side(PickPairChooser, f"x{s}-{n}", n, side=s, no_cancel=True)
            answers.append(chooser(card_menu())["effective_action_index"])
        assert CANCEL not in answers and answers[0] != answers[1]
        probs = restricted_probs(CARD_LOGS, (CARD_A, CARD_B, CARD_C))
        assert chooser.weight == pytest.approx(closed_weight(probs[answers[0]], probs[answers[1]]))
    # Without the flag a pick pair still draws its cancel side (main-v15).
    cancels = 0
    for n in range(40):
        chooser = side(PickPairChooser, f"x0-{n}", n, side=0)
        cancels += chooser(card_menu())["effective_action_index"] == CANCEL
    assert cancels > 30


def test_shop_buy_pairs_compare_two_purchases() -> None:
    for n in range(30):
        answers = [
            side(PairChooser, f"x{s}-{n}", n, side=s, among="buy")(shop())["effective_action_index"]
            for s in (0, 1)
        ]
        assert sorted(answers) == [BUY_A, BUY_B]
    closes = sum(
        side(PairChooser, f"x0-{n}", n, side=0)(shop())["effective_action_index"] == CLOSE
        for n in range(30)
    )
    assert closes > 15


def test_the_recorded_probability_of_a_pair_draw_is_the_policys() -> None:
    chooser = side(PairChooser, "x0-1", 1, side=0, among="buy")
    answer = chooser(shop())
    assert answer["log_probability"] == pytest.approx(SHOP_LOGS[answer["effective_action_index"]])


def test_a_training_run_finishes_a_removal_it_takes() -> None:
    taken = 0
    for n in range(200):
        chooser = Chooser(ByMenu(), f"run-{n}", explore_removal=0.3, finish_removal=True)  # type: ignore[arg-type]
        if chooser(shop())["effective_action_index"] != REMOVE:
            assert not chooser.removing
            continue
        taken += 1
        assert chooser.removing
        answer = chooser(card_menu())
        assert answer["effective_action_index"] != CANCEL and not chooser.removing
        probs = restricted_probs(CARD_LOGS, (CARD_A, CARD_B, CARD_C))
        assert math.exp(answer["log_probability"]) == pytest.approx(
            probs[answer["effective_action_index"]]
        )
    assert taken > 30


def test_branch_jobs_carry_the_flags() -> None:
    job: dict[str, Any] = {
        "stream": "x2",
        "pair_streams": ["x0", "x1"],
        "branch": {"side": 2, "group": "remove", "commit_removal": True, "partner": 0},
    }
    chooser = pair_chooser(ByMenu(), job, None)  # type: ignore[arg-type]
    assert chooser.commit_removal and chooser.partner == 0 and chooser.side == 2
    job["branch"] = {"side": 0, "card_pick": True, "distinct": True, "no_cancel": True}
    picker = pair_chooser(ByMenu(), job, None)  # type: ignore[arg-type]
    assert isinstance(picker, PickPairChooser) and picker.no_cancel
    job["branch"] = {"side": 1, "among": "buy"}
    assert pair_chooser(ByMenu(), job, None).among == "buy"  # type: ignore[arg-type]


def test_a_side_reports_its_pick_and_follow_through() -> None:
    partner, _, twin, *_ = three_way(3)

    class Answer:
        def __init__(self, chooser: PairChooser) -> None:
            self.core = type("Core", (), {"chooser": chooser})()

    def steps(pick: int) -> list[Step]:
        return [
            Step([(b"shop", REMOVE)], 0.0, 0.0, {"floor": 1}),
            Step([(b"cards", pick)], 0.0, 0.0, {"floor": 1}),
            Step([(b"map", 0)], 0.0, 0.0, {"floor": 2}),
        ]

    assert partner.pick_answer is not None
    report = pair_report(Answer(partner), steps(partner.pick_answer))  # type: ignore[arg-type]
    assert report["follow_through"] == "finished"
    assert report["pick"]["step"] == 1 and report["pick"]["card"].startswith("Confirm")
    # A pick the steps do not show (another answer there) is not used.
    wrong = pair_report(Answer(twin), steps(CANCEL))  # type: ignore[arg-type]
    assert wrong["pick"]["step"] is None
    kept = recorded_steps(steps(partner.pick_answer), "branch", 1)
    assert "factors" in kept[0] and "factors" in kept[1] and "factors" not in kept[2]


# --- credit ---------------------------------------------------------------------------------


def episode(
    pair: str, side_: int, answer: int, result: float, weight: float, **extra: Any
) -> dict[str, Any]:
    menu = shop()
    steps: list[dict[str, Any]] = [
        {"factors": [(pack(menu), answer)], "facts": {"in_fight": False}}
    ]
    pick = extra.pop("pick", None)
    if pick is not None:
        steps.append({"factors": [(pack(card_menu()), pick[0])], "facts": {}})
        extra["pick"] = {"step": 1, "card": f"card{pick[0]}", "weight": pick[1], "prob": pick[2]}
    return {
        "kind": "branch",
        "status": "died",
        "r": result,
        "steps": steps,
        "branch": {
            "pair": pair,
            "side": side_,
            "weight": weight,
            "menu": "removal",
            "group": "remove",
            "partner": 0,
        },
        **extra,
    }


def test_three_way_credit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(entity_ppo, "episode_rewards", lambda e, *a, **k: [e["r"]])
    g, w, q = 0.2, 0.4, 0.6
    rp, ro, rt = 1.0, 0.3, 0.5
    episodes = [
        episode("p", 0, REMOVE, rp, g, pick=(CARD_A, w, q), follow_through="finished"),
        episode("p", 1, CLOSE, ro, g),
        episode("p", 2, REMOVE, rt, g, pick=(CARD_B, w, q), follow_through="finished"),
    ]
    value = 0.25
    entries = []
    for i, e in enumerate(episodes):
        n = 2 if e.get("pick") else 1
        entries.append(([Prepared([], 0.0, value) for _ in range(n)], e, None, i))
    report: dict[str, Any] = {}
    out = branch_credit(entries, {}, V25, report)
    first_p, first_o, first_t = entries[0][0][0], entries[1][0][0], entries[2][0][0]
    card_p, card_t = entries[0][0][1], entries[2][0][1]
    assert len(out) == 5 and set(map(id, out)) == set(
        map(id, (first_p, first_o, first_t, card_p, card_t))
    )
    # The removal's result is q R_A + (1 - q) R_B, split over the two removal steps.
    assert first_p.advantage == pytest.approx(g * q * (rp - value))
    assert first_t.advantage == pytest.approx(g * (1 - q) * (rt - value))
    assert first_o.advantage == pytest.approx((1 - g) * (ro - value))
    assert first_p.removal and first_t.removal and first_o.removal
    # The two cards form a pair of their own.
    assert (
        card_p.advantage == pytest.approx(w * (rp - rt)) and card_t.advantage == -card_p.advantage
    )
    assert not card_p.removal and card_p.branch and card_p.value_mask == 0.0
    assert {first_p.pair_type, card_p.pair_type} == {"removal", "removal:card"}
    assert report["three_way"] == {"pairs": 1, "card_pairs": 1}
    assert report["follow_through"] == {"removal": {"finished": 2}}
    assert report["by_menu"]["removal:card"]["compared"] == 1
    signed = report["by_menu"]["removal"]["group_answer"]["mean_signed_gap"]
    assert signed == pytest.approx(q * rp + (1 - q) * rt - ro, abs=1e-5)
    # Without side 2 the pair is an ordinary removal pair.
    entries = [([Prepared([], 0.0, value)], e, None, i) for i, e in enumerate(episodes[:2])]
    lone = branch_credit(entries, {}, V25, {})
    assert lone[0].advantage == pytest.approx(g * (rp - value))


def test_prepare_learns_the_card_step(monkeypatch: pytest.MonkeyPatch) -> None:
    model = new_model(SMALL, 31)
    player = Player(model)
    pairs = [branch_episode(player, s, "p0", "died") for s in (0, 1)]
    pairs.append(copy.deepcopy(pairs[0]))
    whole = copy.deepcopy(pairs[0]["steps"][0])
    for e, s in zip(pairs, (0, 1, 2), strict=True):
        e["branch"].update(side=s, menu="removal", group="remove", partner=0)
        e["steps"] = [e["steps"][0], whole]
    pairs[2]["steps"][1] = copy.deepcopy(whole)
    pairs[2]["steps"][1]["factors"] = [(whole["factors"][0][0], 1 - whole["factors"][0][1])]
    for e in (pairs[0], pairs[2]):
        e["pick"] = {"step": 1, "card": "c", "weight": 0.3, "prob": 0.5}
    settings = Settings(credit="two_level", branch_share=0.3, type_weights=True)
    report: dict[str, Any] = {}
    steps = prepare(pairs, lambda items: [0.0] * len(items), settings, report=report)
    assert report["three_way"]["pairs"] == 1
    assert sorted(s.pair_type for s in steps) == [
        "removal",
        "removal",
        "removal",
        "removal:card",
        "removal:card",
    ]


def test_each_pair_type_gets_its_own_share() -> None:
    model = new_model(SMALL, 28)
    player = Player(model)
    runs = [recorded_run(player, f"W{i}") for i in range(3)]
    pairs = []
    for i in range(6):
        for s in (0, 1):
            e = branch_episode(player, s, f"p{i}", "horizon")
            e["branch"]["menu"] = "common" if i < 5 else "rare"
            pairs.append(e)
    settings = Settings(
        credit="two_level",
        branch_share=0.3,
        branch_weight_cap=64.0,
        minibatch_steps=8,
        type_weights=True,
    )
    from spireshift.entity_ppo import value_function

    steps = prepare(runs + pairs, value_function(model, torch.device("cpu")), settings)
    ema = new_model(SMALL, 28)
    ema.load_state_dict(model.state_dict())
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    work = fit(model, ema, optimizer, steps, settings, torch.device("cpu"), seed=3)
    types = work["branch"]["types"]
    assert set(types) <= {"common", "rare"}
    paired = [s for s in steps if s.branch]
    ordinary = sum(s.big_picture and not s.branch for s in steps)
    budget = 0.3 / 0.7 * ordinary
    for name, row in types.items():
        n = sum(s.pair_type == name for s in paired)
        assert row["steps"] == n
        assert row["weight"] == pytest.approx(min(64.0, budget / (len(types) * n)), abs=1e-3)
    if len(types) == 2 and types["rare"]["weight"] < 64.0:
        # Uncapped, each type takes the same share whatever its number of steps.
        assert types["rare"]["share_of_big_picture_loss"] == pytest.approx(
            types["common"]["share_of_big_picture_loss"], abs=2e-4
        )


# --- sources and reports ------------------------------------------------------------------


def test_card_pairs_start_only_where_two_real_cards_are_offered() -> None:
    def game(public: dict[str, Any]) -> dict[str, Any]:
        return {"steps": [{"factors": [(pack(public), 0)], "facts": {}}]}

    assert real_card_menu(game(card_menu()), 0)
    one = card_menu()
    one["candidates"] = one["candidates"][:2]  # Cancel and one card
    assert not real_card_menu(game(one), 0)
    prompt = card_menu()
    prompt["context"]["interaction"]["prompt"] = "Choose a card to Remove."
    assert real_card_menu(game(prompt), 0, "remove")
    assert not real_card_menu(game(prompt), 0, "upgrade")


def test_hp_at_fight_starts_is_reported() -> None:
    runs = [
        {
            "fights": [
                {"act": 2, "type": "monster", "hp_start": 30, "max_hp_start": 90},
                {"act": 2, "type": "monster", "hp_start": 60, "max_hp_start": 90},
                {"act": 1, "type": "boss", "hp_start": 45, "max_hp_start": 90},
                {"act": 1, "type": "elite", "hp_start": 45},
            ]
        }
    ]
    assert fight_entry_hp(runs) == {
        "act1:boss": {"fights": 1, "mean_hp_fraction": 0.5},
        "act2:monster": {"fights": 2, "mean_hp_fraction": 0.5},
    }


def test_the_control_check_asks_for_the_v25_changes() -> None:
    good: dict[str, Any] = {
        "round": 1,
        "branches": {
            "by_menu": {"removal:card": {"compared": 1}},
            "follow_through": {"removal": {"finished": 2}},
            "compared_pairs": [
                {"menu": "pick_remove", "better": "Confirm Strike", "worse": "Confirm Bash"}
            ],
        },
        "runs": {"deck": {"fight_entry_hp": {"act1:monster": {}}}},
    }
    assert v25_problems([good], good) == []
    bad = copy.deepcopy(good)
    bad["branches"] = {
        "follow_through": {"removal": {"finished": 1, "unfinished": 1}},
        "compared_pairs": [{"menu": "shop_buy", "better": "Close", "worse": "Buy Inflame"}],
    }
    bad["runs"] = {}
    problems = v25_problems([bad], bad)
    assert "no three-way pair compared two cards" in problems
    assert "1 committed pair sides did not finish" in problems
    assert "1 card or shop pairs had a cancel or close side" in problems
    assert "no HP at fight starts reported" in problems
    plan: dict[str, Any] = {"rounds": 1, "three_way": ["remove"]}
    verdict = control_verdict(plan, {"rounds": [bad]})
    assert "no three-way pair compared two cards" in verdict["problems"]


def test_a_card_answered_then_closed_counts_as_finished() -> None:
    select = card_menu()
    for c in select["candidates"][1:]:
        c["verb"] = "select"
    chooser = side(PickPairChooser, "x0-5", 5, side=0, no_cancel=True)
    assert chooser(select)["effective_action_index"] != CANCEL
    assert chooser.upgrading and chooser.finished is False
    assert chooser.restricted(rest_site()) is None  # the card menu closed by itself
    assert chooser.finished is True and not chooser.upgrading
    # A committed Smith whose card menu never came stays unfinished.
    smith = side(PairChooser, "x1-5", 5, side=1, group="rest", commit_upgrade=True)
    smith(rest_site())
    assert smith.restricted(rest_site()) is None and smith.finished is False
