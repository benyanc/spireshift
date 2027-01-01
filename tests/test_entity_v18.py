"""main-v18: shop pairs at menus that sell something (two purchases, or buy or not), pairs
at Ancients' offers, more map pairs, a higher pair weight cap and boss practice toward
the Act 2 boss, with the new pair counts live."""

from __future__ import annotations

import copy
import math
import random
import sys
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from spireshift import entity_tuning  # noqa: E402
from spireshift.entity_policy import (  # noqa: E402
    CONTRACT,
    PairChooser,
    pack,
    purchase_answers,
    sample_within,
    uniform,
)
from spireshift.entity_ppo import (  # noqa: E402
    Prepared,
    Settings,
    branch_credit,
    normalized,
    pair_scale,
)
from spireshift.entity_sources import ancient_menu, select_sources, shop_menu  # noqa: E402
from spireshift.entity_training import PLANS, control_verdict  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from test_entity_learning import combat  # noqa: E402
from test_entity_v9 import script  # noqa: E402
from test_entity_v12_inputs import Greedless  # noqa: E402

V18 = Settings(**PLANS["main-v18"]["ppo"])


def shop(*buys: str, removal: bool = True) -> dict[str, Any]:
    """A shop menu: one purchase per entry of ``buys`` (card, relic or potion), the card
    removal, a potion's Use and Discard, and closing the inventory."""
    public = copy.deepcopy(combat(60, 40, 12))
    public["context"]["interaction"]["kind"] = "shop_inventory"
    candidates: list[dict[str, Any]] = [
        {
            "verb": "activate",
            "label": f"Buy {role.title()} {i} for 50 gold",
            "arguments": [],
            "subject": {"public_slot": 30 + i, "role": role, "label": None},
        }
        for i, role in enumerate(buys)
    ]
    if removal:
        candidates.append(
            {
                "verb": "open",
                "label": "Choose a card to remove for 100 gold",
                "arguments": [],
                "subject": {"public_slot": 40, "role": "card_removal", "label": None},
            }
        )
    potion = {"public_slot": 50, "role": "potion", "label": None}
    candidates += [
        {"verb": "use", "label": "Use Fire Potion", "arguments": [], "subject": potion},
        {"verb": "activate", "label": "Discard Fire Potion", "arguments": [], "subject": potion},
        {"verb": "cancel", "label": "Close shop inventory", "arguments": [], "subject": None},
    ]
    public["candidates"] = candidates
    return public


def ancient(options: int, event_id: str = "NEOW") -> dict[str, Any]:
    public = copy.deepcopy(combat(60, 0, 0, floor=1))
    public["context"]["interaction"] = {
        "kind": "event_option",
        "content": {"context": {"ancient": True, "event_id": event_id, "in_dialogue": False}},
    }
    public["candidates"] = [
        {"verb": "choose", "label": f"Option {i}", "arguments": [], "subject": None}
        for i in range(options)
    ]
    return public


def one_step(public: dict[str, Any], kind: str, factors: int = 1) -> dict[str, Any]:
    return {
        "factors": [(pack(public), 0)] * factors,
        "facts": {"kind": kind, "in_fight": False, "act": 1, "floor": 5},
    }


# --- plans --------------------------------------------------------------------------------


def test_main_v18_is_main_v17_with_the_five_changes() -> None:
    v17, v18 = PLANS["main-v17"], PLANS["main-v18"]
    changed = {k for k in {*v17, *v18} if v17.get(k) != v18.get(k)}
    assert changed == {
        "area",
        "train_prefix",
        "continue_from",
        "ppo",
        "branch_points",
        "shop_pairs",
        "ancient_pairs",
        "own_fight_starts",
    }
    assert v18["continue_from"] == {"area": "artifacts/entity-learning/main-v17", "round": "latest"}
    ppo_changed = {k for k in {*v17["ppo"], *v18["ppo"]} if v17["ppo"].get(k) != v18["ppo"].get(k)}
    assert ppo_changed == {"branch_weight_cap"} and V18.branch_weight_cap == 25.0
    points = {k for k in v17["branch_points"] if v17["branch_points"][k] != v18["branch_points"][k]}
    assert points == {"shop_inventory", "map_navigation"}
    assert (v18["branch_points"]["map_navigation"], v18["branch_points"]["shop_inventory"]) == (
        12,
        2,
    )
    assert v18["shop_pairs"] == {"buy": 6, "buy_or_not": 6} and v18["ancient_pairs"] == 4
    assert v18["own_fight_starts"]["boss"] == {"1": 4, "2": 14, "3": 4}
    assert v18["own_fight_starts"]["elite"] == v17["own_fight_starts"]["elite"]
    # The same 256 fixed test games; new training worlds.
    assert v18["development_worlds"] == v17["development_worlds"]
    assert v18["train_prefix"] not in {
        p["train_prefix"] for n, p in PLANS.items() if n != "main-v18"
    }
    control = PLANS["control-v18"]
    assert control["continue_from"] == v18["continue_from"]
    assert control["shop_pairs"] and control["ancient_pairs"]
    assert control["ppo"]["branch_weight_cap"] == 25.0


# --- purchases and shop pairs -------------------------------------------------------------


def test_purchase_answers_are_the_shops_buys_only() -> None:
    assert purchase_answers(shop("card", "relic", "potion")) == (0, 1, 2)
    assert purchase_answers(shop()) == ()
    assert purchase_answers(combat(60, 40, 12)) == ()


def test_a_buy_or_not_pair_buys_on_side_0_and_does_anything_else_on_side_1() -> None:
    public = shop("card", "relic")
    logs = [math.log(p) for p in (0.1, 0.2, 0.3, 0.1, 0.1, 0.2)]
    drawn = []
    for side in (0, 1):
        chooser = PairChooser(
            Greedless(),  # type: ignore[arg-type]
            "s",
            pair=("x0", "x1"),
            side=side,
            group="buy",
        )
        chooser.purchases = purchase_answers(public)
        drawn.append(chooser.select(logs, f"{CONTRACT}|x{side}|0"))
        assert chooser.weight == pytest.approx(0.3)
    assert drawn[0] == sample_within(logs, (0, 1), uniform(f"{CONTRACT}|x0|0"))
    assert drawn[1] == sample_within(logs, (2, 3, 4, 5), uniform(f"{CONTRACT}|x1|0"))


def test_shop_and_ancient_menus_are_chosen_from_public_answers() -> None:
    steps = [
        one_step(shop("card", "potion"), "shop_inventory"),  # both kinds
        one_step(shop("relic"), "shop_inventory"),  # buy or not only
        one_step(shop(removal=False), "shop_inventory"),  # nothing to buy
        one_step(shop("card", "card"), "shop_inventory", factors=2),  # two decisions
        one_step(ancient(3), "event_option"),
        one_step(ancient(1, "DARV"), "event_option"),  # one answer
    ]
    game = {"kind": "run", "status": "died", "seed": "S1", "tag": "t", "steps": steps}
    assert [shop_menu(game, t, "buy") for t in range(4)] == [True, False, False, False]
    assert [shop_menu(game, t, "buy_or_not") for t in range(4)] == [True, True, False, False]
    assert [ancient_menu(game, t) for t in (0, 4, 5)] == [False, True, False]
    plan = {"shop_pairs": {"buy": 2, "buy_or_not": 2}, "ancient_pairs": 2}
    sources = select_sources([game], plan, random.Random(1), 1)
    branches = sources["branches"]
    assert sorted(s["index"] for s in branches if s.get("shop") == "buy") == [0]
    assert sorted(s["index"] for s in branches if s.get("group") == "buy") == [0, 1]
    # Frame index: step 3 answered two native decisions, so step 4 starts at frame 5.
    assert [s["index"] for s in branches if s.get("ancient")] == [5]
    assert sources["shortfall"] == {"shop:buy": 1, "ancient": 1}


def buy_game(hp: int, side: int) -> dict[str, Any]:
    facts = {"floor": 5, "hp": hp, "max_hp": 80, "in_fight": False}
    return {
        "kind": "branch",
        "status": "died",
        "steps": [{"factors": [(pack(shop("card")), 0 if side == 0 else 2)], "facts": facts}],
        "branch": {
            "pair": "b",
            "side": side,
            "group": "buy",
            "menu": "shop_buy_or_not",
            "weight": 0.2,
        },
    }


def test_buy_or_not_pairs_are_credited_against_the_critic_and_scaled_apart() -> None:
    report: dict[str, Any] = {}
    entries = [([Prepared([], 0.0, 0.3)], buy_game(80, s), None, s) for s in (0, 1)]
    a, b = branch_credit(entries, {}, Settings(), report)
    assert a.advantage == pytest.approx(0.2 * (-0.1 - 0.3))
    assert b.advantage == pytest.approx(0.8 * (-0.1 - 0.3))
    assert a.purchase and b.purchase and not a.removal and not a.potion
    assert pair_scale(a) == "purchase"
    row = report["by_menu"]["shop_buy_or_not"]
    assert (row["compared"], row["mean_result_gap"]) == (1, 0.0)
    assert row["group_answer"]["ties"] == 1  # main-v21
    scale = {"purchase": (0.0, 2.0), "branch": (0.0, 1.0)}
    assert normalized(a, scale) == pytest.approx(a.advantage / 2.0)


# --- live settings ------------------------------------------------------------------------


def test_the_new_pair_counts_are_live_and_checked() -> None:
    plan = PLANS["main-v18"]
    values = entity_tuning.defaults(plan, V18, 8e-5, 2.9e-5)
    # main-v19's fields exist only in plans that declare them.
    later = {
        *entity_tuning.V19_FIELDS,
        *entity_tuning.V20_FIELDS,
        *entity_tuning.V21_FIELDS,
        *entity_tuning.V24_FIELDS,
        *entity_tuning.V27_FIELDS,
        *entity_tuning.V28_PLAN,
        *entity_tuning.V30_FIELDS,
        *entity_tuning.V31_FIELDS,
        *entity_tuning.V32_FIELDS,
        *entity_tuning.V33_PLAN,
        *entity_tuning.V34_SETTINGS,
        *entity_tuning.V35_FIELDS,
        *entity_tuning.V36_FIELDS,
        *entity_tuning.V37_FIELDS,
        *entity_tuning.V38_FIELDS,
        *entity_tuning.V39_PLAN,
        *entity_tuning.V40_PLAN,
    }
    assert set(values) == {"schema", *entity_tuning.ALL_FIELDS} - later
    assert values["shop_pairs"] == {"buy": 6, "buy_or_not": 6} and values["ancient_pairs"] == 4
    assert values["branch_weight_cap"] == 25.0
    assert values["branch_points"]["map_navigation"] == 12
    edited = {
        **copy.deepcopy(values),
        "shop_pairs": {"buy": 3, "buy_or_not": 9},
        "ancient_pairs": 2,
    }
    checked, problems = entity_tuning.check(edited, values)
    assert problems == []
    _, tuned = entity_tuning.apply(V18, plan, checked)
    assert tuned["shop_pairs"] == {"buy": 3, "buy_or_not": 9} and tuned["ancient_pairs"] == 2
    bad = {**copy.deepcopy(values), "shop_pairs": {"sell": 1}, "ancient_pairs": -1}
    checked, problems = entity_tuning.check(bad, values)
    assert checked["shop_pairs"] == values["shop_pairs"] and checked["ancient_pairs"] == 4
    assert sorted(p.split(":")[0] for p in problems) == ["ancient_pairs", "shop_pairs"]
    # A main-v17 file has no new fields, and a main-v17 file is still fully valid.
    old = entity_tuning.defaults(
        PLANS["main-v17"], Settings(**PLANS["main-v17"]["ppo"]), 8e-5, 3e-5
    )
    assert not set(entity_tuning.V18_FIELDS) & set(old)
    assert entity_tuning.check(copy.deepcopy(old), old)[1] == []


def test_the_control_check_asks_for_ancient_and_shop_pairs() -> None:
    plan = {"rounds": 1, "shop_pairs": {"buy": 1}, "ancient_pairs": 1}
    round_: dict[str, Any] = {
        "round": 1,
        "branches": {"by_menu": {}},
        "tuning": {"values": {"shop_pairs": {"buy": 1}, "ancient_pairs": 1}},
    }
    problems = control_verdict(plan, {"rounds": [round_]})["problems"]
    assert "no Ancient pair compared" in problems and "no shop purchase pair compared" in problems
    round_["branches"]["by_menu"] = {
        "ancient_event": {"compared": 1},
        "shop_buy_or_not": {"compared": 1},
    }
    problems = control_verdict(plan, {"rounds": [round_]})["problems"]
    assert not any("Ancient" in p or "shop" in p or "pair counts" in p for p in problems)


# --- a round with shop and Ancient pairs ---------------------------------------------------


def v18_script(act: int = 1) -> list[tuple[dict[str, Any], bool]]:
    """test_entity_v9's run with an Ancient's offer first and a shop after each reward."""

    def in_act(public: dict[str, Any]) -> dict[str, Any]:
        public["context"]["persistent"]["run"]["act"] = act
        return public

    out: list[tuple[dict[str, Any], bool]] = [(in_act(ancient(3)), False)]
    for public, fighting in script(act):
        out.append((public, fighting))
        if not fighting and public["context"]["interaction"]["kind"] == "card_reward_selection":
            out.append((in_act(shop("card", "relic")), False))
    return out


def test_rounds_play_shop_and_ancient_pairs(tmp_path: Path, monkeypatch: Any) -> None:
    import test_entity_v9
    from test_entity_learning import fake_trainer
    from test_entity_v9 import own_game

    from spireshift import entity_game
    from spireshift.entity_model import EntityPolicy, ModelConfig

    monkeypatch.setattr(test_entity_v9, "script", v18_script)
    trainer = fake_trainer(
        tmp_path,
        monkeypatch,
        rounds=2,
        overlap=True,
        shop_pairs={"buy": 1, "buy_or_not": 1},
        ancient_pairs=1,
        branch_horizon="run",
        ppo={
            "minibatch_steps": 8,
            "decoupled": True,
            "credit": "two_level",
            "branch_share": 0.1,
            "branch_weight_cap": 25.0,
            "group_weight_cap": 32.0,
        },
    )
    jobs: list[dict[str, Any]] = []

    def game(job: dict[str, Any]) -> dict[str, Any]:
        saved = torch.load(job["model_path"], weights_only=False)
        module = EntityPolicy(ModelConfig(**saved["config"]))
        module.load_state_dict(saved["weights"])
        jobs.append(job)
        return own_game(job, module, saved["model_id"])

    monkeypatch.setattr(entity_game, "episode", game)
    progress = trainer.train()
    menus = sorted({j["branch"]["menu"] for j in jobs if j["kind"] == "branch"})
    assert menus == ["ancient_event", "shop_buy", "shop_buy_or_not"]
    last = progress["rounds"][-1]
    assert set(last["branches"]["by_menu"]) == set(menus)
    stats = last["fit"]["branch"]
    assert stats["purchase_steps"] == 2 and stats["removal_steps"] == 0
