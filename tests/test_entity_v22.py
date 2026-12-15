"""main-v22: every pair outside fights scored at two points, more Ancient offer pairs,
no boss-relic branch points, and the card the Smith side upgraded
(docs/entity-learning-v22.md)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("torch")

from spireshift import entity_tuning  # noqa: E402
from spireshift.entity_game import upgraded_card  # noqa: E402
from spireshift.entity_ppo import Prepared, Settings, branch_credit  # noqa: E402
from spireshift.entity_training import PLANS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from test_entity_v19 import rest_side  # noqa: E402

V21 = Settings(**PLANS["main-v21"]["ppo"])
V22 = Settings(**PLANS["main-v22"]["ppo"])
# Menus whose pairs main-v21 played to the game's end and scored there alone.
RUN_END = {"event_option", "map_navigation", "reward_claim", "shop_inventory"}


def test_main_v22_is_main_v21_with_the_approved_changes() -> None:
    v21, v22 = PLANS["main-v21"], PLANS["main-v22"]
    changed = {k for k in {*v21, *v22} if v21.get(k) != v22.get(k)}
    assert changed == {
        "area",
        "train_prefix",
        "continue_from",
        "live_tuning",
        "scored_pairs",
        "two_point_pairs",
        "branch_points",
        "ancient_pairs",
    }
    assert v22["continue_from"] == {"area": "artifacts/entity-learning/main-v21", "round": "latest"}
    # Learning and randomness are unchanged.
    assert v22["ppo"] == v21["ppo"] and V22 == V21
    assert v22["explore_removal"] == v21["explore_removal"]
    assert v22["boss_temperature"] == v21["boss_temperature"]
    # 1 and 2: every pair menu outside fights is scored at two points; none at the mark
    # alone. The boss-relic menu is gone.
    assert v22["scored_pairs"] == []
    two = set(v22["two_point_pairs"])
    assert two == ({*v21["two_point_pairs"], *v21["scored_pairs"]} - {"relic_choice"}) | RUN_END
    assert two <= entity_tuning.SCORED_MENUS
    assert {"pick_upgrade", "pick_remove", "removal", "ancient_event", "shop_buy"} <= two
    # 3: three times the Ancient offer pairs; no boss-relic branch points.
    assert (v21["ancient_pairs"], v22["ancient_pairs"]) == (4, 12)
    assert "relic_choice" not in v22["branch_points"]
    assert v22["branch_points"] == {
        k: v for k, v in v21["branch_points"].items() if k != "relic_choice"
    }
    prefixes = [p["train_prefix"] for p in PLANS.values()]
    assert prefixes.count(v22["train_prefix"]) == 1
    assert prefixes.count(PLANS["control-v22"]["train_prefix"]) == 1
    control = PLANS["control-v22"]
    assert control["continue_from"] == v22["continue_from"]
    assert control["two_point_pairs"] == v22["two_point_pairs"]
    assert control["scored_pairs"] == [] and control["game_journal"]


def test_the_learning_rate_continues_held_at_main_v21s_rate() -> None:
    plan = PLANS["main-v22"]
    values = entity_tuning.defaults(plan, V22, 7.5e-5, 1.5e-5)
    assert values["learning_rate"] == {"start": 7.5e-5, "rounds": 40, "floor": 5e-5, "hold": True}
    rate, state = entity_tuning.schedule_rate(values["learning_rate"], None, 1, None)
    assert rate == pytest.approx(7.5e-5)
    later, _ = entity_tuning.schedule_rate(values["learning_rate"], state, 30, rate)
    assert later == pytest.approx(7.5e-5)
    assert values["scored_pairs"] == [] and values["ancient_pairs"] == 12
    assert values["two_point_pairs"] == sorted(plan["two_point_pairs"])
    assert "relic_choice" not in values["branch_points"]
    # The file a run writes passes its own check.
    assert entity_tuning.check(values, values)[1] == []


def candidate(verb: str, label: str) -> dict[str, Any]:
    return {"verb": verb, "label": label}


def test_the_upgraded_card_is_named_by_its_confirm_or_selection() -> None:
    public = {
        "candidates": [
            candidate("cancel", "Cancel selection"),
            candidate("confirm", "Confirm Inflame"),
            candidate("select", "Select Uppercut"),
            candidate("confirm", "Confirm"),
        ]
    }
    assert upgraded_card(public, 1, None) == ("Inflame", None)
    assert upgraded_card(public, 0, None) == ("cancel", None)
    # A selection is remembered until its bare confirm names nothing.
    assert upgraded_card(public, 2, None) == (None, "Uppercut")
    assert upgraded_card(public, 3, "Uppercut") == ("Uppercut", "Uppercut")


def test_smith_or_rest_pairs_report_the_upgraded_card() -> None:
    games = [rest_side(70, 0), rest_side(70, 1)]  # side 0 rests, side 1 smiths
    games[1]["steps"].append({"facts": {"floor": 9, "hp": 70, "max_hp": 80, "in_fight": False}})
    games[1]["smith_card"] = "Inflame"
    report: dict[str, Any] = {}
    entries = [([Prepared([], 0.0, 0.2)], g, None, s) for s, g in enumerate(games)]
    branch_credit(entries, {}, V22, report)
    (pair,) = report["compared_pairs"]
    assert pair["smith_card"] == "Inflame" and pair["better"] == "Smith"
    cards = report["by_menu"]["rest_or_smith"]["smith_cards"]
    assert cards == {"Inflame": {"smith_better": 1, "other_better": 0, "ties": 0}}
    # Games from before main-v22 carry no card: the report is unchanged.
    del games[1]["smith_card"]
    report = {}
    branch_credit(entries, {}, V22, report)
    assert "smith_card" not in report["compared_pairs"][0]
    assert "smith_cards" not in report["by_menu"]["rest_or_smith"]
