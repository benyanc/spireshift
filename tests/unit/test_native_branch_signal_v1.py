from __future__ import annotations

from typing import Any

from spireshift.native_branch_signal_v1 import PLANS, options, outcome


def frame(family: str, labels: list[str], removal: bool = False) -> dict[str, Any]:
    surface = {"card_removal": {"can_purchase": removal}}
    return {
        "source_family": family,
        "public_input": {
            "candidates": [{"label": label} for label in labels],
            "context": {"interaction": {"content": {"surface": surface}}},
        },
    }


def test_compared_options_follow_the_native_menu() -> None:
    assert options(frame("rest_site", ["Rest", "Smith", "Discard Fire Potion"])) == (
        "rest_site",
        ["Rest", "Smith"],
    )
    assert options(frame("rest_site", ["Rest", "Proceed to map"])) is None
    assert options(frame("card_reward_selection", ["Skip", "Take Anger"])) == (
        "card_reward",
        ["Skip", "Take Anger"],
    )
    shop = ["Buy Anger for 50 gold", "Choose a card to remove for 75 gold", "Close shop inventory"]
    assert options(frame("shop_inventory", shop)) is None
    assert options(frame("shop_inventory", shop, removal=True)) == (
        "shop_removal",
        ["Choose a card to remove for 75 gold", "Close shop inventory"],
    )


def test_act_clear_dominates_floor_and_hp() -> None:
    cleared = {"act1_clear": True, "floor": 18, "hp": 1}
    deeper = {"act1_clear": False, "floor": 17, "hp": 80}
    assert outcome(cleared) > outcome(deeper)
    assert outcome({"act1_clear": False, "floor": 9, "hp": 5}) > outcome(
        {"act1_clear": False, "floor": 9, "hp": 0}
    )


def test_plans_use_fresh_declared_worlds() -> None:
    worlds = [w for plan in PLANS.values() for w in plan["worlds"]]
    assert len(worlds) == len(set(worlds))
    assert all(w.startswith("SP1RESH1FTA8PBR") for w in worlds)
