from __future__ import annotations

from typing import Any

from spireshift.native_lookahead_control_v1 import PLANS
from spireshift.native_lookahead_diagnostic_v1 import fight_step


def public(kind: str, context_kind: str | None, floor: int = 3) -> dict[str, Any]:
    context = {} if context_kind is None else {"kind": context_kind}
    return {
        "context": {
            "persistent": {"run": {"act": 1, "floor": floor, "act_definition_id": "ACT_1"}},
            "interaction": {"kind": kind, "content": {"context": context}},
        }
    }


def test_fight_boundaries_follow_public_combat_ownership() -> None:
    inside, here = fight_step(public("combat_turn", "combat"), False, None)
    assert inside and here == (1, 3, "ACT_1")
    # A card selector owned by the same combat stays inside the fight.
    assert fight_step(public("card_selection", "combat"), True, here)[0]
    # The same selector outside a fight, or in another room, does not start one.
    assert not fight_step(public("card_selection", "combat"), False, None)[0]
    assert not fight_step(public("card_selection", "combat", 4), True, here)[0]
    assert not fight_step(public("reward_claim", "rewards"), True, here)[0]


def test_panel_uses_fresh_declared_worlds_only() -> None:
    worlds = [w for plan in PLANS.values() for w in plan["worlds"]]
    assert len(worlds) == len(set(worlds))
    assert all(w.startswith("SP1RESH1FTA8LKA") for w in worlds)
    assert PLANS["panel"]["samples"] == 8


def test_turn_search_ranks_survival_then_damage() -> None:
    from spireshift.native_lookahead_control_v2 import PLANS as TURN_PLANS
    from spireshift.native_lookahead_diagnostic_v2 import combat_round, enemy_hp, key, score

    def result(sample: int, alive: bool, hp: int, left: int | None, last: int) -> dict[str, Any]:
        return {
            "sample": sample,
            "alive": alive,
            "hp": hp,
            "enemy_hp_left": left,
            "last_round": last,
        }

    ranked = sorted(
        [
            result(0, False, 0, 40, 6),
            result(1, False, 0, 10, 4),
            result(2, True, 5, 0, 7),
            result(3, True, 30, 0, 9),
        ],
        key=score,
        reverse=True,
    )
    assert [r["sample"] for r in ranked] == [3, 2, 1, 0]
    assert key(5, None) == "f005" and key(5, 3) == "f005r03"
    turn = public("combat_turn", "combat")
    turn["context"]["interaction"]["content"]["context"].update(
        round=2, enemies=[{"hp": 12}, {"hp": 999_999_999}, {"hp": 0}]
    )
    assert combat_round(turn) == 2 and enemy_hp(turn) == 12
    assert combat_round(public("card_selection", "combat")) is None
    assert TURN_PLANS["panel"]["worlds"] == PLANS["panel"]["worlds"]
