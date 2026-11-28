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
