from __future__ import annotations

from typing import Any

import pytest

from spireshift.entity_official_compare_v1 import (
    CheckedPolicy,
    StopRule,
    fight_windows,
    select_cases,
    summarize,
)

RULE = {
    "boss_wins_per_boss": 2,
    "boss_losses_per_boss": 1,
    "elite_encounters": 2,
    "maximum_cases": 9,
}


def fight(kind: str, enemies: list[str], won: bool | None, floor: int = 17) -> dict[str, Any]:
    return {"type": kind, "enemies": enemies, "won": won, "floor": floor}


def row(
    n: int, status: str, fights: list[dict[str, Any]], reproduced: bool = True
) -> dict[str, Any]:
    return {
        "seed": f"SP1RESH1FTA8ED{n:04d}",
        "status": status,
        "fights": fights,
        "reproduced": reproduced,
    }


def public(
    kind: str = "map",
    act: int = 1,
    floor: int = 1,
    encounter: str | None = None,
    enemies: list[dict[str, Any]] | None = None,
    hp: int = 70,
) -> dict[str, Any]:
    inner: dict[str, Any] = {}
    if encounter:
        inner = {
            "encounter_type": encounter,
            "round": 1,
            "player": {"block": 0, "energy": 3},
            "enemies": enemies or [{"definition_id": "BOSS", "hp": 100, "block": 0}],
        }
    return {
        "context": {
            "persistent": {"run": {"act": act, "floor": floor}, "player": {"hp": hp, "max_hp": 80}},
            "interaction": {"kind": kind, "content": {"context": inner}},
        },
        "candidates": [],
    }


def frame(
    p: dict[str, Any], keys: tuple[str, ...] = ("a", "b"), terminal: bool = False
) -> dict[str, Any]:
    return {"public_input": p, "actions": [{"key": k} for k in keys], "terminal": terminal}


def test_selection_follows_the_declared_rule() -> None:
    rows = [
        row(1, "died", [fight("elite", ["GARDENER"], False, 6)]),
        row(2, "died", [fight("boss", ["KIN"], True), fight("normal", ["X"], False, 20)]),
        row(3, "died", [fight("boss", ["KIN"], False)]),
        row(4, "died", [fight("boss", ["KIN"], True)]),
        row(5, "died", [fight("boss", ["KIN"], True)]),
        row(6, "died", [fight("boss", ["VANTOM"], True)], reproduced=False),
        row(7, "died", [fight("elite", ["GARDENER"], False, 9)]),
        row(8, "died", [fight("elite", ["EEL"], False, 9)]),
        row(9, "died", [fight("boss", ["KIN"], False)]),
    ]
    chosen = select_cases(rows, RULE)
    assert [c["key"] for c in chosen] == [
        "boss_win-0002",
        "boss_win-0004",
        "boss_loss-0003",
        "elite_loss-0001",
        "elite_loss-0008",
    ]
    assert select_cases(rows, {**RULE, "maximum_cases": 2}) == chosen[:2]


def test_stop_rule_waits_for_the_boss_win_then_act_two() -> None:
    rule = StopRule()
    assert not rule.stop(public(act=2))
    rule.note_fight_end(fight("elite", ["E"], True))
    assert not rule.stop(public(act=2))
    rule.note_fight_end(fight("boss", ["B"], True))
    assert not rule.stop(public(act=1, floor=17))
    assert rule.stop(public(act=2, floor=18))


class FakeAnswer:
    def __init__(self, picks: list[int]) -> None:
        self.picks = picks
        self.pending: bool | None = None
        self.acknowledged = 0

    def choose(self, frame: dict[str, Any]) -> dict[str, Any]:
        self.pending = True
        return {"action_index": self.picks[self.acknowledged]}

    def acknowledge(self, receipt: dict[str, Any]) -> None:
        self.pending = None
        self.acknowledged += 1


def test_checked_policy_records_input_differences_and_continues() -> None:
    native = [frame(public(floor=1)), frame(public(floor=2)), frame(public(floor=3))]
    official = [frame(public(floor=1)), frame(public(floor=2, hp=69)), frame(public(floor=3))]
    policy = CheckedPolicy(FakeAnswer([0, 1]), native, [0, 1])
    for i in range(2):
        policy.choose(official[i])
        policy.acknowledge({})
    policy.observe_successor(official[2])
    assert policy.decisions == 2 and not policy.ended_early
    assert policy.different_states == 1
    assert policy.differences[0]["index"] == 1
    assert policy.differences[0]["paths"] == ["/context/persistent/player/hp"]
    result = summarize(native, policy.frames, policy.differences, policy.diverged)
    assert result["first_difference"] == 1 and result["matching_states"] == 2
    assert not result["complete_and_equal"]


def test_checked_policy_stops_when_the_choice_differs() -> None:
    native = [frame(public()), frame(public(floor=2))]
    policy = CheckedPolicy(FakeAnswer([1]), native, [0])
    with pytest.raises(ValueError, match="chose differently"):
        policy.choose(frame(public()))
    assert policy.diverged is not None and policy.diverged["official_action_index"] == 1


def test_same_index_on_a_different_menu_counts_as_a_different_choice() -> None:
    native = [frame(public(), ("a", "b")), frame(public(floor=2))]
    policy = CheckedPolicy(FakeAnswer([0]), native, [0])
    with pytest.raises(ValueError):
        policy.choose(frame(public(), ("c", "b")))


def test_summary_splits_fights_and_the_boss_handoff() -> None:
    giant = [{"definition_id": "GIANT", "hp": 999_999_999, "block": 0}]
    native = [
        frame(public(floor=16)),
        frame(public("combat_turn", floor=17, encounter="boss")),
        frame(public("combat_turn", floor=17, encounter="boss", enemies=giant)),
        frame(public("rewards", floor=17)),
        frame(public("map", act=2, floor=18)),
    ]
    result = summarize(native, list(native), [], None)
    assert result["complete_and_equal"]
    assert [(f["type"], f["first"], f["last"]) for f in result["fights"]] == [("boss", 1, 2)]
    assert result["after_boss_death"]["kinds"] == ["rewards", "map"]
    assert result["huge_enemy_hp_states"] == [2]
    assert fight_windows(native)[0]["enemies"] == ["BOSS", "GIANT"]
