from __future__ import annotations

import json
from typing import Any

import pytest

from spireshift.entity_boss_decks import human_build, swapped


def run(**changes: Any) -> dict[str, Any]:
    point = {"player_stats": [{"current_hp": 55, "max_hp": 90}], "rooms": [{"room_type": "rest"}]}
    boss = {
        "player_stats": [{"current_hp": 12, "max_hp": 90}],
        "rooms": [{"room_type": "boss", "model_id": "ENCOUNTER.QUEEN_BOSS"}],
    }
    return {
        "ascension": 8,
        "modifiers": [],
        "was_abandoned": False,
        "win": True,
        "run_hash": "abc",
        "map_point_history": [[], [], [point, boss]],
        "players": [
            {
                "character": "CHARACTER.IRONCLAD",
                "deck": [{"id": "CARD.BASH", "current_upgrade_level": 1}],
                "relics": [{"id": "RELIC.VAJRA"}],
            }
        ],
        **changes,
    }


def test_a_human_build_is_what_the_run_brought_to_its_only_act_three_boss() -> None:
    build = human_build(run())
    assert build is not None
    assert (build["boss"], build["hp"], build["max_hp"]) == ("ENCOUNTER.QUEEN_BOSS", 55, 90)
    assert build["won"] is True
    two = run()
    two["map_point_history"][2].append(two["map_point_history"][2][1])
    assert human_build(two) is None
    assert human_build(run(ascension=9)) is None
    assert human_build(run(was_abandoned=True)) is None


def save() -> str:
    streams = {"rngs": {"shuffle": {"s0": 1, "s1": 2, "s2": 3, "s3": 4}}}
    bag = {"relic_id_lists": {"common": ["a", "b"]}}
    player = {
        "rng": streams,
        "relic_grab_bag": bag,
        "deck": [{"id": "CARD.ANGER"}],
        "relics": [{"id": "RELIC.BURNING_BLOOD"}],
        "current_hp": 70,
        "max_hp": 80,
    }
    return json.dumps(
        {"rng": streams, "shared_relic_grab_bag": bag, "acts": [], "players": [player]}
    )


def test_each_arm_changes_only_what_it_declares() -> None:
    human = human_build(run())
    assert human is not None
    own, deck, build = (
        json.loads(swapped(save(), arm, human, "x"))["players"][0]
        for arm in ("own", "deck", "build")
    )
    before = json.loads(save())["players"][0]
    for key in ("deck", "relics", "current_hp", "max_hp"):
        assert own[key] == before[key]
    assert own["rng"] != before["rng"] and own["rng"] == deck["rng"] == build["rng"]
    assert deck["deck"] == build["deck"] == human["deck"]
    assert (deck["relics"], deck["current_hp"]) == (before["relics"], 70)
    assert (build["relics"], build["current_hp"], build["max_hp"]) == (
        [{"id": "RELIC.VAJRA"}],
        55,
        90,
    )
    with pytest.raises(ValueError):
        swapped(save(), "deck", None, "x")
