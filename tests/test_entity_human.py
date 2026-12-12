"""Human games as critic examples (main-v19): rebuilding each room's state from the
export, its discounted result, and writing it into one of the run's own map menus."""

from __future__ import annotations

import copy
import gzip
import json
import pickle
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("torch")

from spireshift import entity_human as human  # noqa: E402
from spireshift.entity_policy import pack  # noqa: E402
from spireshift.entity_ppo import FIGHT_REWARD, FLOOR_REWARD, HP_POTENTIAL  # noqa: E402


def stats(hp: int, **extra: Any) -> dict[str, Any]:
    return {"current_hp": hp, "max_hp": 80, "current_gold": 99, **extra}


def point(kind: str, hp: int, model: str | None = None, **extra: Any) -> dict[str, Any]:
    room = {"room_type": kind, **({"model_id": model} if model else {})}
    return {"map_point_type": kind, "player_stats": [stats(hp, **extra)], "rooms": [room]}


def human_run(win: bool = False) -> dict[str, Any]:
    act1 = [
        point("ancient", 80),
        point("monster", 70, potion_choices=[{"choice": "POTION.FIRE_POTION", "was_picked": True}]),
        point(
            "rest_site",
            70,
            upgraded_cards=["CARD.BASH"],
            cards_removed=[{"id": "CARD.STRIKE_IRONCLAD", "floor_added_to_deck": 1}],
        ),
        point("elite", 60, potion_used=["POTION.FIRE_POTION"]),
        point("boss", 50, "ENCOUNTER.THE_KIN_BOSS"),
    ]
    return {
        "build_id": "v0.111.0",
        "game_mode": "standard",
        "ascension": 8,
        "modifiers": [],
        "was_abandoned": False,
        "win": win,
        "killed_by_encounter": "NONE.NONE" if win else "ENCOUNTER.THE_KIN_BOSS",
        "killed_by_event": "NONE.NONE",
        "acts": ["ACT.OVERGROWTH", "ACT.HIVE", "ACT.GLORY"],
        "map_point_history": [act1],
        "players": [
            {
                "character": "CHARACTER.IRONCLAD",
                "max_potion_slot_count": 2,
                "deck": [
                    {"id": "CARD.STRIKE_IRONCLAD", "floor_added_to_deck": 1},
                    {"id": "CARD.BASH", "floor_added_to_deck": 1, "current_upgrade_level": 1},
                    {"id": "CARD.ANGER", "floor_added_to_deck": 2},
                ],
                "relics": [
                    {"id": "RELIC.BURNING_BLOOD", "floor_added_to_deck": 1},
                    {"id": "RELIC.LETTER_OPENER", "floor_added_to_deck": 4},
                ],
                "potions": [],
            }
        ],
    }


def test_only_finished_single_player_ironclad_a8_to_a10_runs_are_used() -> None:
    run = human_run()
    assert human.eligible(run)
    for change in (
        {"ascension": 7},
        {"was_abandoned": True},
        {"build_id": "v0.111.1"},
        {"modifiers": ["X"]},
        {"killed_by_encounter": "NONE.NONE"},
        {"acts": ["ACT.A", "ACT.B", "ACT.C", "ACT.D"]},
    ):
        assert not human.eligible({**run, **change})
    silent = copy.deepcopy(run)
    silent["players"][0]["character"] = "CHARACTER.SILENT"
    assert not human.eligible(silent)


def test_each_menus_result_follows_the_declared_rewards() -> None:
    gamma = 0.999
    d = gamma**human.CHOICES_PER_FLOOR

    def pot(hp: int) -> float:
        return HP_POTENTIAL * hp / 80

    lost = human.returns(human_run(win=False), gamma)
    rewards = [
        FLOOR_REWARD + pot(70) - pot(80),
        FLOOR_REWARD,
        FLOOR_REWARD + FIGHT_REWARD["elite"] + pot(60) - pot(70),
        FLOOR_REWARD - pot(60),  # died at the boss: the potential goes to 0
    ]
    expected = [sum(r * d**k for k, r in enumerate(rewards[i:])) for i in range(4)]
    assert lost == pytest.approx(expected)
    won = human.returns(human_run(win=True), gamma)
    last = FLOOR_REWARD + FIGHT_REWARD["boss"] + pot(50) - pot(60) + 1.0 - pot(50)
    assert won[-1] == pytest.approx(last)
    assert won[0] > lost[0]


def test_the_deck_relics_and_potions_are_rebuilt_room_by_room() -> None:
    run = human_run()
    # After room 1 (Neow): the removed Strike is back, Bash not yet upgraded, no Anger.
    assert human.deck_at(run, 1) == [
        ("CARD.BASH", 0),
        ("CARD.STRIKE_IRONCLAD", 0),
        ("CARD.STRIKE_IRONCLAD", 0),
    ]
    assert human.deck_at(run, 3) == [
        ("CARD.ANGER", 0),
        ("CARD.BASH", 1),
        ("CARD.STRIKE_IRONCLAD", 0),
    ]
    assert human.relics_at(run, 3) == ["RELIC.BURNING_BLOOD"]
    assert human.relics_at(run, 4) == ["RELIC.BURNING_BLOOD", "RELIC.LETTER_OPENER"]
    assert human.potions_at(run, 2, 2) == ["POTION.FIRE_POTION"]
    assert human.potions_at(run, 4, 2) == []
    assert human.boss_of(run, 1) == "THE_KIN_BOSS"
    broken = copy.deepcopy(run)
    broken["map_point_history"][0][2]["player_stats"][0]["upgraded_cards"] = ["CARD.ANGER"]
    assert human.deck_at(broken, 1) is None


def card(name: str, upgraded: bool, slot: int) -> dict[str, Any]:
    return {
        "definition_id": name,
        "entity_id": {"public_slot": slot},
        "is_upgraded": upgraded,
        "name": name.title() + ("+" if upgraded else ""),
        "public_card_views": {human.DECK_READ: {"description": name}},
    }


def template() -> dict[str, Any]:
    potion = {"definition_id": "FIRE_POTION", "entity_id": {"public_slot": 3}, "slot": 0}
    public: dict[str, Any] = {
        "schema_version": "x",
        "candidates": [
            {"verb": "activate", "label": "Choose monster", "subject": {"public_slot": 20}},
            {"verb": "activate", "label": "Discard Fire Potion", "subject": {"public_slot": 3}},
        ],
        "context": {
            "interaction": {"kind": "map_navigation", "content": {}},
            "persistent": {
                "player": {
                    "character_definition_id": "IRONCLAD",
                    "entity_id": {"public_slot": 0},
                    "hp": 30,
                    "max_hp": 80,
                    "gold": 5,
                    "max_potion_slots": 3,
                    "potions": [potion],
                    "relics": [
                        {"definition_id": "BURNING_BLOOD", "entity_id": {"public_slot": 1}},
                        {"definition_id": "LETTER_OPENER", "entity_id": {"public_slot": 2}},
                    ],
                },
                "run": {
                    "act": 1,
                    "act_definition_id": "OVERGROWTH",
                    "act_name": "Overgrowth",
                    "ascension": 8,
                    "bosses": [{"definition_id": "VANTOM", "name": "Vantom", "order": 0}],
                    "floor": 9,
                },
            },
            "reads": [
                {
                    "kind": "run_deck",
                    "content": {
                        "kind": "run_deck",
                        "card_count": 4,
                        "cards": [
                            card("STRIKE_IRONCLAD", False, 10),
                            card("BASH", False, 11),
                            card("BASH", True, 12),
                            card("ANGER", False, 13),
                        ],
                    },
                }
            ],
            "referents": [
                {"public_slot": 3, "role": "potion", "properties": {"slot": 0}},
                {"public_slot": 20, "role": "node", "properties": {}},
            ],
        },
    }
    return public


def test_a_human_state_is_written_into_a_menu_with_the_runs_own_facts() -> None:
    catalog = human.Catalog()
    catalog.add(template())
    catalog.bosses["THE_KIN_BOSS"] = "The Kin"
    state = {
        "deck": human.deck_at(human_run(), 3),
        "relics": ["RELIC.BURNING_BLOOD"],
        "potions": ["POTION.FIRE_POTION", "POTION.UNSEEN_POTION"],
        "hp": 70,
        "max_hp": 80,
        "gold": 150,
        "floor": 3,
        "act": 1,
        "act_id": "ACT.OVERGROWTH",
        "boss": "THE_KIN_BOSS",
        "slots": 2,
        "ascension": 8,
    }
    missing: Counter[str] = Counter()
    public = human.render({"public": template()}, catalog, state, missing)
    assert public is not None and missing == {"potion_dropped": 1}
    player = public["context"]["persistent"]["player"]
    assert (player["hp"], player["gold"], player["max_potion_slots"]) == (70, 150, 2)
    assert [r["definition_id"] for r in player["relics"]] == ["BURNING_BLOOD"]
    deck = public["context"]["reads"][0]["content"]
    assert deck["card_count"] == 3
    assert [(c["definition_id"], c["is_upgraded"]) for c in deck["cards"]] == [
        ("ANGER", False),
        ("BASH", True),
        ("STRIKE_IRONCLAD", False),
    ]
    run = public["context"]["persistent"]["run"]
    assert run["floor"] == 3 and run["bosses"][0]["definition_id"] == "THE_KIN_BOSS"
    # Every item has its own slot; the potion's referent and answer follow it.
    slots = [c["entity_id"]["public_slot"] for c in deck["cards"]]
    slots += [x["entity_id"]["public_slot"] for x in player["relics"] + player["potions"]]
    assert len(set(slots)) == len(slots) and min(slots) > 20
    potion_slot = player["potions"][0]["entity_id"]["public_slot"]
    assert [r["public_slot"] for r in public["context"]["referents"]] == [20, potion_slot]
    assert public["candidates"][-1]["subject"]["public_slot"] == potion_slot
    # A card the run's own menus never showed is left out of the state; one seen only
    # without its upgrade is used as seen.
    unseen = {**state, "deck": [("CARD.OFFERING", 0), ("CARD.ANGER", 1)]}
    shown = human.render({"public": template()}, catalog, unseen, missing)
    assert shown is not None
    cards = shown["context"]["reads"][0]["content"]["cards"]
    assert [(c["definition_id"], c["is_upgraded"]) for c in cards] == [("ANGER", False)]
    assert missing["card_dropped"] == 1 and missing["card_other_upgrade"] == 1
    # A boss the run never met keeps the template's boss.
    other = human.render({"public": template()}, catalog, {**state, "boss": None}, missing)
    assert other is not None
    assert other["context"]["persistent"]["run"]["bosses"][0]["definition_id"] == "VANTOM"


def test_the_file_holds_critic_examples_for_human_menus(tmp_path: Path) -> None:
    runs = tmp_path / "runs.jsonl.gz"
    lines = [human_run(win=True), human_run(win=False), {**human_run(), "ascension": 3}]
    runs.write_bytes(gzip.compress("".join(json.dumps(r) + "\n" for r in lines).encode()))
    folder = tmp_path / "templates"
    folder.mkdir()
    rows = [{"act": 1, "floor": f, "public": pack(template())} for f in (2, 9)]
    (folder / "r0001.pkl").write_bytes(pickle.dumps(rows))
    out = tmp_path / "out" / "examples.pkl"
    report = human.build(runs, folder, out, "entity-public-items-v3", 0.999, 8, 100, "s")
    assert report["runs_eligible"] == 2 and report["runs_used"] == 2
    assert report["examples"] == 8  # four menus per run (the last room has none)
    loaded = pickle.loads(out.read_bytes())
    assert loaded["id"] == report["id"] and len(loaded["steps"]) == 8
    step = loaded["steps"][0]
    assert step.big_picture and step.value_mask == 1.0 and step.target == step.behavior_value
    assert step.auxiliary_mask == [0.0, 0.0, 1.0, 1.0]
    assert json.loads(out.with_suffix(".json").read_text())["id"] == report["id"]
