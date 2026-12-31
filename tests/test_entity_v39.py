"""main-v39 (docs/entity-learning-v39.md): Act 3 boss practice with human decks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import pytest

torch = pytest.importorskip("torch")

from spireshift import (  # noqa: E402
    entity_boss_decks,
    entity_game,
    entity_round_games,
    entity_save_start,
    entity_tuning,
)
from spireshift.entity_boss_decks import BOSSES, human_build, lent_jobs, lent_start  # noqa: E402
from spireshift.entity_game import start_key  # noqa: E402
from spireshift.entity_ppo import Settings  # noqa: E402
from spireshift.entity_save_start import prefix_jobs  # noqa: E402
from spireshift.entity_training import PLANS, v39_problems  # noqa: E402


def start(seed: str = "W1", boss: str = "AEONGLASS") -> dict[str, Any]:
    return {
        "seed": seed,
        "index": 6,
        "effective_digest": "seen",
        "recorded": [[f"d{i}", 0] for i in range(6)],
        "map_row": 4,
        "act": 3,
        "type": "boss",
        "boss": boss,
    }


def pool(count: int = 5) -> dict[str, list[dict[str, Any]]]:
    return {
        name: [
            {"boss": name, "run": f"{name}-{i}", "deck": [], "relics": [], "hp": 5, "max_hp": 9}
            for i in range(count)
        ]
        for name in BOSSES.values()
    }


def test_main_v39_is_main_v38_with_lent_decks_in_place_of_deck_lessons() -> None:
    for name in ("main", "control"):
        old, new = PLANS[f"{name}-v38"], PLANS[f"{name}-v39"]
        changed = {k for k in {*old, *new} if old.get(k) != new.get(k)}
        assert changed - {"control_run", "lent_from"} == {
            "area",
            "train_prefix",
            "continue_from",
            "deck_lessons",
            "deck_steady",
            "lent_starts",
            "lent_decks",
            "lent_tries",
            "lent_pool",
        }
    main = PLANS["main-v39"]
    assert "lent_from" not in main
    assert main["lent_starts"] * main["lent_decks"] * main["lent_tries"] == 300
    prefixes = [p["train_prefix"] for p in PLANS.values()]
    assert len(prefixes) == len(set(prefixes))


def test_the_practice_never_uses_an_ascension_the_boss_test_uses() -> None:
    assert entity_boss_decks.TEST_ASCENSION not in entity_boss_decks.LENT_ASCENSIONS
    run = {"ascension": entity_boss_decks.TEST_ASCENSION, "map_point_history": []}
    assert human_build(run, entity_boss_decks.LENT_ASCENSIONS) is None


def test_every_deck_is_tried_twice_with_shuffles_of_its_own() -> None:
    jobs = lent_jobs([start("W1"), start("W2", "TEST_SUBJECT")], pool(), 3, 2, "s", "r0002")
    assert len(jobs) == 12
    assert len({j["tag"] for j in jobs}) == len({j["lent"]["salt"] for j in jobs}) == 12
    keys = [start_key(j["start"]) for j in jobs]
    assert all(keys.count(k) == 2 for k in keys) and len(set(keys)) == 6
    assert {j["lent"]["arm"] for j in jobs} == {"deck", "build"}
    for job in jobs:
        boss = "AEONGLASS" if job["seed"] == "W1" else "TEST_SUBJECT"
        assert job["lent"]["human"]["boss"] == BOSSES[boss]
    again = lent_jobs([start("W1"), start("W2", "TEST_SUBJECT")], pool(), 3, 2, "s", "r0002")
    assert json.dumps(again) == json.dumps(jobs)
    assert lent_jobs([start(boss="SOMETHING_NEW")], pool(), 3, 2, "s", "r0002") == []


def test_lent_fights_start_at_the_boss_room_from_one_replay_per_game() -> None:
    entry = lent_start(start(), "deck")
    assert (entry["index"], len(entry["recorded"])) == (5, 5)
    assert "effective_digest" not in entry
    assert start_key(entry) != start_key(start())
    common = {"model_path": "m", "out": "o", "speedups": "entity_game_speedups_v3"}
    jobs = [{**common, **j} for j in lent_jobs([start()], pool(), 3, 2, "s", "r0002")]
    prefixes, owner = prefix_jobs(jobs, "r0002", "t")
    assert len(prefixes) == 1 and prefixes[0]["map_rows"] == [4]
    assert set(owner) == set(range(6))


def test_the_number_of_starts_is_live() -> None:
    plan = PLANS["main-v39"]
    values = entity_tuning.defaults(plan, Settings(**plan["ppo"]), 1e-4, 1e-4)
    assert values["lent_starts"] == 50
    assert "deck_rate" not in values and "deck_steady" not in values
    _, live = entity_tuning.apply(Settings(**plan["ppo"]), plan, {**values, "lent_starts": 0})
    assert live["lent_starts"] == 0
    assert entity_tuning.check_field("lent_starts", 500) is not None


def test_the_control_check_wants_every_declared_fight() -> None:
    plan = PLANS["control-v39"]
    wanted = plan["lent_starts"] * plan["lent_decks"] * plan["lent_tries"]
    good = {"own_fights": {"lent": {"act3": {"fights": wanted, "failed": 0, "won": 3}}}}
    assert v39_problems(plan, [{"own_fights": {}}, good]) == []
    assert v39_problems(plan, [{"own_fights": {}}])
    row = {"fights": wanted, "failed": 1, "won": 3}
    assert v39_problems(plan, [{"own_fights": {"lent": {"act3": row}}}])


def test_a_lent_fight_that_fails_is_never_played_with_the_own_deck(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    played: list[dict[str, Any]] = []

    def episode(job: dict[str, Any]) -> dict[str, Any]:
        played.append(job)
        return {"status": "failed", "tag": job["tag"]}

    monkeypatch.setattr(entity_game, "episode", episode)
    monkeypatch.setattr(entity_round_games, "pack", lambda result: result)
    job = {"tag": "t", "out": str(tmp_path), "resume": {}, "lent": {"arm": "deck"}}
    result = cast(Any, entity_save_start.episode_from_save(job))
    assert result["status"] == "failed" and len(played) == 1
    del job["lent"]
    entity_save_start.episode_from_save({**job, "tag": "u"})
    assert len(played) == 3
