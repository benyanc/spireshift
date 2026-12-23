"""The predictor test: fixed answers, new luck per replay, small rows and what they show
(docs/entity-predictor-test-v1.md)."""

from __future__ import annotations

import copy
import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("torch")

import spireshift.entity_predictor_test as games  # noqa: E402
import spireshift.entity_predictors as judge  # noqa: E402

STREAM = {"counter": 3, "s0": 1, "s1": 2, "s2": 3, "s3": 4}


def save() -> dict[str, Any]:
    bag = {"relic_id_lists": {"common": [f"RELIC.{i}" for i in range(12)]}}
    return {
        "rng": {"seed": "S", "rngs": {"up_front": dict(STREAM), "shuffle": dict(STREAM)}},
        "players": [
            {
                "rng": {"seed": 1, "rngs": {"rewards": dict(STREAM)}},
                "relic_grab_bag": copy.deepcopy(bag),
            }
        ],
        "shared_relic_grab_bag": copy.deepcopy(bag),
        "acts": [
            {
                "rooms": {
                    "event_ids": ["EVENT.SEEN", "EVENT.CRYSTAL_SPHERE", *"abcdefgh"],
                    "events_visited": 1,
                    "elite_encounter_ids": ["x", "y", "z", "x", "y", "z", "y"],
                    "elite_encounters_visited": 1,
                    "normal_encounter_ids": ["n1", "n2"],
                    "boss_id": "B",
                }
            }
        ],
        "visited_map_coords": [],
        "pre_finished_room": None,
    }


def test_new_luck_changes_only_what_the_player_cannot_see() -> None:
    before = save()
    text = json.dumps(before)
    one = json.loads(games.with_new_luck(text, "1|0"))
    assert one == json.loads(games.with_new_luck(text, "1|0"))  # declared, so repeatable
    assert one != json.loads(games.with_new_luck(text, "1|1"))
    assert one["rng"]["rngs"]["up_front"] == STREAM and one["rng"]["seed"] == "S"
    assert one["rng"]["rngs"]["shuffle"]["s0"] != 1
    assert one["rng"]["rngs"]["shuffle"]["counter"] == 3
    assert one["players"][0]["rng"]["rngs"]["rewards"]["s3"] != 4
    rooms, old = one["acts"][0]["rooms"], before["acts"][0]["rooms"]
    assert rooms["event_ids"][0] == "EVENT.SEEN" and rooms["event_ids"][-1].endswith("SPHERE")
    assert sorted(rooms["event_ids"]) == sorted(old["event_ids"])
    elites = rooms["elite_encounter_ids"]
    assert elites[0] == "x" and all(a != b for a, b in zip(elites, elites[1:], strict=False))
    assert rooms["normal_encounter_ids"] == ["n1", "n2"] and rooms["boss_id"] == "B"
    bags = [one["shared_relic_grab_bag"], one["players"][0]["relic_grab_bag"]]
    for bag in bags:
        common = bag["relic_id_lists"]["common"]
        assert len(common) == 12 and len(set(common)) == 12


class Native:
    def request(self, command: str, **_: Any) -> dict[str, Any]:
        assert command == "save"
        return {"save_json": json.dumps(save())}


def test_the_luck_changes_on_a_move_on_the_map_only() -> None:
    move = {"subject": {"properties": {"col": 2, "row": 5}}}
    public = {
        "context": {"interaction": {"kind": "map_navigation"}},
        "candidates": [move, {"subject": {"role": "potion"}}],
    }
    entered = games.reroll_save(Native(), public, 0, "s")
    assert entered is not None
    assert json.loads(entered)["visited_map_coords"] == [{"col": 2, "row": 5}]
    assert games.reroll_save(Native(), public, 1, "s") is None
    public["context"]["interaction"]["kind"] = "rest_site"  # type: ignore[index]
    assert games.reroll_save(Native(), public, 0, "s") is None


def row(choice: int, side: int, replay: int, result: float, **extra: Any) -> dict[str, Any]:
    return {
        "choice": choice,
        "side": side,
        "replay": replay,
        "menu": "m",
        "answer": (side,),
        "result": result,
        "final_floor": 10,
        "next_fight": {"type": "elite", "won": True, "hp": 40},
        "map": bytes([side]),
        "rewards_to_map": 0.0,
        "after": None,
        **extra,
    }


def test_a_replay_counts_when_both_sides_finished(tmp_path: Path) -> None:
    folder = tmp_path / games.AREA / "rows"
    folder.mkdir(parents=True)
    rows = [row(0, s, k, 0.1) for k in range(10) for s in (0, 1)]
    rows[0] = {**rows[0], "error": "x"}
    (folder / "c000.pkl").write_bytes(pickle.dumps(rows))
    few = [row(1, s, k, 0.1) for k in range(5) for s in (0, 1)]
    (folder / "c001.pkl").write_bytes(pickle.dumps(few))
    found = judge.load_choices(tmp_path)
    assert len(found) == 1 and len(found[0]) == 18
    assert {r["replay"] for r in found[0]} == set(range(1, 10))


def test_the_ceiling_separates_true_differences_from_luck() -> None:
    rng = np.random.default_rng(1)
    true = rng.normal(0, 0.1, 3000)
    found = [t + rng.normal(0, 0.4, 16) for t in true]
    limit = judge.ceiling(found)
    assert limit["true_gap_sd"] == pytest.approx(0.1, abs=0.01)
    assert limit["one_replay_luck_sd"] == pytest.approx(0.4, abs=0.01)
    assert limit["best_against_one_replay"] == pytest.approx(0.2425, abs=0.02)
    perfect = judge.judged(true, found)
    assert perfect["correlation"] == pytest.approx(limit["best_against_the_average"], abs=0.03)
    nothing = [rng.normal(0, 0.4, 16) for _ in range(3000)]
    assert judge.ceiling(nothing)["true_gap_sd"] < 0.03


def test_a_predictor_is_judged_on_the_difference_between_the_two_sides() -> None:
    choices = [
        [row(0, s, k, 0.5 if s else 0.2) for k in range(8) for s in (0, 1)],
        [
            row(1, s, k, 0.1 if s else 0.3, rewards_to_map=0.2 - 0.2 * s)
            for k in range(8)
            for s in (0, 1)
        ],
    ]

    def good(blobs: list[bytes]) -> np.ndarray:
        return np.array([0.1 * b[0] for b in blobs])

    predicted = judge.predicted_gaps(choices, good, "map")
    assert predicted.tolist() == pytest.approx([-0.1, 0.1])
    found = [judge.gaps(c, "result") for c in choices]
    score = judge.judged(predicted, found)
    assert score["picks_right"] == 1.0 and score["share_won"] == pytest.approx(1.0)
    assert judge.judged(-predicted, found)["share_won"] == pytest.approx(-1.0)
    # A game that ended before the asked screen counts with what it got.
    assert judge.predicted_gaps(choices, good, "after").tolist() == pytest.approx([-0.3, 0.2])
    lost = row(0, 0, 0, 0.0, next_fight={"type": "boss", "won": False, "hp": 0})
    assert judge.outcome(lost, "next_hp") == 0.0
    assert judge.outcome(row(0, 0, 0, 0.0), "next_hp") == 0.5


def test_failed_games_leave_only_their_error(tmp_path: Path) -> None:
    for name in ("done", "failed"):
        (tmp_path / name).mkdir()
    (tmp_path / "failed" / "failure.json").write_text("{}")
    games.tidy(tmp_path, "b")
    assert [p.name for p in tmp_path.iterdir()] == ["done"]  # a game still being played stays


def test_only_compared_candidates_are_deleted(tmp_path: Path) -> None:
    folder = tmp_path / games.AREA / "candidates"
    folder.mkdir(parents=True)
    for name in ("old.pt", "old.json", "new.pt"):
        (folder / name).write_text("{}")
    report: dict[str, Any] = {"predictors": {"formula": {}, "old": {}}}
    (folder.parent / "assessment.json").write_text(json.dumps(report))
    assert judge.clean(tmp_path) == ["old.pt"]
    assert sorted(p.name for p in folder.iterdir()) == ["new.pt", "old.json"]
