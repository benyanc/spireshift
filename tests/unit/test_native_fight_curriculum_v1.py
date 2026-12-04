from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from spireshift.native_fight_curriculum_v1 import (
    PLANS,
    SETTINGS,
    check_failures,
    fight_score,
    finish_attempt,
    full_run_summary,
    next_attempt,
    suffix,
    summary,
)


def test_fight_score_ranks_wins_above_losses_and_rewards_progress() -> None:
    win_low = {"won": True, "hp_end": 1, "max_hp": 80, "enemy_hp_start": 200, "enemy_hp_left": 0}
    win_high = {**win_low, "hp_end": 80}
    loss_close = {
        "won": False,
        "hp_end": 0,
        "max_hp": 80,
        "enemy_hp_start": 200,
        "enemy_hp_left": 10,
    }
    loss_far = {**loss_close, "enemy_hp_left": 190}
    assert fight_score(win_high) > fight_score(win_low) > fight_score(loss_close)
    assert fight_score(loss_close) > fight_score(loss_far) >= 0
    assert fight_score(win_high) == 1.5


def test_plans_keep_the_critic_fixed_and_use_fresh_declared_worlds() -> None:
    assert SETTINGS["value_learning_rate"] == 0 and SETTINGS["value_coefficient"] == 0
    worlds = [
        w
        for plan in PLANS.values()
        for key in ("train_worlds", "heldout_worlds", "full_run_worlds")
        for w in plan[key]
    ]
    assert len(worlds) == len(set(worlds))
    assert all(w.startswith("SP1RESH1FTA8FC") for w in worlds)
    panel = PLANS["panel"]
    assert panel["attempts"] == {"boss": 64, "elite": 16}
    assert panel["deadline_seconds"] is None


def test_a_raising_fight_becomes_a_preserved_failure(tmp_path: Path, monkeypatch: Any) -> None:
    import spireshift.native_fight_curriculum_v1 as module

    class Stuck:
        def __init__(self, *args: Any) -> None:
            pass

        def fight(self, start: Any, copy: Any, stream: str, tag: str) -> Any:
            (tmp_path / "probes" / tag).mkdir(parents=True)
            raise ValueError("Native End Turn did not reach its next player decision")

    monkeypatch.setattr(module, "Runner", Stuck)
    monkeypatch.setattr(module, "worker_state", lambda path: type("S", (), {"model": None}))
    monkeypatch.setitem(module.WORKER, "ctx", {})
    result = module.fight_job((str(tmp_path), "src", {}, "copy", "stream-1", "tag-1"))
    assert result["status"] == "failed" and result["decisions"] == [] and result["score"] is None
    assert "End Turn" in result["error"]
    saved = json.loads((tmp_path / "probes" / "tag-1" / "failure.json").read_text())
    assert saved["stream"] == "stream-1"


def test_failures_count_in_the_denominator_but_not_the_mean() -> None:
    rows = [
        {"type": "boss", "won": True, "score": 1.5, "status": "won"},
        {"type": "boss", "won": False, "score": 0.5, "status": "died"},
        {"type": "boss", "won": False, "score": None, "status": "failed"},
    ]
    assert summary(rows)["boss"] == {
        "fights": 3,
        "won": 1,
        "mean_score": 1.0,
        "capped": 0,
        "failed": 1,
    }
    games: list[dict[str, Any]] = [
        {"outcome": "loss", "maximum_floor": 10, "completed_acts": 0},
        {"outcome": "failed", "error": "x"},
    ]
    full = full_run_summary(games)
    assert full["games"] == 2 and full["failed"] == 1 and full["mean_floor"] == 10


def test_many_failures_stop_the_run() -> None:
    ok = {"status": "won"}
    bad = {"status": "failed", "tag": "t", "stream": "s", "error": "e"}
    assert check_failures([ok] * 99 + [bad], "round") == [{"tag": "t", "stream": "s", "error": "e"}]
    with pytest.raises(ValueError, match="failed"):
        check_failures([ok] * 9 + [bad], "round")


def test_reruns_get_new_streams_and_keep_earlier_attempts(tmp_path: Path) -> None:
    (tmp_path / "probes" / "p3-r13-1189-0213-a052").mkdir(parents=True)
    # Legacy run (no attempt records) interrupted in round 13: next attempt is 2.
    assert next_attempt(tmp_path, "p3-r13", legacy_prefix="p3-r13-") == 2
    assert suffix(2) == "-try2" and suffix(1) == ""
    assert next_attempt(tmp_path, "p3-r13", legacy_prefix="p3-r13-") == 3
    first = json.loads((tmp_path / "attempts" / "p3-r13-attempt1.json").read_text())
    second = json.loads((tmp_path / "attempts" / "p3-r13-attempt2.json").read_text())
    assert first["status"] == "interrupted" and second["status"] == "interrupted"
    finish_attempt(tmp_path, "p3-r13", 3, state_id="sha256:x")
    assert next_attempt(tmp_path, "p3-r14", legacy_prefix="p3-r14-") == 1


def test_finished_games_are_reused_and_interrupted_ones_are_not_replayed(
    tmp_path: Path,
) -> None:
    import spireshift.native_fight_curriculum_v1 as module

    done = tmp_path / "g1"
    done.mkdir()
    (done / "result.json").write_text(json.dumps({"game": {"seed": "A", "outcome": "loss"}}))
    assert module.game_job((str(done), "s", "A", 1, 3, False))["game"]["outcome"] == "loss"
    stopped = tmp_path / "g2"
    stopped.mkdir()
    again = module.game_job((str(stopped), "s", "B", 2, 3, True))
    assert again["game"]["outcome"] == "failed" and again["starts"] == []


def test_fight_experience_reads_through_an_unfinished_multi_card_answer() -> None:
    from spireshift.native_fight_curriculum_v1 import FightPolicy

    class Owner:
        def __init__(self, label: str) -> None:
            self.pending = (None, None, label)

    policy = FightPolicy.__new__(FightPolicy)
    policy.core = Owner("core")  # type: ignore[assignment]
    policy.trial = None
    assert policy.scored() == "core"
    # While building a multi-card answer, the planning copy scored the choice.
    policy.trial = Owner("planning")  # type: ignore[assignment]
    assert policy.scored() == "planning"
