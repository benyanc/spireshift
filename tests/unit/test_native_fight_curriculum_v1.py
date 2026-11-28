from __future__ import annotations

from spireshift.native_fight_curriculum_v1 import PLANS, SETTINGS, fight_score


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
