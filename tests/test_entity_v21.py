"""main-v21: every death in a fight credited by how close it came, the critic's
enemy-HP output, deck pairs scored at two points, ties reported as ties, and each
boss's results in tests (docs/entity-learning-v21.md)."""

from __future__ import annotations

import copy
import math
import sys
import threading
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from spireshift import entity_tuning  # noqa: E402
from spireshift.entity_model import (  # noqa: E402
    EXTRA_HEADS,
    SIDE_TARGETS,
    VALUE_HEADS,
    EntityPolicy,
    ModelConfig,
    model_identity,
    new_model,
)
from spireshift.entity_ppo import (  # noqa: E402
    FIGHT_REWARD,
    FLOOR_REWARD,
    Prepared,
    Settings,
    auxiliary_targets,
    branch_credit,
    closeness,
    death_reward,
    episode_rewards,
    practice_baselines,
    side_row,
)
from spireshift.entity_training import (  # noqa: E402
    PLANS,
    boss_lines,
    boss_summary,
    control_verdict,
    game_bosses,
    paired_bosses,
    widen_value_head,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from test_entity_learning import SMALL  # noqa: E402
from test_entity_v13 import potion_game  # noqa: E402
from test_entity_v20 import skip_side  # noqa: E402

V20 = Settings(**PLANS["main-v20"]["ppo"])
V21 = Settings(**PLANS["main-v21"]["ppo"])


# --- plans --------------------------------------------------------------------------------


def test_main_v21_is_main_v20_with_the_approved_changes() -> None:
    v20, v21 = PLANS["main-v20"], PLANS["main-v21"]
    changed = {k for k in {*v20, *v21} if v20.get(k) != v21.get(k)}
    assert changed == {
        "area",
        "train_prefix",
        "continue_from",
        "ppo",
        "scored_pairs",
        "act_end_pairs",
        "two_point_pairs",
        "skip_pairs",
        "own_fight_starts",
        "boss_focus",
        "critic_extra_heads",
        "boss_report",
        "game_journal",  # saved games for restarts (entity_round_games), added later
    }
    assert v21["continue_from"] == {"area": "artifacts/entity-learning/main-v20", "round": "latest"}
    ppo = {k for k in {*v20["ppo"], *v21["ppo"]} if v20["ppo"].get(k) != v21["ppo"].get(k)}
    assert ppo == {"practice_close", "death_credit", "two_point_split"}
    assert (V21.practice_close, V21.death_credit, V21.two_point_split) == (0.0, 1.0, 0.5)
    # Randomness is unchanged: entropy bonuses, removal exploration, boss temperature.
    assert (V21.entropy, V21.fight_entropy, V21.discard_entropy) == (
        V20.entropy,
        V20.fight_entropy,
        V20.discard_entropy,
    )
    assert v21["explore_removal"] == v20["explore_removal"]
    assert v21["boss_temperature"] == v20["boss_temperature"]
    assert v21["skip_pairs"] == 48 and v21["act_end_pairs"] == []
    assert set(v21["two_point_pairs"]) == {
        "card_reward_selection",
        "rest_or_smith",
        "rest_site",
        "skip_or_take",
    }
    assert not set(v21["two_point_pairs"]) & set(v21["scored_pairs"])
    assert v21["own_fight_starts"]["boss"] == {"1": 3, "2": 18, "3": 3}
    assert v21["boss_focus"] == {"act2:CRUSHER+ROCKET": 3.0}
    assert v21["boss_attempts"] == v20["boss_attempts"]
    assert v21["development_worlds"] == v20["development_worlds"]
    prefixes = [p["train_prefix"] for p in PLANS.values()]
    assert prefixes.count(v21["train_prefix"]) == 1
    assert prefixes.count(PLANS["control-v21"]["train_prefix"]) == 1
    control = PLANS["control-v21"]
    assert control["continue_from"] == v21["continue_from"]
    assert control["two_point_pairs"] == v21["two_point_pairs"]
    assert control["critic_extra_heads"] == 1 and control["boss_report"]


# --- 1. every death in a fight credited by how close it came ------------------------------


def lost(left: int | None, rounds: int = 0, start: int = 200, kind: str = "boss") -> dict[str, Any]:
    return {
        "type": kind,
        "enemy_hp_start": start,
        "enemy_hp_left": left,
        "rounds": rounds,
        "won": False,
    }


def death_game(fight: dict[str, Any] | None, in_fight: bool = True, game: str = "run") -> Any:
    steps = [
        {"facts": {"floor": 16, "hp": 50, "max_hp": 80, "in_fight": False}},
        {"facts": {"floor": 17, "hp": 30, "max_hp": 80, "in_fight": in_fight}},
    ]
    return {
        "kind": game,
        "status": "died",
        "steps": steps,
        "fights": [] if fight is None else [fight],
    }


def test_closeness_counts_enemy_hp_removed_first_then_turns() -> None:
    near, far = closeness(lost(10)), closeness(lost(190))
    assert near is not None and far is not None and near > far
    assert near == pytest.approx(190 / 200)
    # Equal HP left: the loss that lasted longer is closer, but never past more HP removed.
    long, short = closeness(lost(100, rounds=12)), closeness(lost(100, rounds=2))
    assert long is not None and short is not None and long > short
    assert closeness(lost(100, rounds=99)) == pytest.approx((100 + 0.5) / 200)
    assert closeness(lost(99, rounds=0)) > closeness(lost(100, rounds=99))  # type: ignore[operator]
    # Revived or healed enemies count as standing; the share stays in [0, 1].
    assert closeness(lost(260)) == 0.0
    assert closeness(lost(0)) == pytest.approx(0.999)  # never a whole win
    assert closeness(lost(None)) is None


def test_a_death_in_a_fight_earns_part_of_the_fight_reward() -> None:
    plain = episode_rewards(death_game(lost(10)), None)
    credited = episode_rewards(death_game(lost(10)), None, death_credit=1.0)
    assert credited[:-1] == plain[:-1]
    assert credited[-1] - plain[-1] == pytest.approx(FIGHT_REWARD["boss"] * 190 / 200)
    elite = episode_rewards(death_game(lost(10, kind="elite")), None, death_credit=0.5)
    assert elite[-1] - plain[-1] == pytest.approx(0.5 * FIGHT_REWARD["elite"] * 190 / 200)
    normal = episode_rewards(death_game(lost(10, kind="monster")), None, death_credit=1.0)
    assert normal[-1] - plain[-1] == pytest.approx(FLOOR_REWARD * 190 / 200)
    # No credit outside fights, without a record, or for a fight already won.
    for game in (
        death_game(lost(10), in_fight=False),
        death_game(None),
        death_game({**lost(10), "won": True}),
        {**death_game(lost(10)), "status": "victory"},
    ):
        assert death_reward(game, 1.0) == 0.0
    assert death_reward(death_game(lost(10)), 0.0) == 0.0


def test_every_win_stays_above_every_loss_in_a_practice_group() -> None:
    def row(status: str, left: int, rewards: float, last: float = 0.0) -> dict[str, Any]:
        fight = {**lost(left), "won": status != "died"}
        episode = {**death_game(fight, game="own_fight"), "status": status, "start": "S#1"}
        return {"episode": episode, "rewards": [rewards], "last": last}

    rows = [row("died", 1, -0.06), row("died", 199, -0.06), row("fight_won", 0, 0.15, 0.0)]
    for r in rows:
        r["rewards"][-1] += death_reward(r["episode"], V21.death_credit)
    out = practice_baselines(rows, V21)
    assert out[2] > out[0] > out[1]


def first5(row: tuple[list[float], list[float]]) -> tuple[list[float], list[float]]:
    """The main-v21 columns of a side-prediction row (main-v27 adds two after them)."""
    return row[0][:5], row[1][:5]


def test_the_critic_learns_the_enemy_hp_left() -> None:
    died = death_game(lost(50), game="own_fight")
    targets = auxiliary_targets(died, None)
    assert len(targets[0][0]) == SIDE_TARGETS == len(VALUE_HEADS) - 1 + len(EXTRA_HEADS)
    assert first5(targets[1]) == ([0.0, 0.0, 0.0, 0.0, 0.25], [1.0, 1.0, 0.0, 0.0, 1.0])
    assert targets[0][1][4] == 0.0  # outside fights: unknown
    won = {**died, "status": "fight_won"}
    after = {"floor": 18, "hp": 40, "max_hp": 80}
    targets = auxiliary_targets(won, after)
    assert first5(targets[1]) == ([1.0, 0.5, 0.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0, 1.0])
    # Steps recorded without the column (human examples) leave it unknown.
    assert side_row([0.0, 0.0, 0.3, 1.0]) == [0.0, 0.0, 0.3, 1.0, 0.0, 0.0, 0.0]


def test_a_wider_critic_keeps_every_earlier_output_and_moment() -> None:
    old = new_model(SMALL, 5)
    optimizer = torch.optim.AdamW(old.parameters(), lr=1e-3)
    for p in old.parameters():
        p.grad = torch.ones_like(p)
    optimizer.step()
    config = ModelConfig(**{**SMALL.__dict__, "extra_heads": 1})
    critic = EntityPolicy(config)
    state, moments = widen_value_head(critic, old.state_dict(), optimizer.state_dict())
    critic.load_state_dict(state)
    weight, bias = critic.state_dict()["values.2.weight"], critic.state_dict()["values.2.bias"]
    assert weight.shape[0] == len(VALUE_HEADS) + 1
    assert torch.equal(weight[: len(VALUE_HEADS)], old.state_dict()["values.2.weight"])
    assert not weight[len(VALUE_HEADS) :].any() and not bias[-1]
    widened = torch.optim.AdamW(critic.parameters(), lr=1e-3)
    assert moments is not None
    widened.load_state_dict(moments)
    for p in critic.parameters():
        p.grad = torch.ones_like(p)
    widened.step()  # the moments fit the wider weights
    # The playing network's identity is unchanged by the field (0 extra heads).
    assert "extra_heads" not in SMALL.as_dict()
    assert config.as_dict()["extra_heads"] == 1
    assert model_identity(critic) != model_identity(old)
    same, kept = widen_value_head(old, old.state_dict(), None)
    assert kept is None and same is not None
    with pytest.raises(ValueError, match="predicts more"):
        widen_value_head(old, critic.state_dict(), None)


def test_a_critic_with_the_extra_output_learns_from_mixed_rows() -> None:
    from test_entity_v9 import recorded_run

    from spireshift.entity_policy import Player
    from spireshift.entity_ppo import fit_critic, prepare, value_function

    settings = Settings(**{**PLANS["main-v21"]["ppo"], "decoupled": False, "critic_epochs": 1})
    runs = [recorded_run(Player(new_model(SMALL, 71)), f"W{i}") for i in range(3)]
    for critic in (
        EntityPolicy(ModelConfig(**{**SMALL.__dict__, "extra_heads": 1})),
        new_model(SMALL, 72),
    ):
        steps = prepare(runs, value_function(critic, torch.device("cpu")), settings)
        held = [s for s in steps if s.episode == 2 and s.big_picture]
        train = [s for s in steps if s.episode != 2]
        human = copy.copy(train[0])
        human.auxiliary, human.auxiliary_mask = [0.0, 0.0, 0.3, 1.0], [0.0, 0.0, 1.0, 1.0]
        optimizer = torch.optim.AdamW(critic.parameters(), lr=1e-3)
        out = fit_critic(
            critic, optimizer, [*train, human], held, settings, torch.device("cpu"), seed=1
        )
        assert out["updates"] >= 1


# --- 5. deck pairs scored at two points ---------------------------------------------------


def deck_game(side: int, hp: list[int], checkpoint: int | None, status: str) -> Any:
    game = potion_game(side, hp, checkpoint, status)
    branch = {k: v for k, v in game["branch"].items() if k not in ("potion", "replay", "replays")}
    game["branch"] = {**branch, "menu": "card_reward_selection", "score": "two_point"}
    return game


def test_two_point_pairs_take_half_at_the_next_elite_or_boss_and_half_at_the_end() -> None:
    games = [deck_game(0, [60, 60, 70, 10], 2, "died"), deck_game(1, [60, 50, 50], 2, "died")]
    entries = [([Prepared([], 0.0, 0.2)], g, None, i) for i, g in enumerate(games)]
    marked = {0: 0.5, 1: 0.4}
    report: dict[str, Any] = {}
    a, b = branch_credit(entries, {}, V21, report, marked)

    def result(g: dict[str, Any], v: float) -> float:
        upto = {**g, "steps": g["steps"][:2], "status": "horizon"}
        facts = {"floor": 5, "hp": g["steps"][2]["facts"]["hp"], "max_hp": 80, "in_fight": False}
        early = math.fsum(episode_rewards(upto, facts)) + v
        whole = math.fsum(episode_rewards(g, None, death_credit=V21.death_credit))
        return 0.5 * early + 0.5 * whole

    gap = result(games[0], 0.5) - result(games[1], 0.4)
    assert a.advantage == pytest.approx(0.25 * gap) and b.advantage == pytest.approx(-0.25 * gap)
    assert report["score_check"]["pairs"] == 1
    # The split is live: all at the mark reproduces main-v19's early score.
    early_only = Settings(**{**PLANS["main-v21"]["ppo"], "two_point_split": 1.0})
    c, _ = branch_credit(entries, {}, early_only, {}, marked)
    upto = [{**g, "steps": g["steps"][:2], "status": "horizon"} for g in games]
    marks = [
        math.fsum(episode_rewards(u, {"floor": 5, "hp": hp, "max_hp": 80, "in_fight": False})) + v
        for u, hp, v in zip(upto, (70, 50), (0.5, 0.4), strict=True)
    ]
    assert c.advantage == pytest.approx(0.25 * (marks[0] - marks[1]))
    # A side that died before its next elite or boss is scored at its end alone.
    short = [deck_game(0, [60, 0], None, "died"), games[1]]
    d, _ = branch_credit(
        [([Prepared([], 0.0, 0.2)], g, None, i) for i, g in enumerate(short)], {}, V21, {}, marked
    )
    whole = math.fsum(episode_rewards(short[0], None))
    assert d.advantage == pytest.approx(0.25 * (whole - result(games[1], 0.4)))


def test_two_point_menus_are_played_to_the_end_of_the_game() -> None:
    from spireshift.entity_tuning import SCORED_MENUS

    assert set(PLANS["main-v21"]["two_point_pairs"]) <= SCORED_MENUS


# --- 6. ties reported as ties, signed gaps per answer -------------------------------------


def test_ties_name_no_better_answer_and_grouped_gaps_keep_their_sign() -> None:
    report: dict[str, Any] = {}
    tied = [([Prepared([], 0.0, 0.2)], skip_side(70, s), None, s) for s in (0, 1)]
    branch_credit(tied, {}, V21, report)
    row = report["by_menu"]["skip_or_take"]
    assert row["ties"] == {"both_died": 1}
    assert row["group_answer"]["ties"] == 1 and row["group_answer"]["group_better"] == 0
    assert report["ties"] == {"skip_or_take": {"both_died": 1}}
    (pair,) = report["compared_pairs"]
    assert pair["tie"] == "both_died" and "better" not in pair
    # Side 0 (Skip) does better: the signed gap is positive for the group's answer.
    report = {}
    games = [skip_side(70, 0), skip_side(70, 1)]
    games[0]["steps"][0]["facts"]["floor"] = 5
    games[0]["steps"].append({"facts": {"floor": 7, "hp": 70, "max_hp": 80, "in_fight": False}})
    entries = [([Prepared([], 0.0, 0.2)], g, None, s) for s, g in enumerate(games)]
    branch_credit(entries, {}, V21, report)
    answer = report["by_menu"]["skip_or_take"]["group_answer"]
    assert (answer["group_better"], answer["other_better"], answer["ties"]) == (1, 0, 0)
    assert answer["mean_signed_gap"] > 0
    (pair,) = report["compared_pairs"]
    assert pair["group_side"] == "better" and pair["better"] == "Skip"


def test_tie_kinds_tell_deaths_from_same_states() -> None:
    from spireshift.entity_ppo import tie_kind

    assert tie_kind({"status": "died"}, {"status": "died"}) == "both_died"
    assert tie_kind({"status": "horizon"}, {"status": "capped"}) == "same_state"
    assert tie_kind({"status": "died"}, {"status": "horizon"}) == "other"


# --- 7. each boss in tests ----------------------------------------------------------------


def boss_run(seed: str, acts: int, last: dict[str, Any] | None) -> dict[str, Any]:
    fights = [
        {"type": "boss", "act": a, "enemies": [f"B{a}"], "won": True, "enemy_hp_start": 100}
        for a in range(1, acts + 1)
    ]
    if last is not None:
        fights.append(last)
    return {"seed": seed, "status": "died", "fights": fights, "completed_acts": acts}


def test_tests_report_each_boss_and_the_boss_hp_left() -> None:
    crusher = ["CRUSHER", "ROCKET"]
    runs = [
        boss_run("a", 1, {**lost(20, start=400), "act": 2, "enemies": crusher}),
        boss_run("b", 1, {**lost(200, start=400), "act": 2, "enemies": crusher}),
        boss_run("c", 2, None),
        boss_run("d", 0, {**lost(50, start=100), "act": 1, "enemies": ["B1"]}),
    ]
    summary = boss_summary(runs)
    assert summary["act2"] == {
        "fights": 3,
        "won": 1,
        "win_rate": 0.333,
        "boss_hp_left_in_losses": pytest.approx((0.05 + 0.5) / 2),
    }
    assert summary["act2 CRUSHER+ROCKET"]["fights"] == 2
    assert summary["act2 CRUSHER+ROCKET"]["boss_hp_left_in_losses"] == pytest.approx(0.275)
    assert summary["act1"]["won"] == 3 and summary["act1"]["fights"] == 4
    assert game_bosses(runs[0]) == [[1, True, 0.0], [2, False, 0.05]]
    text = boss_lines({"bosses": summary})
    assert "act2 CRUSHER+ROCKET 0/2 (lost with 28% boss HP left)" in text


def test_paired_boss_results_compare_the_same_test_games() -> None:
    def detail(runs: list[dict[str, Any]], listed: bool = True) -> dict[str, Any]:
        games = []
        for r in runs:
            game = {"seed": r["seed"], "completed_acts": r["completed_acts"]}
            if listed:
                game["bosses"] = game_bosses(r)
            else:
                last = r["fights"][-1]
                game["ending"] = (
                    None
                    if last.get("won")
                    else {"in_fight": True, "type": "boss", "act": last["act"]}
                )
            games.append(game)
        return {"games_detail": games}

    before = [
        boss_run("a", 1, {**lost(300, start=400), "act": 2, "enemies": ["C"]}),
        boss_run("b", 1, {**lost(100, start=400), "act": 2, "enemies": ["C"]}),
        boss_run("c", 0, {**lost(10, start=100), "act": 1, "enemies": ["B1"]}),
    ]
    after = [
        boss_run("a", 1, {**lost(100, start=400), "act": 2, "enemies": ["C"]}),
        boss_run("b", 2, None),
        boss_run("c", 1, {**lost(10, start=100), "act": 2, "enemies": ["C"]}),
    ]
    paired = paired_bosses(detail(before), detail(after))
    assert paired is not None
    act2 = paired["act2"]
    assert (act2["games"], act2["wins_before"], act2["wins_now"]) == (2, 0, 1)
    assert act2["won_only_now"] == 1 and act2["won_only_before"] == 0
    # a: 25% -> 75% removed (+0.5); b: 75% -> win (+0.25).
    assert act2["mean_hp_removed_change"] == pytest.approx(0.375)
    act1 = paired["act1"]
    assert (act1["games"], act1["wins_before"], act1["wins_now"]) == (3, 2, 3)
    # Against a test before main-v21: wins only, no HP change.
    old = paired_bosses(detail(before, listed=False), detail(after))
    assert old is not None and "mean_hp_removed_change" not in old["act2"]
    assert old["act2"]["wins_now"] == 1
    lines = boss_lines({"bosses": boss_summary(after), "paired_bosses": paired})
    assert "paired bosses: act1 3 games: wins 2 -> 3" in lines


# --- live settings and the control check --------------------------------------------------


def test_the_v21_settings_are_live_and_checked() -> None:
    plan = PLANS["main-v21"]
    values = entity_tuning.defaults(plan, V21, 5.3e-5, 1.5e-5)
    # main-v24's live pair share exists only in plans that declare it.
    assert set(values) == {"schema", *entity_tuning.ALL_FIELDS} - {
        *entity_tuning.V24_FIELDS,
        *entity_tuning.V27_FIELDS,
        *entity_tuning.V28_PLAN,
        *entity_tuning.V30_FIELDS,
        *entity_tuning.V31_FIELDS,
        *entity_tuning.V32_FIELDS,
        *entity_tuning.V33_PLAN,
        *entity_tuning.V34_SETTINGS,
        *entity_tuning.V35_FIELDS,
        *entity_tuning.V36_FIELDS,
        *entity_tuning.V37_FIELDS,
        *entity_tuning.V38_FIELDS,
        *entity_tuning.V39_PLAN,
        *entity_tuning.V40_PLAN,
    }
    assert (values["death_credit"], values["two_point_split"]) == (1.0, 0.5)
    assert values["two_point_pairs"] == sorted(plan["two_point_pairs"])
    assert values["skip_pairs"] == 48 and values["boss_starts"]["2"] == 18
    edited = {
        **copy.deepcopy(values),
        "death_credit": 0.5,
        "two_point_split": 0.25,
        "two_point_pairs": ["skip_or_take"],
    }
    checked, problems = entity_tuning.check(edited, values)
    assert problems == []
    settings, tuned = entity_tuning.apply(V21, plan, checked)
    assert (settings.death_credit, settings.two_point_split) == (0.5, 0.25)
    assert tuned["two_point_pairs"] == ["skip_or_take"]
    bad = {
        **copy.deepcopy(values),
        "death_credit": 1.5,  # a death would count as more than a win
        "two_point_split": -0.1,
        "two_point_pairs": ["combat_turn"],
    }
    checked, problems = entity_tuning.check(bad, values)
    assert sorted(p.split(":")[0] for p in problems) == [
        "death_credit",
        "two_point_pairs",
        "two_point_split",
    ]
    assert checked["death_credit"] == 1.0
    old = entity_tuning.defaults(PLANS["main-v20"], V20, 8.6e-5, 1.5e-5)
    assert not set(entity_tuning.V21_FIELDS) & set(old)


def test_the_control_check_asks_for_the_v21_pieces() -> None:
    plan = {
        "rounds": 1,
        "boss_temperature": 1.5,
        "skip_pairs": 1,
        "two_point_pairs": ["skip_or_take"],
        "boss_report": True,
        "ppo": {"death_credit": 1.0},
    }
    round_: dict[str, Any] = {
        "round": 1,
        "branches": {"by_menu": {"skip_or_take": {"compared": 1}}, "games": {}},
        "credit": {"practice_groups": {}},
        "own_fights": {"boss": {"act2": {"fights": 3, "failed": 0, "won": 0, "tempered": 3}}},
        "runs": {"deck": {"fight_potions": {"x": {}}}},
        "tuning": {"values": {name: 0 for name in entity_tuning.V20_FIELDS}},
    }
    problems = control_verdict(plan, {"rounds": [round_]})["problems"]
    for text in (
        "no death in a game was credited by closeness",
        "no death credit report for pairs",
        "the critic does not predict the enemy HP left",
        "no two-point deck pair played",
        "no tie report",
        "no signed gaps for grouped pairs",
        "no boss report",
        "round 1: the v21 settings are not live",
    ):
        assert text in problems
    assert "practice groups were not credited by closeness" not in problems
    round_["credit"]["death_credit"] = {"credited": {"run:boss": {"deaths": 2}}}
    round_["branches"] = {
        "by_menu": {"skip_or_take": {"compared": 1, "group_answer": {"pairs": 1}}},
        "games": {"two_point": {"games": 2}},
        "death_credit": {},
        "ties": {},
    }
    round_["critic_side_outputs"] = [*VALUE_HEADS[1:], *EXTRA_HEADS]
    round_["runs"]["bosses"] = {}
    round_["tuning"]["values"] = {
        name: 0 for name in (*entity_tuning.V20_FIELDS, *entity_tuning.V21_FIELDS)
    }
    problems = control_verdict(plan, {"rounds": [round_]})["problems"]
    assert not any(
        w in p
        for p in problems
        for w in ("death", "enemy HP", "two-point", "tie", "signed", "boss report", "v21")
    ), problems


# --- a round with every v21 piece ---------------------------------------------------------


def test_rounds_play_every_v21_piece(tmp_path: Path, monkeypatch: Any) -> None:
    import test_entity_v9
    from test_entity_learning import fake_trainer
    from test_entity_v9 import own_game
    from test_entity_v19 import v19_script

    from spireshift import entity_game
    from spireshift.entity_game import start_key

    monkeypatch.setattr(test_entity_v9, "script", v19_script)
    ppo = {**PLANS["main-v21"]["ppo"], "minibatch_steps": 8, "critic_rounds": 2}
    trainer = fake_trainer(
        tmp_path,
        monkeypatch,
        rounds=3,
        overlap=True,
        own_fight_starts={"boss": {"1": 1, "2": 1}},
        own_fight_attempts={"boss": 1},
        boss_attempts={"1": 3, "2": 1},
        boss_temperature=1.5,
        branch_points={"card_reward_selection": 2},
        rest_pairs=1,
        skip_pairs=1,
        rest_site_hp={"at_least": 0.4, "share": 0.7},
        scored_pairs=["pick_remove"],
        act_end_pairs=[],
        two_point_pairs=["card_reward_selection", "rest_or_smith", "skip_or_take"],
        critic_extra_heads=1,
        boss_report=True,
        ppo=ppo,
    )
    jobs: list[dict[str, Any]] = []
    lock = threading.Lock()

    def game(job: dict[str, Any]) -> dict[str, Any]:
        saved = torch.load(job["model_path"], weights_only=False)
        module = EntityPolicy(ModelConfig(**saved["config"]))
        module.load_state_dict(saved["weights"])
        with lock:
            jobs.append(job)
        result = own_game(job, module, saved["model_id"])
        if job["kind"] == "run":
            # Each run dies in its last fight, a boss left at 40 of 100 HP after 3 turns.
            result["steps"][-1]["facts"]["in_fight"] = True
            result["fights"] = [
                {**lost(40, rounds=3, start=100), "act": 1, "enemies": ["B1"], "floor": 16}
            ]
        if job["kind"] == "own_fight":
            n = int(job["tag"][-2:])
            fight = {**lost(30 * n, rounds=n, start=100), "won": n == 0}
            result = {
                **result,
                "kind": "own_fight",
                "start": start_key(job["start"]),
                "status": "fight_won" if n == 0 else "died",
                "fights": [fight],
            }
            if n:
                result["steps"][-1]["facts"]["in_fight"] = True
        return result

    monkeypatch.setattr(entity_game, "episode", game)
    progress = trainer.train()
    rounds = progress["rounds"]
    branches = [j for j in jobs if j["kind"] == "branch"]
    for menu_name in ("rest_or_smith", "skip_or_take", "card_reward_selection"):
        found = [j for j in branches if j["branch"]["menu"] == menu_name]
        assert found and all(
            j["branch_horizon"] == "run" and j["branch"]["score"] == "two_point" for j in found
        )
    for r in rounds:
        assert r["critic_side_outputs"][-1] == "fight_enemy_left"
        assert r["runs"]["bosses"]["act1"]["boss_hp_left_in_losses"] == pytest.approx(0.4)
        credited = r["credit"]["death_credit"]["credited"]
        expected = 0.6 + 0.5 * 3 / 20 / 100  # 60 of 100 HP removed, 3 turns survived
        assert credited["run:boss"]["mean_closeness"] == pytest.approx(expected, abs=1e-4)
    for r in rounds[1:]:
        assert r["branches"]["games"]["two_point"]["games"] >= 2
        assert "ties" in r["branches"] and "death_credit" in r["branches"]
        assert "group_answer" in r["branches"]["by_menu"]["skip_or_take"]
        groups = r["credit"]["practice_groups"]
        assert "close" not in groups  # main-v20's practice-only credit is off
        assert groups["starts_with_different_results"] == 1
    state = torch.load(tmp_path / "area" / "trainer-state.pt", weights_only=False)
    outputs = len(VALUE_HEADS) + 1
    assert state["critic"]["values.2.weight"].shape[0] == outputs
    assert state["model"]["values.2.weight"].shape[0] == len(VALUE_HEADS)


def test_the_reward_record_names_the_death_credit() -> None:
    from spireshift.entity_ppo import REWARD_ID, reward_id

    assert reward_id(V20) == REWARD_ID
    assert reward_id(V21) == f"{REWARD_ID}+death-closeness-v1"
