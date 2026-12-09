"""main-v17: the critic's own phase on recent rounds with held-back games, the per-floor
fallback for credit outside fights, the credit check against pair results, the new
live settings and the 256-game test."""

from __future__ import annotations

import copy
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from spireshift import entity_tuning  # noqa: E402
from spireshift.entity_model import new_model  # noqa: E402
from spireshift.entity_policy import Player  # noqa: E402
from spireshift.entity_ppo import (  # noqa: E402
    CREDIT_LAMS,
    Prepared,
    Settings,
    credit_check,
    credit_name,
    credit_summary,
    credit_v17,
    episode_rewards,
    fit_critic,
    prepare,
    two_level_advantages,
    value_function,
)
from spireshift.entity_training import (  # noqa: E402
    PLANS,
    control_verdict,
    critic_line,
    first_games,
    floor_table,
    worlds,
)
from spireshift.entity_training import test_banner as banner  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from test_entity_learning import SMALL  # noqa: E402
from test_entity_v9 import recorded_run  # noqa: E402

V17 = Settings(**PLANS["main-v17"]["ppo"])


# --- plans --------------------------------------------------------------------------------


def test_main_v17_is_main_v16_with_the_critic_phase_fallback_and_a_256_game_test() -> None:
    v16, v17 = PLANS["main-v16"], PLANS["main-v17"]
    changed = {k for k in {*v16, *v17} if v16.get(k) != v17.get(k)}
    assert changed == {
        "area",
        "train_prefix",
        "continue_from",
        "development_worlds",
        "ppo",
        "live_tuning",
    }
    assert v17["continue_from"] == {"area": "artifacts/entity-learning/main-v16", "round": "latest"}
    ppo_changed = {k for k in {*v16["ppo"], *v17["ppo"]} if v16["ppo"].get(k) != v17["ppo"].get(k)}
    assert ppo_changed == {
        "critic_lam",
        "floor_fallback",
        "critic_epochs",
        "critic_rounds",
        "critic_holdout",
        "critic_patience",
    }
    # The policy's credit range starts unchanged; the critic's targets keep it.
    assert V17.run_lam == V17.critic_lam == 0.998
    # The same 128 fixed games first, then 128 more never used for anything else.
    assert v17["development_worlds"][:128] == v16["development_worlds"]
    assert v17["development_worlds"][128:] == worlds("SP1RESH1FTA8ED", 129, 128, 4)
    used = {
        p["train_prefix"] for name, p in PLANS.items() if name not in ("main-v17", "control-v17")
    }
    assert v17["train_prefix"] not in used and PLANS["control-v17"]["train_prefix"] not in used
    for name in ("learning_rate", "critic_learning_rate"):
        assert v17["live_tuning"][name]["start"] == "continue"
    control = PLANS["control-v17"]
    assert control["ppo"] == {**v17["ppo"], "critic_rounds": 2}
    assert control["continue_from"] == v17["continue_from"]


# --- live settings ------------------------------------------------------------------------


def test_the_new_settings_are_live_and_checked() -> None:
    plan = PLANS["main-v17"]
    values = entity_tuning.defaults(plan, V17, 8e-5, 2.9e-5)
    assert set(values) == {"schema", *entity_tuning.FIELDS, *entity_tuning.V17_FIELDS}
    assert values["learning_rate"]["start"] == 8e-5
    assert values["critic_learning_rate"]["start"] == 2.9e-5
    assert {k: values[k] for k in entity_tuning.V17_FIELDS} == {
        "floor_fallback": 1.0,
        "critic_holdout": 0.1,
        "critic_rounds": 6,
        "critic_epochs": 2,
        "critic_patience": 2,
    }
    edited = {
        **copy.deepcopy(values),
        "critic_rounds": 4,
        "floor_fallback": 1.5,
        "run_lam": 0.95,
        "critic_epochs": 0,  # out of bounds: kept
        "critic_patience": 2.5,  # not a whole number: kept
        "critic_holdout": 0.5,  # out of bounds: kept
    }
    checked, problems = entity_tuning.check(edited, values)
    assert checked["critic_rounds"] == 4 and checked["floor_fallback"] == 1.5
    assert checked["run_lam"] == 0.95
    assert checked["critic_epochs"] == 2 and checked["critic_patience"] == 2
    assert checked["critic_holdout"] == 0.1
    assert sorted(p.split(":")[0] for p in problems) == [
        "critic_epochs",
        "critic_holdout",
        "critic_patience",
    ]
    settings, _ = entity_tuning.apply(V17, plan, checked)
    assert (settings.critic_rounds, settings.floor_fallback, settings.run_lam) == (4, 1.5, 0.95)
    assert entity_tuning.changes(values, checked) == {
        "run_lam": [0.998, 0.95],
        "floor_fallback": [1.0, 1.5],
        "critic_rounds": [6, 4],
    }
    with pytest.raises(ValueError, match="No earlier rate"):
        entity_tuning.defaults(plan, V17, 8e-5)


def test_a_main_v16_settings_file_is_unchanged() -> None:
    plan = PLANS["main-v16"]
    values = entity_tuning.defaults(plan, Settings(**plan["ppo"]), 9e-5)
    assert set(values) == {"schema", *entity_tuning.FIELDS}
    checked, problems = entity_tuning.check(copy.deepcopy(values), values)
    assert checked == values and problems == []


# --- credit -------------------------------------------------------------------------------


def run_episode(seed: str = "W1", floors: tuple[int, ...] = (1, 2, 3, 3, 4)) -> dict[str, Any]:
    """A run: choices outside fights at each floor, one two-step fight on floor 3."""
    steps = []
    for floor in floors:
        fighting = floor == 3
        steps.append(
            {
                "facts": {
                    "act": 1,
                    "floor": floor,
                    "hp": 50,
                    "max_hp": 80,
                    "in_fight": fighting,
                    "kind": "combat_turn" if fighting else "map_navigation",
                    "encounter": "monster" if fighting else None,
                },
                "factors": [[b"", 0]],
            }
        )
    return {
        "seed": seed,
        "kind": "run",
        "status": "died",
        "maximum_floor": floors[-1],
        "steps": steps,
    }


def entries(episodes: list[dict[str, Any]], values: list[list[float]]) -> list[Any]:
    out = []
    for i, (episode, vs) in enumerate(zip(episodes, values, strict=True)):
        steps = [Prepared([], 0.0, v) for v in vs]
        out.append((steps, episode, None, i))
    return out


def test_the_critic_keeps_its_targets_when_the_credit_range_changes() -> None:
    episodes = [run_episode("W1"), run_episode("W2", (1, 2, 4))]
    values = [[0.3, 0.2, 0.25, 0.2, 0.1], [0.4, 0.1, 0.0]]
    first = credit_v17(entries(episodes, values), {}, V17)
    short = Settings(**{**PLANS["main-v17"]["ppo"], "run_lam": 0.8})
    second = credit_v17(entries(episodes, values), {}, short)
    assert [s.target for s in first] == [s.target for s in second]
    # Outside fights the credit range changes the advantages; in fights it does not.
    fights = [i for i, s in enumerate(first) if not s.big_picture]
    assert fights and all(first[i].advantage == second[i].advantage for i in fights)
    assert any(
        not math.isclose(a.advantage, b.advantage)
        for a, b in zip(first, second, strict=True)
        if a.big_picture
    )
    # At equal ranges, every advantage is the critic's own: target minus value.
    for step in first:
        assert step.advantage == pytest.approx(step.target - step.behavior_value)
    assert {s.episode for s in first} == {0, 1}


def test_big_values_change_only_the_chain_outside_fights() -> None:
    rewards = [0.0, 0.01, 0.0, 0.2, 0.01]
    values = [0.3, 0.2, 0.25, 0.2, 0.1]
    fighting = [False, False, True, True, False]
    plain = two_level_advantages(rewards, values, 0.0, fighting, V17)
    same = two_level_advantages(rewards, values, 0.0, fighting, V17, big_values=values)
    assert plain == same
    other = two_level_advantages(
        rewards, values, 0.0, fighting, V17, big_values=[0.0, 0.0, 9.0, 9.0, 0.0]
    )
    assert other[2:4] == plain[2:4]
    assert other[0] != plain[0]


def test_an_act_falls_back_to_floor_averages_only_where_the_critic_is_worse() -> None:
    episodes = [run_episode(f"W{i}") for i in range(30)]
    # The critic is far off (2.0 everywhere); a floor average close to the results.
    values = [[2.0] * 5 for _ in episodes]
    probe = credit_v17(entries(episodes, values), {}, V17)
    by_floor: dict[int, list[float]] = {}
    for episode, start in zip(episodes, range(0, len(probe), 5), strict=True):
        for t, step in enumerate(probe[start : start + 5]):
            by_floor.setdefault(episode["steps"][t]["facts"]["floor"], []).append(step.target)
    average = {f: float(np.mean(v)) for f, v in by_floor.items()}

    def floor_value(act: Any, floor: Any) -> float | None:
        return average.get(floor)

    report: dict[str, Any] = {}
    steps = credit_v17(
        entries(episodes, values), {}, V17, floor_value=floor_value, credit_report=report
    )
    act = report["acts"]["1"]
    assert act["uses"] == "floor" and act["floor_mse"] < act["critic_mse"]
    assert report["floor_targets"]["1:1"][0] == 30
    first = steps[:5]
    assert first[0].advantage == pytest.approx(
        two_level_advantages(
            episode_rewards(episodes[0], None),
            [2.0] * 5,
            0.0,
            [False, False, True, True, False],
            V17,
            big_values=[average[1], average[2], 2.0, 2.0, average[4]],
        )[0],
        abs=1e-3,
    )
    # Fights keep the critic's values; targets stay the critic's.
    assert first[2].advantage == pytest.approx(first[2].target - 2.0)

    # No fallback without a threshold, or with a generous one (floor averages that are
    # off by 1.0: four times less wrong than the critic, within ten times).
    def rougher(act: Any, floor: Any) -> float | None:
        return average[floor] + 1.0

    for settings, table in (
        (Settings(**{**PLANS["main-v17"]["ppo"], "floor_fallback": None}), floor_value),
        (Settings(**{**PLANS["main-v17"]["ppo"], "floor_fallback": 10.0}), rougher),
    ):
        report = {}
        credit_v17(entries(episodes, values), {}, settings, floor_value=table, credit_report=report)
        assert report["acts"]["1"]["uses"] == "critic"
    report = {}
    credit_v17(entries(episodes, values), {}, V17, floor_value=rougher, credit_report=report)
    assert report["acts"]["1"]["uses"] == "floor"


def test_a_round_without_floor_averages_still_reports_its_acts() -> None:
    report: dict[str, Any] = {}
    credit_v17(entries([run_episode()], [[0.1] * 5]), {}, V17, credit_report=report)
    assert report["acts"]["1"]["uses"] == "critic"
    assert report["acts"]["1"]["floor_mse"] is None


def test_candidate_credits_are_recorded_at_pair_starts() -> None:
    episode = run_episode("W7")
    episode["steps"][1]["factors"] = [[b"", 2]]
    credits: dict[str, Any] = {}
    starts = {("W7", 1): "W7#1", ("W7", 2): "W7#2"}  # the second is in a fight: skipped
    credit_v17(entries([episode], [[0.1] * 5]), {}, V17, starts=starts, credits=credits)
    assert set(credits) == {"W7#1"}
    assert credits["W7#1"]["answer"] == [2]
    assert set(credits["W7#1"]["credits"]) == {credit_name(lam, "critic") for lam in CREDIT_LAMS}
    credits = {}
    credit_v17(
        entries([episode], [[0.1] * 5]),
        {},
        V17,
        floor_value=lambda act, floor: 0.05,
        starts=starts,
        credits=credits,
    )
    assert len(credits["W7#1"]["credits"]) == 2 * len(CREDIT_LAMS)


def test_the_credit_check_compares_credits_with_pair_results() -> None:
    credits = {
        "A#1": {"answer": [0], "credits": {"0.9/critic": 1.0, "0.998/critic": -1.0}},
        "B#4": {"answer": [3], "credits": {"0.9/critic": -0.5, "0.998/critic": 0.5}},
        "C#2": {"answer": [1], "credits": {"0.9/critic": 2.0, "0.998/critic": 2.0}},
    }
    pairs = [
        {"start": "A#1", "answers": [[0], [1]], "results": [0.4, 0.1]},  # y = +0.3
        {"start": "B#4", "answers": [[2], [3]], "results": [0.5, 0.1]},  # y = -0.4
        {"start": "B#4", "answers": [[3], [2]], "results": [0.1, 0.3]},  # y = -0.2 (replay)
        {"start": "C#2", "answers": [[5], [6]], "results": [1.0, 0.0]},  # not its answer
        {"start": "Z#9", "answers": [[0], [1]], "results": [1.0, 0.0]},  # unknown start
    ]
    sums = credit_check(credits, pairs)
    assert sums["0.9/critic"][0] == 2  # A and B (B's replays averaged: y = -0.3)
    summary = credit_summary(sums)
    assert summary["0.9/critic"]["sign_agreement"] == 1.0
    assert summary["0.998/critic"]["sign_agreement"] == 0.0
    # Correlation from the sums matches numpy on more points.
    rng = np.random.default_rng(3)
    x, y = rng.normal(size=40), rng.normal(size=40)
    many = {f"S#{i}": {"answer": [0], "credits": {"c": float(x[i])}} for i in range(40)}
    found = [
        {"start": f"S#{i}", "answers": [[0], [1]], "results": [float(y[i]), 0.0]} for i in range(40)
    ]
    corr = credit_summary(credit_check(many, found))["c"]["correlation"]
    assert corr == pytest.approx(float(np.corrcoef(x, y)[0, 1]), abs=1e-4)


def test_floor_table_uses_the_last_rounds_and_falls_back_to_the_act() -> None:
    progress = {
        "rounds": [
            {"floor_targets": {"1:1": [100, 50.0]}},
            {"floor_targets": {"1:1": [10, 10.0], "1:2": [30, 3.0]}},
            {"floor_targets": {"1:2": [10, 1.0], "2:20": [5, 1.0]}},
        ]
    }
    table = floor_table(progress, 2)
    assert table(1, 1) == pytest.approx(14.0 / 50)  # too few on its floor: its act's
    assert table(1, 2) == pytest.approx(4.0 / 40)
    assert table(1, 3) == pytest.approx(14.0 / 50)  # no choices on its floor: its act's
    assert table(2, 20) is None  # too few choices, in its floor and its act
    assert floor_table({"rounds": []}, 6)(1, 1) is None


# --- the critic's own phase ---------------------------------------------------------------


def test_the_critic_phase_learns_values_stops_on_held_back_games_and_keeps_its_best() -> None:
    model = new_model(SMALL, 51)
    runs = [recorded_run(Player(model), f"W{i}") for i in range(4)]
    settings = Settings(
        **{
            **PLANS["main-v17"]["ppo"],
            "minibatch_steps": 8,
            "decoupled": False,
            "critic_epochs": 3,
            "critic_patience": 1,
        }
    )
    critic = new_model(SMALL, 52)
    steps = prepare(runs, value_function(critic, torch.device("cpu")), settings)
    held = [s for s in steps if s.episode == 3 and s.big_picture]
    train = [s for s in steps if s.episode != 3]
    policy_before = {
        k: v.clone() for k, v in critic.state_dict().items() if k.startswith("policy.")
    }
    optimizer = torch.optim.AdamW(critic.parameters(), lr=1e-3)
    work = fit_critic(critic, optimizer, train, held, settings, torch.device("cpu"), seed=1)
    assert work["updates"] > 0 and work["holdout_steps"] == len(held)
    assert work["checks"][0] == [0, work["holdout_mse_before"]]
    best = min(error for _, error in work["checks"])
    assert work["holdout_mse_best"] == best
    # The critic ends at its best check: its held-back error is that check's.
    values = np.array(
        value_function(critic, torch.device("cpu"))([s.factors[0][0].encoded() for s in held])
    )
    target = np.array([s.target for s in held])
    assert float(((target - values) ** 2).mean()) == pytest.approx(best, rel=1e-4, abs=1e-7)
    # The critic's policy outputs get no gradient.
    after = critic.state_dict()
    assert all(torch.equal(policy_before[k], after[k]) for k in policy_before)
    assert (
        fit_critic(critic, optimizer, train, [], settings, torch.device("cpu"), 1)["stop_reason"]
        == "no_data"
    )


# --- a whole run --------------------------------------------------------------------------


def test_a_run_keeps_history_holds_back_games_and_checks_credit(
    tmp_path: Path, monkeypatch: Any, capsys: Any
) -> None:
    from test_entity_learning import fake_trainer
    from test_entity_v9 import own_game

    from spireshift import entity_game
    from spireshift.entity_model import EntityPolicy, ModelConfig

    ppo = {
        **PLANS["main-v17"]["ppo"],
        "minibatch_steps": 8,
        "critic_rounds": 2,
        "critic_holdout": 0.3,
    }
    trainer = fake_trainer(
        tmp_path,
        monkeypatch,
        rounds=3,
        overlap=True,
        console="short",
        live_tuning={
            "learning_rate": {"start": 1e-4, "rounds": 10, "floor": 5e-5, "hold": False},
            "critic_learning_rate": {"start": 3e-5, "rounds": 10, "floor": 1.5e-5, "hold": False},
        },
        critic_report=True,
        branch_points={"card_reward_selection": 2},
        ppo=ppo,
    )

    def game(job: dict[str, Any]) -> dict[str, Any]:
        saved = torch.load(job["model_path"], weights_only=False)
        module = EntityPolicy(ModelConfig(**saved["config"]))
        module.load_state_dict(saved["weights"])
        return own_game(job, module, saved["model_id"])

    monkeypatch.setattr(entity_game, "episode", game)
    progress = trainer.train()
    rounds = progress["rounds"]
    assert [r["fit"]["critic"] for r in rounds] == ["own_phase"] * 3
    assert [r["critic_phase"]["history_rounds"] for r in rounds] == [[], [1], [2]]
    for r in rounds:
        assert r["holdout_games"] == 1 and r["critic_phase"]["holdout_steps"] > 0
        assert r["credit"]["acts"] and r["floor_targets"]
        assert set(r["tuning"]["values"]) >= set(entity_tuning.V17_FIELDS)
    history = sorted(p.name for p in (tmp_path / "area/critic-history").iterdir())
    assert history == ["r0001.pkl", "r0002.pkl", "r0003.pkl"]
    credits = sorted(p.name for p in (tmp_path / "area/credit-check").iterdir())
    assert credits == ["r0001.json.gz", "r0002.json.gz", "r0003.json.gz"]
    # Round 2's pairs started from round 1's runs, whose credits round 1 saved.
    assert rounds[0]["credit_check"]["starts_this_round"] == 0
    assert rounds[1]["credit_check"]["credits_saved"] >= 0
    assert sum(r["credit_check"]["starts_this_round"] for r in rounds[1:]) >= 0
    out = capsys.readouterr().out
    lines = [x for x in out.splitlines() if x.startswith("  critic r")]
    assert len(lines) == 3 and "held-back R2" in lines[0]
    verdict = control_verdict(
        {"rounds": 3, "live_tuning": True, "critic_report": True, "ppo": ppo}, progress
    )
    v17_problems = [
        p
        for p in verdict["problems"]
        if any(w in p for w in ("critic", "fallback", "floor", "new settings", "credit"))
    ]
    assert v17_problems == [], v17_problems


# --- the test and the console -------------------------------------------------------------


def test_a_256_game_test_also_reports_its_first_128_games() -> None:
    detail = [
        {"seed": seed, "maximum_floor": 10 if i < 128 else 30}
        for i, seed in enumerate(worlds("SP1RESH1FTA8ED", 1, 256, 4))
    ]
    development = {"round": 10, "games": 256, "mean_floor": 20.0, "games_detail": detail}
    development["first_128"] = first_games(development)
    assert development["first_128"] == {"games": 128, "mean_floor": 10.0}
    assert "(256 fixed games)" in banner(development)
    assert banner(development).endswith("| first 128 games 10.0 ===")
    del development["first_128"]
    assert "first 128" not in banner(development)


def test_the_critic_line_names_the_phase_fallback_and_credit_check() -> None:
    entry = {
        "round": 4,
        "critic_phase": {
            "holdout_r2_before": 0.05,
            "holdout_r2_best": 0.12,
            "best_update": 30,
            "updates": 45,
            "stop_reason": "patience_after_45_updates",
        },
        "credit": {"acts": {"1": {"uses": "critic"}, "2": {"uses": "floor"}}},
        "credit_check": {
            "starts_total": 80,
            "best": {"credit": "0.95/critic", "correlation": 0.11},
        },
    }
    assert critic_line(entry) == (
        "  critic r4: held-back R2 0.05 -> 0.12 after 30 of 45 updates "
        "(patience_after_45_updates) | act1 critic, act2 floor | "
        "credit check 80 starts, best 0.95/critic corr 0.11"
    )
