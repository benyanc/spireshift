"""main-v34 (docs/entity-learning-v34.md): a floor under the odds of answers outside fights."""

from __future__ import annotations

import math
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from spireshift import entity_direct, entity_tuning  # noqa: E402
from spireshift.entity_encoder import pack_encoded  # noqa: E402
from spireshift.entity_model import new_model  # noqa: E402
from spireshift.entity_policy import Player  # noqa: E402
from spireshift.entity_ppo import Prepared, Settings, evaluate_menus, fit, plan  # noqa: E402
from spireshift.entity_training import PLANS, odds_alarm, v34_problems  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_entity_learning import SMALL, play  # noqa: E402


def test_main_v34_is_main_v33_with_the_odds_floor() -> None:
    v33, v34 = PLANS["main-v33"], PLANS["main-v34"]
    changed = {k for k in {*v33, *v34} if v33.get(k) != v34.get(k)}
    assert changed == {
        "area",
        "train_prefix",
        "continue_from",
        "control_run",
        "live_odds_floor",
        "ppo",
    }
    ppo = {k for k in v34["ppo"] if v33["ppo"].get(k) != v34["ppo"][k]}
    assert ppo == {"odds_floor", "lift_weight", "hold_fights"}
    assert v34["continue_from"]["area"] == v33["area"]
    prefixes = [p["train_prefix"] for p in PLANS.values()]
    assert len(prefixes) == len(set(prefixes))


def test_the_floor_is_live_and_bounded() -> None:
    plan_, settings = PLANS["main-v34"], Settings(**PLANS["main-v34"]["ppo"])
    values = entity_tuning.defaults(plan_, settings, 7.5e-5, 1.5e-5)
    assert values["odds_floor"] == 0.001 and values["lift_weight"] > 0
    checked, problems = entity_tuning.check({**values, "odds_floor": 0, "lift_weight": 0}, values)
    tuned = entity_tuning.apply(settings, plan_, checked)[0]
    assert problems == [] and (tuned.odds_floor, tuned.lift_weight) == (0, 0)
    assert len(entity_tuning.check({**values, "odds_floor": 0.2}, values)[1]) == 1
    older = PLANS["main-v33"]
    assert "odds_floor" not in entity_tuning.defaults(older, Settings(**older["ppo"]), 1e-4, 1e-5)


def test_each_answer_under_the_floor_is_lifted_alike_and_discards_are_not() -> None:
    logs = torch.tensor([[0.0, -9.0, -200.0, -300.0, -math.inf]], requires_grad=True)
    counted = torch.tensor([[True, True, True, False, False]])
    entity_direct.lift_terms(logs, counted, 0.001).sum().backward()  # type: ignore[no-untyped-call]
    assert logs.grad is not None
    assert logs.grad.tolist() == [[0.0, -1.0, -1.0, 0.0, 0.0]]


def test_a_bad_try_counts_in_full_only_above_the_floor() -> None:
    least = torch.ones(4)
    joint = torch.log(torch.tensor([0.5, 1e-9, 1e-9, 0.002]))
    advantage = torch.tensor([-1.0, -1.0, 1.0, -1.0])
    counts = entity_direct.least_counted(least, advantage, joint, 0.001)
    assert counts.tolist() == [1.0, 0.0, 1.0, 1.0]  # a good try under it still counts in full


def test_repeated_bad_tries_stop_at_the_floor() -> None:
    """The flaw itself: without the floor the odds of a badly tried answer fall without end."""
    base = replace(
        Settings(**PLANS["main-v34"]["ppo"]), minibatch_steps=64, policy_minibatch=64, epochs=1
    )
    found = {}
    for name, settings in (("floor", base), ("none", replace(base, odds_floor=0.0))):
        model = new_model(SMALL, 7)
        steps = play(Player(new_model(SMALL, 7)), 5, seed="0").steps
        menus = [pack_encoded(e) for s in steps for e in s.encoded]
        packed = next(p for p in menus if 2 < p.answers < 8)
        menu = Prepared([(packed, 0)], math.log(0.9), 0.0, big_picture=True)
        with torch.no_grad():
            logs = evaluate_menus(model, plan([menu]), torch.device("cpu"))[4]
        # The first answer is the good one; the last is tried and goes badly.
        bad = packed.answers - 1
        assert logs.shape[1] >= packed.answers
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
        critic = new_model(SMALL, 8)
        critic_optimizer = torch.optim.AdamW(critic.parameters(), lr=1e-3)
        ema = new_model(SMALL, 7)
        for seed in range(40):
            chunk = [replace(menu, advantage=0.1) for _ in range(12)]
            chunk += [
                replace(
                    menu,
                    factors=[(packed, bad)],
                    old_log_probability=math.log(0.0125),
                    advantage=-1.0,
                )
                for _ in range(4)
            ]
            out = fit(
                model,
                ema,
                optimizer,
                chunk,
                settings,
                torch.device("cpu"),
                seed,
                critic=critic,
                critic_optimizer=critic_optimizer,
                train_critic=False,
            )
        with torch.no_grad():
            logs = evaluate_menus(model, plan([menu]), torch.device("cpu"))[4]
        found[name] = float(logs[0, bad])
        assert ("mean_lift_loss" in out["direct"]) is (name == "floor")
    assert found["none"] < math.log(1e-5) < math.log(1e-4) < found["floor"]


def test_fights_are_held_only_while_many_odds_are_collapsed() -> None:
    steps = play(Player(new_model(SMALL, 7)), 5, seed="0").steps
    menus = [pack_encoded(e) for s in steps for e in s.encoded]
    fight, menu = [p for p in menus if 2 < p.answers < 8][:2]
    model = new_model(SMALL, 7)
    chunk = [
        Prepared([(fight, 0)], math.log(0.5), 0.0, advantage=x) for x in (1.0, -1.0) for _ in "ab"
    ] + [Prepared([(menu, 0)], math.log(0.5), 0.0, big_picture=True, advantage=0.1)] * 4
    for share, held in ((0.05, False), (0.5, True)):
        settings = replace(
            Settings(**PLANS["main-v34"]["ppo"]),
            minibatch_steps=8,
            policy_minibatch=2,
            sure_share=1,
        )
        report = {"menus": 4, "under_1_in_a_million": share}
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(entity_direct, "odds_report", lambda *a, r=report: r)
            critic = new_model(SMALL, 8)
            out = fit(
                model,
                new_model(SMALL, 7),
                torch.optim.AdamW(model.parameters(), lr=3e-3),
                list(chunk),
                settings,
                torch.device("cpu"),
                1,
                critic=critic,
                critic_optimizer=torch.optim.AdamW(critic.parameters(), lr=1e-3),
                train_critic=False,
            )
        assert (out["direct"].get("mean_hold_loss", 0) > 0) is held


def test_collapsing_odds_are_reported_and_raise_an_alarm() -> None:
    rows = [np.log([0.98, 0.02 - 1e-9, 1e-9]), np.array([0.0, -200.0]), None, np.array([0.0])]
    report = entity_direct.odds_report(rows, [(), (), (), ()])
    assert report["menus"] == 2 and report["under_1_in_a_million"] == 1.0
    assert report["least_likely_power_of_ten"] < -40
    assert entity_direct.odds_report(rows, [(2,), (1,), (), ()])["under_1_in_a_million"] == 0.0
    quiet: dict[str, Any] = {"rates": {}, "alarms": [], "alarm_names": []}
    loud = odds_alarm(quiet, {"direct": {"odds_before": report}})
    assert loud["alarm_names"] == ["odds:collapsing"] and "100%" in loud["alarms"][0]
    few = {"direct": {"odds_before": {**report, "under_1_in_a_million": 0.05}}}
    assert odds_alarm(quiet, few) == quiet == odds_alarm(quiet, {})


def test_the_control_check_reads_the_floor() -> None:
    plan_ = PLANS["control-v34"]
    entry: dict[str, Any] = {
        "round": 1,
        "tuning": {"values": {k: plan_["ppo"][k] for k in entity_tuning.V34_SETTINGS}},
        "fit": {"direct": {"mean_lift_loss": 0.1, "odds_before": {"menus": 5}}},
    }
    assert v34_problems(plan_, [entry]) == []
    assert len(v34_problems(plan_, [{"round": 1}])) == 2
