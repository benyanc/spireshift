"""main-v24: a larger, live share of the loss outside fights for pair decisions
(docs/entity-learning-v24.md)."""

from __future__ import annotations

import copy
import math
import sys
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from spireshift import entity_tuning  # noqa: E402
from spireshift.entity_model import new_model  # noqa: E402
from spireshift.entity_policy import Player  # noqa: E402
from spireshift.entity_ppo import Settings, fit, prepare, value_function  # noqa: E402
from spireshift.entity_training import PLANS, control_verdict  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from test_entity_learning import SMALL  # noqa: E402
from test_entity_v9 import branch_episode, recorded_run  # noqa: E402

V23 = Settings(**PLANS["main-v23"]["ppo"])
V24 = Settings(**PLANS["main-v24"]["ppo"])


def test_main_v24_is_main_v23_with_a_larger_live_pair_share() -> None:
    v23, v24 = PLANS["main-v23"], PLANS["main-v24"]
    changed = {k for k in {*v23, *v24} if v23.get(k) != v24.get(k)}
    assert changed == {"area", "train_prefix", "continue_from", "ppo", "live_branch_share"}
    assert v24["continue_from"] == {"area": "artifacts/entity-learning/main-v23", "round": "latest"}
    ppo = {k for k in {*v23["ppo"], *v24["ppo"]} if v23["ppo"].get(k) != v24["ppo"].get(k)}
    assert ppo == {"branch_share", "branch_weight_cap", "group_weight_cap"}
    assert (V23.branch_share, V24.branch_share) == (0.1, 0.3)
    assert V24.branch_weight_cap == V24.group_weight_cap == 64.0
    # The learning rate is unchanged: continued and held.
    assert v24["live_tuning"] == v23["live_tuning"]
    assert v24["live_tuning"]["learning_rate"]["hold"] is True
    prefixes = [p["train_prefix"] for p in PLANS.values()]
    assert prefixes.count(v24["train_prefix"]) == 1
    control = PLANS["control-v24"]
    assert prefixes.count(control["train_prefix"]) == 1
    assert control["continue_from"] == v24["continue_from"]
    assert control["save_starts"] and control["smith_commit"] and control["live_branch_share"]
    assert control["ppo"]["branch_share"] == 0.3


def test_the_pair_share_is_live_and_checked() -> None:
    plan = PLANS["main-v24"]
    values = entity_tuning.defaults(plan, V24, 7.5e-5, 1.5e-5)
    assert set(values) == {"schema", *entity_tuning.ALL_FIELDS} - {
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
    assert values["branch_share"] == 0.3
    assert values["branch_weight_cap"] == values["group_weight_cap"] == 64.0
    edited = {**copy.deepcopy(values), "branch_share": 0.45}
    checked, problems = entity_tuning.check(edited, values)
    assert problems == []
    tuned, _ = entity_tuning.apply(V24, plan, checked)
    assert tuned.branch_share == 0.45
    for bad in (0.7, -0.1, "0.3", True):
        checked, problems = entity_tuning.check({**values, "branch_share": bad}, values)
        assert [p.split(":")[0] for p in problems] == ["branch_share"]
        assert checked["branch_share"] == 0.3
    # Earlier plans do not have the field, so their files are unchanged.
    old = entity_tuning.defaults(PLANS["main-v23"], V23, 7.5e-5, 1.5e-5)
    assert "branch_share" not in old
    assert entity_tuning.apply(V23, PLANS["main-v23"], old)[0].branch_share == 0.1


def test_fit_gives_pairs_the_larger_share() -> None:
    model = new_model(SMALL, 28)
    player = Player(model)
    runs = [recorded_run(player, f"W{i}") for i in range(3)]
    pairs = [branch_episode(player, s, f"p{i}", "horizon") for i in range(6) for s in (0, 1)]
    settings = Settings(
        credit="two_level", branch_share=0.3, branch_weight_cap=64.0, minibatch_steps=8
    )
    steps = prepare(runs + pairs, value_function(model, torch.device("cpu")), settings)
    paired = [s for s in steps if s.branch]
    ema = new_model(SMALL, 28)
    ema.load_state_dict(model.state_dict())
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    work = fit(model, ema, optimizer, steps, settings, torch.device("cpu"), seed=3)
    ordinary = sum(s.big_picture and not s.branch for s in steps)
    expected = min(64.0, 0.3 / 0.7 * ordinary / len(paired))
    assert math.isclose(work["branch"]["weight_multiplier"], round(expected, 3))
    assert math.isclose(work["branch"]["share_of_big_picture_loss"], 0.3, abs_tol=1e-3)


def test_the_control_check_asks_for_the_live_share() -> None:
    plan: dict[str, Any] = {"rounds": 1, "live_branch_share": True, "ppo": {"branch_share": 0.3}}

    def verdict(values: dict[str, Any], taken: float | None) -> list[str]:
        round_: dict[str, Any] = {
            "round": 1,
            "tuning": {"values": values},
            "fit": {} if taken is None else {"branch": {"share_of_big_picture_loss": taken}},
            "own_fights": {"boss": {"act1": {"fights": 1, "failed": 0, "won": 1}}},
        }
        return list(control_verdict(plan, {"rounds": [round_]})["problems"])

    problems = verdict({}, None)
    assert "round 1: the v24 settings are not live" in problems
    assert any(p.startswith("pairs took None") for p in problems)
    assert any(p.startswith("pairs took 0.08") for p in verdict({"branch_share": 0.3}, 0.08))
    clean = verdict({"branch_share": 0.3}, 0.24)
    assert not any("v24" in p or p.startswith("pairs took") for p in clean), clean
