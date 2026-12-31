"""main-v38 (docs/entity-learning-v38.md): deck lessons that leave the other choices as sure."""

from __future__ import annotations

import math
import random
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import pytest

torch = pytest.importorskip("torch")

from spireshift import entity_decks, entity_tuning  # noqa: E402
from spireshift.entity_decks import Anchor  # noqa: E402
from spireshift.entity_model import new_model  # noqa: E402
from spireshift.entity_ppo import Settings  # noqa: E402
from spireshift.entity_training import PLANS, v38_problems  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_entity_learning import SMALL  # noqa: E402
from test_entity_v36 import screen, step  # noqa: E402
from test_entity_v37 import real_lessons  # noqa: E402

CPU = torch.device("cpu")


def test_main_v38_is_main_v37_with_a_steadier_step() -> None:
    for name in ("main", "control"):
        old, new = PLANS[f"{name}-v37"], PLANS[f"{name}-v38"]
        changed = {k for k in {*old, *new} if old.get(k) != new.get(k)}
        assert changed - {"control_run"} == {"area", "train_prefix", "deck_steady", "ppo"}
        assert {k for k in new["ppo"] if old["ppo"].get(k) != new["ppo"][k]} == {
            "deck_anchor",
            *entity_tuning.V38_FIELDS,
        }
    assert PLANS["main-v38"]["continue_from"]["area"] == PLANS["main-v36"]["area"]
    prefixes = [p["train_prefix"] for p in PLANS.values()]
    assert len(prefixes) == len(set(prefixes))


def test_every_kind_of_choice_is_held_but_the_ones_being_taught() -> None:
    class Menu:
        action_tokens = 2

    def steps(kind: str, count: int, **facts: Any) -> list[dict[str, Any]]:
        return [step(kind, screen("Strike"), 0, **facts) for _ in range(count)]

    game = {
        "kind": "run",
        "steps": [
            *steps("combat", 9, act=1, in_fight=True),
            *steps("combat", 9, act=3, in_fight=True),
            *steps("card_reward_selection", 9, act=1),
            *steps("card_reward_selection", 2, act=2),
            *steps("shop_inventory", 1, act=1),
            *steps("map_navigation", 9, act=2),
        ],
    }
    found = entity_decks.anchors_by_kind(
        [game, {**game, "kind": "branch"}], cast(Any, lambda _: Menu()), 1, 4, random.Random(0)
    )
    kinds = [a.kind for a in found]
    assert {k: kinds.count(k) for k in kinds} == {
        "early fights": 4,
        "later card rewards": 2,
        "later fights": 4,
        "others": 4,
        "shops": 1,
    }


def test_kinds_that_became_less_sure_are_charged_and_both_ways_are_reported() -> None:
    steps, _ = real_lessons()
    model = new_model(SMALL, 7)
    menus = [s.factors[0][0].encoded() for s in steps][:6]
    anchors = [Anchor(m, "a" if i < 3 else "b") for i, m in enumerate(menus)]
    now = entity_decks.odds(model, menus, CPU)
    apart, looser = entity_decks.drift(model, anchors, now, CPU)
    assert (apart.item(), looser.item()) == pytest.approx((0, 0), abs=1e-5)
    surer = [torch.log_softmax(20 * x + torch.arange(len(x)), -1) for x in now]
    even = [torch.full_like(x, -math.log(len(x))) for x in now]
    for start, sign in ((surer, 1), (even, -1)):  # what the player was before
        apart, looser = entity_decks.drift(model, anchors, start, CPU)
        assert apart.item() > 0 and (looser.item() > 0.01) == (sign > 0)
        (apart + looser).backward()  # type: ignore[no-untyped-call]
        report = entity_decks.held_report(model, anchors, start, CPU)
        assert set(report["other_choices_looser"]) == {"a", "b"}
        assert all(sign * x > 0 for x in report["other_choices_looser"].values())
        assert report["other_choices_moved"] == pytest.approx(apart.item(), abs=1e-4)


def test_the_steady_step_closes_and_measures_on_choices_it_never_held() -> None:
    steps, lessons = real_lessons()
    anchors = [Anchor(a.menu, "x") for a in entity_decks.anchors_of(steps, 100, random.Random(0))]
    settings = Settings(**{**PLANS["main-v38"]["ppo"], "deck_rate": 3e-3, "deck_passes": 5})
    moved = []
    for anchor in (0.0, 10.0):
        model = new_model(SMALL, 7)
        chosen = replace(settings, deck_anchor=anchor)
        found = entity_decks.fit_lessons(model, model, lessons, anchors, chosen, CPU, seed=1)
        assert found["updates"] == 5
        assert found.get("closing_updates") == (40 if anchor else 0)
        moved.append(found["other_choices_moved"])
    assert 0 < moved[1] < moved[0]


def test_the_settings_are_live_and_bounded() -> None:
    settings = Settings(**PLANS["main-v38"]["ppo"])
    values = entity_tuning.defaults(PLANS["main-v38"], settings, 1e-4, 1e-4)
    assert (values["deck_steady"], values["deck_closing"]) == (0.25, 40)
    assert "deck_steady" not in entity_tuning.defaults(PLANS["main-v37"], settings, 1e-4, 1e-4)
    for name, bad in (("deck_steady", -1.0), ("deck_closing", 2.5), ("deck_closing", 201)):
        assert entity_tuning.check({**values, name: bad}, values)[1]


def test_the_control_check_reads_the_steadying() -> None:
    plan = PLANS["control-v38"]
    looser = {k: 0.001 for k in ("early fights", "later fights", "shops", "others", "cards")}
    work: dict[str, Any] = {"closing_updates": 40, "other_choices_looser": looser}
    live = {"values": {k: plan["ppo"][k] for k in entity_tuning.V38_FIELDS}}
    entry = {"round": 1, "tuning": live, "fit": {"decks": work}}
    assert v38_problems(plan, [entry]) == []
    looser["shops"] = 0.08
    assert len(v38_problems(plan, [entry])) == 1
    assert len(v38_problems(plan, [{"round": 1}])) == 3
