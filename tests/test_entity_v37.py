"""main-v37 (docs/entity-learning-v37.md): one card offer taught behind several decks."""

from __future__ import annotations

import copy
import random
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from spireshift import entity_decks, entity_tuning  # noqa: E402
from spireshift.entity_decks import Lesson  # noqa: E402
from spireshift.entity_model import forward_all, new_model  # noqa: E402
from spireshift.entity_ppo import Prepared, Settings  # noqa: E402
from spireshift.entity_training import PLANS, v37_problems  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_entity_learning import SMALL  # noqa: E402
from test_entity_v36 import LABELS, library, names_of, scored_steps, screen, step  # noqa: E402

CPU = torch.device("cpu")


def test_main_v37_is_main_v36_with_deck_lessons_in_place_of_the_pull() -> None:
    v36, v37 = PLANS["main-v36"], PLANS["main-v37"]
    changed = {k for k in {*v36, *v37} if v36.get(k) != v37.get(k)}
    assert changed == {
        "area",
        "train_prefix",
        "continue_from",
        "control_run",
        "deck_lessons",
        "deck_judges",
        "ppo",
    }
    assert {k for k in v37["ppo"] if v36["ppo"].get(k) != v37["ppo"][k]} == {
        "score_weight",
        *entity_tuning.V37_FIELDS,
    }
    assert v37["continue_from"]["area"] == v36["area"] and v37["ppo"]["score_weight"] == 0.0
    assert v37["ppo"]["deck_last_act"] == 1 and v37["themes"] == v36["themes"]
    prefixes = [p["train_prefix"] for p in PLANS.values()]
    assert len(prefixes) == len(set(prefixes))


def offer(action: int, *deck: str, **facts: Any) -> dict[str, Any]:
    menu = {**screen(*deck), "candidates": [{"label": x} for x in LABELS]}
    return step("card_reward_selection", menu, action, **facts)


def game(action: int, *deck: str, floor: int = 3, act: int = 1) -> dict[str, Any]:
    taken = [] if action == 0 else [LABELS[action].removeprefix("Take ")]
    return {
        "kind": "run",
        "steps": [
            offer(action, *deck, floor=floor, act=act),
            step("map_navigation", screen(*deck, *taken), floor=floor, act=act),
        ],
    }


WORTH = {"Anger": 0.01, "Inferno": 0.0, "Rupture": 0.0}


def value_of(decks: list[Any]) -> list[float]:
    """Inferno is worth something only beside Bloodletting."""
    return [
        sum(WORTH.get(n, 0.0) for n in d) + 0.05 * ("Inferno" in d and "Bloodletting" in d)
        for d in decks
    ]


def lessons_of(games: list[dict[str, Any]], **changes: Any) -> tuple[list[Lesson], dict[str, Any]]:
    settings = replace(Settings(**PLANS["main-v37"]["ppo"]), **changes)
    texts = library("Anger", "Inferno", "Rupture")
    return entity_decks.make_lessons(
        games, [value_of], cast(Any, names_of), texts, settings, "seed"
    )


def test_an_offer_is_shown_behind_its_own_deck_and_other_games_decks() -> None:
    games = [
        game(1, "Strike"),
        game(0, "Strike", "Bloodletting", floor=4),
        game(2, "Defend", act=2),
        {**game(1, "Bash"), "kind": "own_fight"},
    ]
    kept = copy.deepcopy(games)
    lessons, report = lessons_of(games)
    assert games == kept  # the recorded screens stay as they were
    assert (report["rewards"], report["lessons"], report["decks"]) == (2, 2, 4)
    assert report["left_out"] == 0 and report["judges"] == 1 and report["judges_agree"] is None
    by_own = {tuple(cast(Any, x.menus[0])): x for x in lessons}
    first = by_own[("Strike",)]
    assert [list(cast(Any, m)) for m in first.menus] == [["Strike"], ["Strike", "Bloodletting"]]
    assert first.answers == (0, 1, 2, 3)
    assert first.forecasts == pytest.approx(
        np.array([[0.0, 0.01, 0.0, 0.0], [0.0, 0.01, 0.05, 0.0]]), abs=1e-6
    )
    second = by_own[("Strike", "Bloodletting")]
    assert second.forecasts[0] == pytest.approx([0.0, 0.01, 0.05, 0.0], abs=1e-6)


def test_the_number_of_offers_and_decks_is_bounded_and_repeatable() -> None:
    games = [game(1, "Strike", f"Card {n}", floor=n) for n in range(8)]
    lessons, report = lessons_of(games, deck_offers=3, deck_others=2)
    assert report["rewards"] == 8 and len(lessons) == 3
    assert all(len(x.menus) == 3 for x in lessons)
    again, _ = lessons_of(games, deck_offers=3, deck_others=2)
    assert [x.menus for x in again] == [x.menus for x in lessons]
    alone, report = lessons_of(games[:1])
    assert alone == [] and report["left_out"] == 1


def test_forecasters_are_averaged() -> None:
    settings = Settings(**PLANS["main-v37"]["ppo"])
    lessons, report = entity_decks.make_lessons(
        [game(1, "Strike"), game(1, "Strike", "Bloodletting")],
        [value_of, lambda decks: [3 * x for x in value_of(decks)]],
        cast(Any, names_of),
        library("Anger", "Inferno", "Rupture"),
        settings,
        "seed",
    )
    assert all(x.forecasts[:, 1] == pytest.approx(0.02) for x in lessons)
    assert report["judges"] == 2 and report["judges_agree"] == pytest.approx(1.0)


def test_the_terms_are_zero_at_the_forecasts_own_odds() -> None:
    table = torch.tensor([[0.0, 0.01, 0.02], [0.0, 0.03, 0.0]])
    # The third answer of the menu (say, a potion's Discard) is not taught.
    logs = torch.tensor([[0.0, 1.0, -3.0, 2.0], [5.0, 8.0, 1.0, 5.0]]).log_softmax(-1)
    apart, change = entity_decks.lesson_terms(logs, table, (0, 1, 3), 0.01)
    assert float(apart) == pytest.approx(0.0, abs=1e-6)
    assert float(change) == pytest.approx(0.0, abs=1e-6)
    # The same odds behind both decks: right on average, blind to the deck.
    blind = torch.tensor([[0.0, 2.0, 0.0, 1.0]] * 2).log_softmax(-1).requires_grad_()
    apart, change = entity_decks.lesson_terms(blind, table, (0, 1, 3), 0.01)
    assert apart.item() > 0.1 and change.item() > 0.1
    (apart + change).backward()  # type: ignore[no-untyped-call]
    grad = blind.grad
    assert grad is not None and torch.isfinite(grad).all()
    assert grad[1, 1] < 0 < grad[0, 1]  # likelier behind the second deck, less so the first


def real_lessons() -> tuple[list[Prepared], list[Lesson]]:
    """Saved menus paired up as if two decks stood behind one offer."""
    steps = [s for s in scored_steps() if s.factors[0][0]]
    menus = [s.factors[0][0].encoded() for s in steps]
    lessons = []
    for a, b in zip(menus[::2], menus[1::2], strict=False):
        table = np.array([[0.0, 0.01], [0.01, 0.0]], dtype=np.float32)
        lessons.append(Lesson((a, b), (0, 1), table))
    return steps, lessons


def test_the_step_learns_the_change_and_holds_the_other_choices() -> None:
    steps, lessons = real_lessons()
    assert len(lessons) >= 4
    settings = Settings(**{**PLANS["main-v37"]["ppo"], "deck_rate": 3e-3, "deck_passes": 5})
    anchors = entity_decks.anchors_of(steps, 100, random.Random(0))
    assert len(anchors) == len(steps)
    terms, reports = [], []
    for rate in (0.0, 3e-3):
        model, ema = new_model(SMALL, 7), new_model(SMALL, 7)
        before = entity_decks.lesson_report(model, lessons, CPU)
        report = entity_decks.fit_lessons(
            model, ema, lessons, anchors, replace(settings, deck_rate=rate), CPU, seed=1
        )
        reports.append(report)
        with torch.inference_mode():
            both = entity_decks.lesson_loss(model, lessons, settings, CPU)
        terms.append(sum(x.item() for x in both))
        moved = any(
            not torch.equal(a, b)
            for a, b in zip(model.parameters(), new_model(SMALL, 7).parameters(), strict=True)
        )
        assert moved == bool(rate)
        if rate:
            assert report["before"] == before and before["forecast_favourite_changes"] == 1.0
    assert reports[0] == {"lessons": 0, "updates": 0} and reports[1]["updates"] == 5
    assert terms[1] < terms[0] - 0.01


def test_the_anchor_keeps_menus_nearer_to_where_they_were() -> None:
    steps, lessons = real_lessons()
    anchors = entity_decks.anchors_of(steps, 100, random.Random(0))
    moved = []
    for weight in (0.0, 10.0):
        settings = Settings(deck_rate=3e-3, deck_passes=5, deck_anchor=weight)
        model = new_model(SMALL, 7)
        found = entity_decks.fit_lessons(model, model, lessons, anchors, settings, CPU, seed=1)
        moved.append(found["other_choices_moved"])
    assert 0 < moved[1] < moved[0]
    menu = [anchors[0].encoded()]
    start = torch.log_softmax(forward_all(model, menu, CPU)[0], -1).detach()
    assert entity_decks.drift(model, menu, [start[0]], CPU).item() == pytest.approx(0, abs=1e-6)
    assert entity_decks.drift(model, [], [], CPU).item() == 0


def test_the_older_critics_are_copied_into_the_runs_folder_once(tmp_path: Path) -> None:
    critic = new_model(SMALL, 3)
    area = tmp_path / "old"
    area.mkdir()
    torch.save({"round": 9, "critic": critic.state_dict()}, area / "trainer-state.pt")
    path = tmp_path / entity_decks.JUDGES
    assert entity_decks.load_judges(path, critic.config, CPU) == []
    entity_decks.keep_judges(path, [area])
    (area / "trainer-state.pt").unlink()
    entity_decks.keep_judges(path, [area])  # already kept: the old run is not needed again
    (judge,) = entity_decks.load_judges(path, critic.config, CPU)
    for a, b in zip(judge.parameters(), critic.parameters(), strict=True):
        assert torch.equal(a, b)
    assert not path.with_suffix(".part").exists()


def test_the_settings_are_live_and_bounded() -> None:
    plan, settings = PLANS["main-v37"], Settings(**PLANS["main-v37"]["ppo"])
    values = entity_tuning.defaults(plan, settings, 7.5e-5, 1.5e-5)
    assert all(values[k] == plan["ppo"][k] for k in entity_tuning.V37_FIELDS)
    checked, problems = entity_tuning.check({**values, "deck_rate": 0.0}, values)
    tuned, _ = entity_tuning.apply(settings, plan, {**checked, "deck_last_act": 2})
    assert problems == [] and tuned.deck_rate == 0.0 and tuned.deck_last_act == 2
    for wrong in ({"deck_temperature": 0.0}, {"deck_others": 0}, {"deck_offers": 1.5}):
        assert len(entity_tuning.check({**values, **wrong}, values)[1]) == 1
    older = PLANS["main-v36"]
    assert "deck_rate" not in entity_tuning.defaults(older, Settings(**older["ppo"]), 1e-4, 1e-5)


def test_the_control_check_reads_the_lessons() -> None:
    plan = PLANS["control-v37"]
    entry: dict[str, Any] = {
        "round": 1,
        "tuning": {"values": {k: plan["ppo"][k] for k in entity_tuning.V37_FIELDS}},
        "credit": {"decks": {"lessons": 5, "decks": 15, "judges": 3}},
        "fit": {
            "decks": {
                "updates": 2,
                "anchors": 9,
                "other_choices_moved": 0.001,
                "before": {"favourite_changes": 0.1},
            }
        },
    }
    assert v37_problems(plan, [entry]) == []
    entry["fit"]["decks"]["other_choices_moved"] = 0.2
    assert len(v37_problems(plan, [entry])) == 1
    assert len(v37_problems(plan, [{"round": 1}])) == 4
