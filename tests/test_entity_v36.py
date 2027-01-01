"""main-v36 (docs/entity-learning-v36.md): card rewards taught by the critic's forecast for
every offered answer."""

from __future__ import annotations

import copy
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from spireshift import entity_scores, entity_tuning  # noqa: E402
from spireshift.entity_encoder import pack_encoded  # noqa: E402
from spireshift.entity_model import new_model  # noqa: E402
from spireshift.entity_policy import Player, pack  # noqa: E402
from spireshift.entity_ppo import Prepared, Settings, fit  # noqa: E402
from spireshift.entity_training import PLANS, v36_problems  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_entity_learning import SMALL, play  # noqa: E402

LABELS = ["Skip", "Take Anger", "Take Inferno", "Take Rupture"]


def card(name: str, slot: int = 1) -> dict[str, Any]:
    return {"name": name, "existing_enchantment": None, "entity_id": {"public_slot": slot}}


def map_screen(*names: str) -> dict[str, Any]:
    cards = [card(n, i) for i, n in enumerate(names)]
    return {
        "context": {
            "interaction": {"kind": "map_navigation"},
            "reads": [
                {"kind": "run_deck", "content": {"kind": "run_deck", "card_count": len(cards)}},
                {"kind": "other", "content": {}},
            ],
        },
        "candidates": [{"label": "Go"}],
    } | {"cards": cards}


def screen(*names: str) -> dict[str, Any]:
    out = map_screen(*names)
    out["context"]["reads"][0]["content"]["cards"] = out.pop("cards")
    return out


def names_of(public: dict[str, Any]) -> list[str]:
    deck = entity_scores.shown_deck(public)
    assert deck is not None and deck["card_count"] == len(deck["cards"])
    return [c["name"] for c in deck["cards"]]


def library(*names: str) -> dict[str, Any]:
    found: dict[str, Any] = {}
    entity_scores.learn_cards(found, {"cards": [card(n) for n in names]})
    return found


def step(kind: str, public: dict[str, Any], action: int = 0, **facts: Any) -> dict[str, Any]:
    return {"facts": {"kind": kind, "act": 1, **facts}, "factors": [(pack(public), action)]}


def reward(action: int, labels: list[str] = LABELS, **facts: Any) -> dict[str, Any]:
    menu = {"context": {}, "candidates": [{"label": x} for x in labels]}
    return step("card_reward_selection", menu, action, **facts)


def test_main_v36_is_main_v35_with_card_scores() -> None:
    v35, v36 = PLANS["main-v35"], PLANS["main-v36"]
    changed = {k for k in {*v35, *v36} if v35.get(k) != v36.get(k)}
    assert changed == {
        "area",
        "train_prefix",
        "continue_from",
        "control_run",
        "card_scores",
        "ppo",
    }
    assert {k for k in v36["ppo"] if v35["ppo"].get(k) != v36["ppo"][k]} == {
        *entity_tuning.V36_FIELDS
    }
    assert v36["continue_from"]["area"] == v35["area"]
    assert v36["themes"] == v35["themes"] and v36["ppo"]["score_last_act"] == 2
    prefixes = [p["train_prefix"] for p in PLANS.values()]
    assert len(prefixes) == len(set(prefixes))


def test_the_same_screen_is_asked_with_every_offered_card_in_the_deck() -> None:
    public = screen("Strike", "Anger", "Bash", "Anger")
    kept = copy.deepcopy(public)
    made = entity_scores.variants(public, LABELS, 1, library("Anger", "Inferno", "Rupture"))
    assert made is not None and public == kept  # the recorded screen stays as it was
    assert {i: names_of(p) for i, p in made} == {
        0: ["Strike", "Anger", "Bash"],  # the newest Anger is the one just taken
        1: ["Strike", "Anger", "Bash", "Anger"],
        2: ["Strike", "Anger", "Bash", "Inferno"],
        3: ["Strike", "Anger", "Bash", "Rupture"],
    }
    skipped = entity_scores.variants(
        screen("Strike"), LABELS, 0, library("Anger", "Inferno", "Rupture")
    )
    assert skipped is not None and names_of(skipped[0][1]) == ["Strike"]
    assert names_of(skipped[2][1]) == ["Strike", "Inferno"]
    assert made[0][1]["context"]["reads"][1] is public["context"]["reads"][1]


def test_a_reward_that_cannot_be_compared_is_left_out() -> None:
    known = library("Anger", "Inferno", "Rupture")
    assert entity_scores.variants(screen("Strike"), LABELS, 1, known) is None  # not in the deck
    assert entity_scores.variants(screen("Strike"), LABELS, 0, library("Anger")) is None
    other = [*LABELS, "Reroll"]
    assert entity_scores.variants(screen("Strike"), other, 4, known) is None
    bare = {"context": {"reads": []}, "candidates": []}
    assert entity_scores.variants(bare, LABELS, 0, known) is None
    marked = {"cards": [{**card("Bash"), "existing_enchantment": {"name": "Sharp"}}]}
    found: dict[str, Any] = {}
    entity_scores.learn_cards(found, marked)
    assert found == {}


def test_only_rewards_of_the_first_acts_followed_by_a_map_are_scored() -> None:
    go = step("map_navigation", screen("Strike"))
    other = ["Skip", "Take Bash"]
    fight = step("combat", screen("Strike"), in_fight=True)
    episode = {
        "steps": [
            reward(0),  # opened, left, and opened again: only the last answer counts
            reward(1),
            reward(1, other),
            go,
            reward(1),
            fight,  # a fight before the next map screen: its deck may differ
            go,
            reward(1, act=3),
            go,
        ]
    }
    assert entity_scores.rewards_of(episode, 2) == [(1, 3), (2, 3)]
    assert entity_scores.rewards_of(episode, 3) == [(1, 3), (2, 3), (7, 8)]
    assert entity_scores.rewards_of({"steps": [reward(1)]}, 2) == []


def test_every_answer_gets_the_forecast_of_its_own_deck() -> None:
    worth = {"Anger": 0.1, "Inferno": 0.5, "Rupture": 0.2}
    episode = {
        "steps": [
            reward(1),
            step("map_navigation", screen("Strike", "Anger")),
            reward(2),
            step("map_navigation", screen("Strike", "Anger", "Inferno")),
            reward(3, act=3),
            step("map_navigation", screen("Strike", "Anger", "Inferno", "Rupture")),
        ]
    }
    steps = [Prepared([], 0.0, 0.0, big_picture=True) for _ in episode["steps"]]
    texts = library("Rupture")

    def value_of(decks: list[Any]) -> list[float]:
        return [sum(worth.get(n, 0.0) for n in d) for d in decks]

    report = entity_scores.score_rewards(
        [(steps, episode)],
        value_of,
        cast(Any, names_of),
        texts,
        2,
    )
    assert dict(steps[0].scores) == pytest.approx({0: 0.0, 1: 0.1, 2: 0.5, 3: 0.2})
    assert dict(steps[2].scores) == pytest.approx({0: 0.1, 1: 0.2, 2: 0.6, 3: 0.3})
    assert steps[4].scores == () and steps[1].scores == ()
    assert (report["rewards"], report["scored"], report["forecasts"]) == (2, 2, 8)
    assert report["forecast_favourite_taken"] == 0.5
    assert set(texts) == {"Strike", "Anger", "Inferno", "Rupture"}


def test_the_odds_wanted_lean_toward_the_better_forecast_by_a_bounded_step() -> None:
    logs = np.log(np.array([0.5, 0.3, 0.1, 0.1]))
    aim = entity_scores.wanted(logs, [(0, 0.0), (1, 0.02), (2, 0.02)], 0.05)
    assert aim.sum() == pytest.approx(1.0) and aim[3] == 0.0
    moved = np.log(aim[:3]) - logs[:3]
    assert moved[1] - moved[0] == pytest.approx(0.02 / 0.05, abs=1e-5)
    assert moved[1] == pytest.approx(moved[2], abs=1e-5)
    even = entity_scores.wanted(logs, [(0, 0.3), (1, 0.3)], 0.05)
    assert even[:2] == pytest.approx([0.625, 0.375])  # no preference: nothing to change
    far = entity_scores.wanted(logs, [(0, 0.0), (1, 9.0)], 0.05)
    assert np.log(far[1] / far[0]) - np.log(0.6) == pytest.approx(2 * entity_scores.STEP, abs=1e-5)


def test_the_term_is_zero_at_the_wanted_odds_and_ignores_unscored_answers() -> None:
    logs = torch.log(torch.tensor([[0.2, 0.2, 0.6, 1e-9], [0.7, 0.1, 0.2, 1e-9]]))
    logs.requires_grad_()
    aim = torch.tensor([[0.5, 0.5, 0.0, 0.0], [0.25, 0.75, 0.0, 0.0]])
    terms = entity_scores.score_terms(logs, aim)
    assert terms.tolist()[0] == pytest.approx(0.0, abs=1e-6) and terms.tolist()[1] > 0.5
    terms.sum().backward()  # type: ignore[no-untyped-call]
    grad = logs.grad
    assert grad is not None and torch.isfinite(grad).all()
    assert grad[1, 0] > 0 > grad[1, 1] and grad[:, 2:].abs().sum() == 0


def scored_steps() -> list[Prepared]:
    out = []
    for n in range(6):
        for s in play(Player(new_model(SMALL, 7)), 2, seed=str(n)).steps:
            if len(s.encoded) == 1 and s.encoded[0].action_tokens > 1:
                menu = pack_encoded(s.encoded[0])
                one = Prepared([(menu, s.factors[0][1])], s.log_probability, 0.0, big_picture=True)
                out.append(replace(one, scores=((0, 0.0), (1, 1.0))))
    return out


def updated(weight: float, steps: list[Prepared]) -> tuple[Any, dict[str, Any]]:
    model, ema, critic = (new_model(SMALL, 7) for _ in range(3))
    settings = Settings(
        **{**PLANS["main-v36"]["ppo"], "score_weight": weight, "policy_minibatch": 16}
    )
    report = fit(
        model,
        ema,
        torch.optim.AdamW(model.parameters(), lr=1e-3),
        [replace(s) for s in steps],
        settings,
        torch.device("cpu"),
        seed=1,
        critic=critic,
        critic_optimizer=torch.optim.AdamW(critic.parameters(), lr=1e-3),
        train_critic=False,
    )
    return model, report


def margin(model: Any, steps: list[Prepared]) -> float:
    from spireshift.entity_ppo import proximal_log_probabilities

    rows: list[Any] = []
    proximal_log_probabilities(
        model, [replace(s) for s in steps], Settings(), torch.device("cpu"), rows
    )
    return float(np.mean([r[1] - r[0] for r in rows]))


def test_the_update_moves_the_odds_toward_the_forecasts_favourite() -> None:
    steps = scored_steps()
    assert len(steps) >= 8
    plain, before = updated(0.0, steps)
    taught, after = updated(10.0, steps)
    assert margin(taught, steps) > margin(plain, steps) + 0.05
    assert "mean_score_loss" in after["direct"] and "mean_score_loss" not in before["direct"]
    assert after["direct"]["scores_before"]["rewards"] == len(steps)
    assert "scores_before" not in before["direct"]
    # Without scores the update is main-v35's, whatever the weight.
    bare = [replace(s, scores=()) for s in steps]
    same, _ = updated(10.0, bare)
    for a, b in zip(plain.parameters(), same.parameters(), strict=True):
        assert torch.equal(a, b)


def test_the_settings_are_live_and_bounded(tmp_path: Path) -> None:
    plan, settings = PLANS["main-v36"], Settings(**PLANS["main-v36"]["ppo"])
    values = entity_tuning.defaults(plan, settings, 7.5e-5, 1.5e-5)
    assert [values[k] for k in entity_tuning.V36_FIELDS] == [10.0, 0.05, 2]
    checked, problems = entity_tuning.check({**values, "score_weight": 0.0}, values)
    tuned, _ = entity_tuning.apply(settings, plan, {**checked, "score_last_act": 3})
    assert problems == [] and tuned.score_weight == 0.0 and tuned.score_last_act == 3
    for wrong in ({"score_temperature": 0.0}, {"score_last_act": 4}, {"score_last_act": 1.5}):
        assert len(entity_tuning.check({**values, **wrong}, values)[1]) == 1
    older = PLANS["main-v35"]
    assert "score_weight" not in entity_tuning.defaults(older, Settings(**older["ppo"]), 1e-4, 1e-5)
    assert entity_scores.load_library(tmp_path / "none.json") == {}
    (tmp_path / "some.json").write_text(json.dumps(library("Bash")))
    assert set(entity_scores.load_library(tmp_path / "some.json")) == {"Bash"}


def test_the_control_check_reads_the_scores() -> None:
    plan = PLANS["control-v36"]
    entry: dict[str, Any] = {
        "round": 1,
        "tuning": {"values": {k: plan["ppo"][k] for k in entity_tuning.V36_FIELDS}},
        "credit": {"scores": {"scored": 5, "mean_spread": 0.05}},
        "fit": {"direct": {"mean_score_loss": 0.001, "scores_before": {"rewards": 5}}},
    }
    assert v36_problems(plan, [entry]) == []
    assert len(v36_problems(plan, [{"round": 1}])) == 3
