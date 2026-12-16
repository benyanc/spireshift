"""main-v23: a campfire pair's Smith side finishes its upgrade
(docs/entity-learning-v23.md)."""

from __future__ import annotations

import copy
import math
import sys
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("torch")

from spireshift.entity_policy import (  # noqa: E402
    PairChooser,
    pair_chooser,
    restricted_logs,
    upgrade_answers,
)
from spireshift.entity_training import PLANS, control_verdict  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from test_entity_v19 import rest_site  # noqa: E402

CANCEL, CARD_A, CARD_B = 0, 1, 2


def card_menu() -> dict[str, Any]:
    public = copy.deepcopy(rest_site())
    public["context"]["interaction"] = {"kind": "card_selection", "content": {}}
    public["candidates"] = [
        {"verb": verb, "label": label, "arguments": [], "subject": None}
        for verb, label in (
            ("cancel", "Cancel selection"),
            ("confirm", "Confirm Inflame"),
            ("confirm", "Confirm Strike"),
        )
    ]
    return public


class ByMenu:
    """A sampled player: Smith over Rest 50/50, and a card menu it would cancel 98%."""

    greedy = False
    model_id = "m"

    def encode(self, public: dict[str, Any]) -> Any:
        return public["context"]["interaction"]["kind"]

    def score(self, encoded: Any) -> tuple[list[float], list[float]]:
        if encoded == "rest_site":
            return [math.log(0.5), math.log(0.5)], [0.1]
        return [math.log(0.98), math.log(0.015), math.log(0.005)], [0.1]


def test_main_v23_is_main_v22_with_committed_smith_sides() -> None:
    v22, v23 = PLANS["main-v22"], PLANS["main-v23"]
    changed = {k for k in {*v22, *v23} if v22.get(k) != v23.get(k)}
    # save_starts (entity_save_start) changes how side games start, not what they play.
    assert changed == {"area", "train_prefix", "continue_from", "smith_commit", "save_starts"}
    assert v23["continue_from"] == {"area": "artifacts/entity-learning/main-v22", "round": "latest"}
    assert v23["smith_commit"] is True and v23["ppo"] == v22["ppo"]
    prefixes = [p["train_prefix"] for p in PLANS.values()]
    assert prefixes.count(v23["train_prefix"]) == 1
    assert prefixes.count(PLANS["control-v23"]["train_prefix"]) == 1
    control = PLANS["control-v23"]
    assert control["continue_from"] == v23["continue_from"] and control["smith_commit"]


def test_only_a_card_menu_with_a_cancel_is_limited() -> None:
    assert upgrade_answers(card_menu()) == (CARD_A, CARD_B)
    assert upgrade_answers(rest_site()) is None
    only_cancel = card_menu()
    only_cancel["candidates"] = only_cancel["candidates"][:1]
    assert upgrade_answers(only_cancel) is None
    logs = [math.log(0.98), math.log(0.015), math.log(0.005)]
    limited = restricted_logs(logs, (CARD_A, CARD_B))
    assert limited[CANCEL] == -math.inf
    assert [math.exp(v) for v in limited[1:]] == pytest.approx([0.75, 0.25])


def smith_side(commit: bool, seed: str = "x1") -> PairChooser:
    return PairChooser(
        ByMenu(),  # type: ignore[arg-type]
        seed,
        pair=("x0", "x1"),
        side=1,
        group="rest",
        commit_upgrade=commit,
    )


def test_a_committed_smith_side_upgrades_the_policys_card() -> None:
    cancelled = 0
    for n in range(40):
        stream = f"x1-{n}"
        plain = PairChooser(
            ByMenu(),  # type: ignore[arg-type]
            stream,
            pair=("x0", stream),
            side=1,
            group="rest",
        )
        assert plain(rest_site())["effective_action_index"] == 1  # Smith
        cancelled += plain(card_menu())["effective_action_index"] == CANCEL
        chooser = PairChooser(
            ByMenu(),  # type: ignore[arg-type]
            stream,
            pair=("x0", stream),
            side=1,
            group="rest",
            commit_upgrade=True,
        )
        assert chooser(rest_site())["effective_action_index"] == 1
        answer = chooser(card_menu())
        assert answer["effective_action_index"] in (CARD_A, CARD_B)
        # The recorded probability is the restricted draw's; the policy's is kept too.
        logs = [math.log(0.98), math.log(0.015), math.log(0.005)]
        limited = restricted_logs(logs, (CARD_A, CARD_B))
        assert answer["log_probability"] == pytest.approx(limited[answer["effective_action_index"]])
        assert answer["policy_log_probability"] == pytest.approx(
            logs[answer["effective_action_index"]]
        )
        # After the upgrade, a later campfire's card menu is the plain policy again.
        assert not chooser.upgrading and chooser.restricted(card_menu()) is None
    assert cancelled > 30  # without the commitment the side mostly backs out


def test_the_resting_side_and_other_pairs_are_unchanged() -> None:
    rest = PairChooser(
        ByMenu(),  # type: ignore[arg-type]
        "x0",
        pair=("x0", "x1"),
        side=0,
        group="rest",
        commit_upgrade=True,
    )
    assert rest(rest_site())["effective_action_index"] == 0  # Rest
    assert not rest.upgrading and rest.restricted(card_menu()) is None
    # Only the branch menu's own Smith commits: a later campfire's Smith is ordinary.
    later = smith_side(True)
    later.answered(card_menu(), CARD_A)
    later.answered(rest_site(), 1)
    assert not later.upgrading


def test_campfire_branches_carry_the_commitment() -> None:
    job: dict[str, Any] = {
        "stream": "x1",
        "pair_streams": ["x0", "x1"],
        "branch": {"side": 1, "group": "rest", "commit_upgrade": True},
    }
    chooser = pair_chooser(ByMenu(), job, None)  # type: ignore[arg-type]
    assert chooser.commit_upgrade
    del job["branch"]["commit_upgrade"]
    assert not pair_chooser(ByMenu(), job, None).commit_upgrade  # type: ignore[arg-type]


def test_the_control_check_asks_for_committed_smith_sides() -> None:
    plan = {"rounds": 1, "smith_commit": True}

    def verdict(cards: dict[str, Any]) -> list[str]:
        round_ = {
            "round": 1,
            "branches": {"by_menu": {"rest_or_smith": {"compared": 1, "smith_cards": cards}}},
            "own_fights": {"boss": {"act1": {"fights": 1, "failed": 0, "won": 1}}},
        }
        return list(control_verdict(plan, {"rounds": [round_]})["problems"])

    assert "no campfire pair's Smith side recorded its upgrade" in verdict({})
    tally = {"smith_better": 1, "other_better": 0, "ties": 0}
    assert any("cancelled" in p for p in verdict({"cancel": tally}))
    assert not any("Smith side" in p or "cancelled" in p for p in verdict({"Inflame": tally}))
