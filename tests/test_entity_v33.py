"""main-v33 (docs/entity-learning-v33.md): training games try answers more often at card
rewards and campfires than at the other menus outside fights."""

from __future__ import annotations

import dataclasses
import pickle
import sys
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from spireshift import entity_tuning  # noqa: E402
from spireshift.entity_choice_fast import CHOOSER_FIELDS  # noqa: E402
from spireshift.entity_encoder import (  # noqa: E402
    FACT_ROWS,
    TABLE_ROWS,
    Packed,
    pack_encoded,
)
from spireshift.entity_model import new_model  # noqa: E402
from spireshift.entity_policy import Chooser, Player  # noqa: E402
from spireshift.entity_ppo import Settings  # noqa: E402
from spireshift.entity_training import PLANS, Trainer, v33_problems  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_entity_learning import SMALL, play  # noqa: E402

MENUS = {"card_reward_selection": 0.05, "rest_site": 0.1}


def menu(kind: str) -> dict[str, Any]:
    return {"context": {"interaction": {"kind": kind}}, "candidates": [{}, {}, {}, {}]}


def test_main_v33_is_main_v32_with_the_declared_change() -> None:
    v32, v33 = PLANS["main-v32"], PLANS["main-v33"]
    changed = {k for k in {*v32, *v33} if v32.get(k) != v33.get(k)}
    assert changed == {"area", "train_prefix", "continue_from", "control_run", "explore_menus"}
    assert v33["continue_from"]["area"] == v32["area"] and v33["replaces"] == []
    prefixes = [p["train_prefix"] for p in PLANS.values()]
    assert len(prefixes) == len(set(prefixes))


def test_the_shares_are_live_and_bounded() -> None:
    plan = PLANS["main-v33"]
    settings = Settings(**plan["ppo"])
    values = entity_tuning.defaults(plan, settings, 7.5e-5, 1.5e-5)
    assert values["explore_menus"] == MENUS
    checked, problems = entity_tuning.check({**values, "explore_menus": {}}, values)
    assert problems == []
    assert entity_tuning.apply(settings, plan, checked)[1]["explore_menus"] == {}
    for wrong in ({"rest_site": 0.5}, {"reward_claim": 0.05}, 0.1):
        kept, problems = entity_tuning.check({**values, "explore_menus": wrong}, values)
        assert len(problems) == 1 and kept["explore_menus"] == MENUS
    older = entity_tuning.defaults(
        PLANS["main-v32"], Settings(**PLANS["main-v32"]["ppo"]), 7.5e-5, 1.5e-5
    )
    assert "explore_menus" not in older


def test_a_named_menu_uses_its_own_share_and_the_others_keep_theirs() -> None:
    chooser = Chooser(Player(new_model(SMALL, 5)), "s", explore_any=0.025, explore_menus=MENUS)
    chooser.fighting = False
    shares = {
        kind: chooser.try_share(menu(kind))
        for kind in ("card_reward_selection", "rest_site", "event_option", "reward_claim")
    }
    assert shares == {
        "card_reward_selection": 0.05,
        "rest_site": 0.1,
        "event_option": 0.025,
        "reward_claim": 0.0,
    }
    chooser.explore_any = 0.0
    assert chooser.tried(menu("rest_site")) == (0, 1, 2, 3)
    assert chooser.tried(menu("event_option")) == ()
    chooser.fighting = True
    assert chooser.tried(menu("rest_site")) == ()
    chooser.fighting = False
    chooser.model = Player(new_model(SMALL, 5), greedy=True)
    assert chooser.tried(menu("rest_site")) == ()  # tests play the player's own best answer
    assert "explore_menus" in CHOOSER_FIELDS


def test_only_a_run_that_declares_it_passes_the_shares_to_its_training_games() -> None:
    trainer = Trainer.__new__(Trainer)
    trainer.plan = PLANS["main-v33"]
    assert trainer.exploration({})["explore_menus"] == MENUS
    assert trainer.exploration({})["explore_any"] == 0.025
    off: dict[str, Any] = {"live_tuning": {"applied": {"explore_menus": {}}}}
    assert "explore_menus" not in trainer.exploration(off)
    trainer.plan = PLANS["main-v32"]
    assert "explore_menus" not in trainer.exploration({})


def test_the_control_check_reads_the_live_shares() -> None:
    plan = PLANS["control-v33"]
    entry: dict[str, Any] = {"round": 1, "tuning": {"values": {"explore_menus": MENUS}}}
    assert v33_problems(plan, [entry]) == []
    assert len(v33_problems(plan, [{"round": 1}])) == 1


def test_added_facts_no_longer_keep_an_encoding_whole() -> None:
    """main-v31's facts use table rows past 16 bits; the compact form holds them too."""
    answers = play(Player(new_model(SMALL, 7)), 5, seed="0")
    e = next(e for s in answers.steps for e in s.encoded if e.table_row.size > 8)
    table_row = e.table_row.copy()
    table_row[[1, 5, -1]] = TABLE_ROWS, TABLE_ROWS + 7, TABLE_ROWS + FACT_ROWS - 1
    facts = dataclasses.replace(e, table_row=table_row)
    packed = pack_encoded(facts)
    assert packed.raw is None and packed.high is not None and packed.high.size == 3
    assert packed.same(facts) and pickle.loads(pickle.dumps(packed)).same(facts)
    assert pack_encoded(packed) is packed
    # One kept whole by an earlier version becomes compact, and is still the same.
    again = pack_encoded(Packed(facts))
    assert again.raw is None and again.same(facts)
    # Rows that fit take no extra field, and rows past the layout are kept whole.
    assert pack_encoded(e).high is None
    table_row = table_row.copy()
    table_row[0] = 2 * TABLE_ROWS
    past = dataclasses.replace(e, table_row=table_row)
    assert pack_encoded(past).raw is past
