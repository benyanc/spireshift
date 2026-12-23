"""main-v29: main-v28 with its review's findings repaired (docs/entity-learning-v29.md):
start-of-fight choices inside the fight, unfinished pairs left out, alarms that see past
forced draws, the critic's optimizer rolled back with its weights, and game build v66."""

from __future__ import annotations

import copy
import math
import sys
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from spireshift.entity_fight import COMBAT_OWNER, fight_rule, owned_fight_step  # noqa: E402
from spireshift.entity_game import count_choice, count_upgrade  # noqa: E402
from spireshift.entity_model import new_model  # noqa: E402
from spireshift.entity_policy import Chooser, PairChooser, Player, pack  # noqa: E402
from spireshift.entity_ppo import (  # noqa: E402
    Prepared,
    Settings,
    branch_credit,
    fit_critic,
    follow_state,
    prepare,
    value_function,
)
from spireshift.entity_training import (  # noqa: E402
    ADAPTER_V5,
    GAME_BUILD_V65,
    GAME_BUILD_V66,
    PLANS,
    Trainer,
    behaviour_rates,
    behaviour_report,
    policy_shares,
    shown_alarms,
    v28_problems,
    v29_problems,
)
from spireshift.native_lookahead_diagnostic_v1 import fight_step  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from test_entity_learning import SMALL  # noqa: E402
from test_entity_v9 import recorded_run  # noqa: E402
from test_entity_v28 import (  # noqa: E402
    CANCEL,
    DISCARD,
    Fixed,
    cancel_side,
    deck,
    new_guard,
    smith_menu,
)

# --- plans ----------------------------------------------------------------------------------


def test_main_v29_is_main_v28_continued_with_the_repairs() -> None:
    v28, v29 = PLANS["main-v28"], PLANS["main-v29"]
    changed = {k for k in {*v28, *v29} if v28.get(k) != v29.get(k)}
    assert changed == {
        "area",
        "train_prefix",
        "continue_from",
        "replaces",
        "control_run",
        "fight_rule",
        "game_build",
        "adapter",
        "keep_probe_rounds",
        "ppo",
    }
    assert {k for k in v29["ppo"] if v28["ppo"].get(k) != v29["ppo"][k]} == {"finished_pairs_only"}
    assert v29["continue_from"] == {"area": v28["area"], "round": "latest"}
    assert v29["replaces"] == ["main-v27"] and v29["control_run"] == "control-v29"
    assert (v28["game_build"], v29["game_build"]) == (GAME_BUILD_V65, GAME_BUILD_V66)
    control = PLANS["control-v29"]
    assert control["continue_from"] == v29["continue_from"] and "replaces" not in control
    assert (control["fight_rule"], control["adapter"]) == (COMBAT_OWNER, ADAPTER_V5)
    assert Settings(**control["ppo"]).finished_pairs_only


def test_game_build_v66_declares_the_parasol_patch_on_top_of_v65() -> None:
    from spireshift import entity_adapter, entity_game_build

    spec = entity_game_build.SPECS[entity_game_build.PARASOL_PATCH]
    assert spec["patches"] == (
        *entity_game_build.SPECS[entity_game_build.COMBAT_START_PATCH]["patches"],
        entity_game_build.PARASOL_PATCH,
    )
    doc = entity_game_build.declaration(ROOT, GAME_BUILD_V66)  # checks the patch bytes
    earlier = entity_game_build.declaration(ROOT, GAME_BUILD_V65)
    assert doc["replaces"] == earlier["replaces"] and doc["build"]["report_id"]
    patch = (ROOT / entity_game_build.PARASOL_PATCH).read_text()
    touched = {line[6:] for line in patch.splitlines() if line.startswith(("--- a/", "+++ b/"))}
    assert touched == {"src/Sts2Headless/RunSimulator.cs"}
    adapter = entity_adapter.declaration(ROOT, ADAPTER_V5)
    assert adapter["build"]["report"] == entity_adapter.WORKSPACE_V5 + "/report.json"


# --- choices a fight asks for before its first turn --------------------------------------------


def at(kind: str, owner: str | None = None) -> dict[str, Any]:
    context = {} if owner is None else {"owner_kind": owner, "kind": "selection", "round": 1}
    return {
        "candidates": [],
        "context": {
            "interaction": {"kind": kind, "content": {"context": context}},
            "persistent": {"run": {"act": 1, "floor": 3, "act_definition_id": "A"}},
        },
    }


def test_an_opening_choice_belongs_to_its_fight_only_under_the_new_rule() -> None:
    walk = [
        (at("map_navigation"), False),
        (at("generated_card_choice", "combat"), True),
        (at("combat_turn", "combat"), True),
        (at("card_selection", "combat"), True),
        (at("reward_claim"), False),
    ]
    for rule, opening in ((owned_fight_step, True), (fight_step, False)):
        inside, here, seen = False, None, []
        for public, _ in walk:
            inside, here = rule(public, inside, here)
            seen.append(inside)
        expected = [want for _, want in walk]
        expected[1] = opening
        assert seen == expected
    # An event's or a shop's own card choice stays outside.
    assert owned_fight_step(at("card_selection", "shop"), False, None)[0] is False
    assert fight_rule(None) is fight_step and fight_rule(COMBAT_OWNER) is owned_fight_step
    with pytest.raises(ValueError, match="Unknown fight rule"):
        fight_rule("other")


def test_jobs_and_their_prefix_replays_carry_the_rule() -> None:
    from spireshift.entity_save_start import prefix_jobs

    trainer = Trainer.__new__(Trainer)
    trainer.plan = PLANS["main-v29"]
    assert trainer.fight_rule() == {"fight_rule": COMBAT_OWNER}
    side = {
        "kind": "branch",
        "seed": "SEED001",
        "speedups": "x",
        "start": {"recorded": [["d", 0]], "map_row": 0},
        "model_path": "m",
        "out": "o",
        **trainer.fight_rule(),
    }
    assert prefix_jobs([side], "r0002", "t")[0][0]["fight_rule"] == COMBAT_OWNER
    trainer.plan = PLANS["main-v28"]
    assert trainer.fight_rule() == {}


# --- upgrades and removals that did not finish ------------------------------------------------


def test_a_potion_on_the_upgrade_menu_does_not_end_the_count() -> None:
    menu = smith_menu()
    tally: dict[str, int] = {}
    assert count_upgrade(tally, menu, DISCARD) is True and tally == {}
    assert count_upgrade(tally, menu, 1) is False and tally == {"smith_upgraded": 1}
    assert count_upgrade(tally, menu, CANCEL) is False
    assert tally == {"smith_upgraded": 1, "smith_cancelled": 1}
    # The same for a shop's removal.
    menu["context"]["interaction"]["prompt"] = "Choose a card to Remove."
    counts: dict[str, int] = {}
    assert count_choice(counts, menu, DISCARD, True) is True
    assert "removal_cancelled" not in counts and "removal_confirmed" not in counts


def cancel_chooser(probs: list[float], stream: str = "y1") -> PairChooser:
    return PairChooser(
        Fixed(probs),  # type: ignore[arg-type]
        stream,
        pair=("y0", "y1"),
        side=1,
        group="cancel",
    )


def test_a_selected_card_whose_menu_vanished_is_not_a_finished_upgrade() -> None:
    selecting = smith_menu(potion=False)
    for c in selecting["candidates"][1:]:
        c["verb"], c["label"] = "select", c["label"].replace("Confirm", "Select")
    chooser = cancel_chooser([0.98, 0.01, 0.01])
    chooser(selecting)
    assert chooser.finished is False
    elsewhere = smith_menu(potion=False)
    elsewhere["context"]["interaction"] = {"kind": "map_navigation", "content": {}}
    for c in elsewhere["candidates"]:
        c["verb"] = "activate"
    chooser(elsewhere)
    assert chooser.finished is False and not chooser.upgrading


def report_for(episodes: list[dict[str, Any]], **settings: Any) -> tuple[list[Any], dict[str, Any]]:
    report: dict[str, Any] = {}
    steps = branch_credit(
        [([Prepared([], 0.0, 0.3)], e, None, i) for i, e in enumerate(episodes)],
        {},
        Settings(credit="two_level", branch_share=0.3, **settings),
        report,
    )
    return steps, report


def test_a_pair_teaches_only_when_its_sides_finished() -> None:
    w = 0.9 / 0.96
    rest, upgrade = cancel_side(0, w, 40), cancel_side(1, w, 70)
    assert follow_state(rest) is None and follow_state(upgrade) == "missing"
    for state, taught in (("finished", 2), ("unfinished", 0), (None, 0)):
        side = copy.deepcopy(upgrade)
        if state:
            side["follow_through"] = state
        steps, report = report_for([rest, side], finished_pairs_only=True)
        assert len(steps) == taught
        assert report["follow_through"]["upgrade_or_cancel"] == {state or "missing": 1}
        assert ("unfinished_dropped" in report) == (taught == 0)
        # Earlier plans learn from it as they did.
        assert len(report_for([rest, side])[0]) == 2


def test_removals_smiths_and_third_sides_must_finish_too() -> None:
    def side(n: int, **branch: Any) -> dict[str, Any]:
        episode = cancel_side(1, 0.5, 50)
        episode["branch"] = {"pair": "k", "side": n, "menu": "m", "weight": 0.5, **branch}
        return episode

    assert follow_state(side(0, commit_removal=True)) == "missing"
    assert follow_state(side(1, commit_removal=True)) is None
    assert follow_state(side(2, commit_removal=True, partner=0)) == "missing"
    assert follow_state(side(2, commit_removal=True, partner=1)) is None
    assert follow_state(side(0, commit_upgrade=True)) is None  # it did not answer Smith
    assert follow_state(side(0)) is None


# --- alarms ----------------------------------------------------------------------------------


def test_the_chooser_adds_up_what_the_policy_wanted() -> None:
    chooser = Chooser(Fixed([0.7, 0.1, 0.1, 0.1]), "s", new_guard())  # type: ignore[arg-type]
    chooser.skips = (0,)
    before = chooser.shares
    logs = [math.log(x) for x in (0.7, 0.1, 0.1, 0.1)]
    chooser.shares = chooser.watched(smith_menu(), logs)
    chooser.shares = chooser.watched(smith_menu(), logs)
    assert before == {}  # a trial copy sharing it is never changed
    menus, total = chooser.shares["skip"]
    assert menus == 2 and total == pytest.approx(1.4)
    rows = [{"policy_shares": {"removal": [40, 0.04]}}, {"policy_shares": {"removal": [60, 0.06]}}]
    assert policy_shares(rows) == {"removal": {"rate": 0.001, "menus": 100}}


def test_forced_removals_no_longer_hide_that_the_player_stopped_removing() -> None:
    """main-v28: 5% of removals were opened (all but a few forced), the policy wanted 0.1%."""
    seen = {**deck(90, opened=10), "removal_offered": 200}
    assert behaviour_report(seen, None)["alarms"] == []
    seen["policy_shares"] = {"removal": {"rate": 0.001, "menus": 200}}
    rates = behaviour_rates(seen)
    assert "removal_opened" not in rates and rates["removal_wanted"]["rate"] == 0.001
    report = behaviour_report(seen, None)
    assert report["alarms"] == ["the player almost never removes a card at a shop (0.1% of 200)"]
    # A test plays its own answers: the count itself, from its first test on.
    test = {**deck(90, opened=1), "removal_offered": 764}
    assert "almost never removes" in " ".join(behaviour_report(test, None)["alarms"])
    few = {**seen, "policy_shares": {"removal": {"rate": 0.0, "menus": 40}}}
    assert behaviour_report(few, None)["alarms"] == []


def test_a_standing_alarm_is_printed_when_new_and_every_tenth_round() -> None:
    alarm = {"alarms": ["text"], "alarm_names": ["removal_wanted:never"]}
    quiet: dict[str, Any] = {"alarms": [], "alarm_names": []}
    rounds = [{"round": 1, "behaviour": quiet}, {"round": 2, "behaviour": alarm}]
    assert shown_alarms(rounds) == ["text"]
    assert shown_alarms([*rounds, {"round": 3, "behaviour": alarm}]) == []
    assert shown_alarms([*rounds, {"round": 10, "behaviour": alarm}]) == ["text"]
    assert shown_alarms([]) == []


# --- the critic's rollback -------------------------------------------------------------------


def test_the_critics_optimizer_goes_back_with_its_weights() -> None:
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
    # A rate so high that every update makes the held-back error worse: the first weights win.
    optimizer = torch.optim.AdamW(critic.parameters(), lr=3.0)
    before = copy.deepcopy(critic.state_dict())
    work = fit_critic(critic, optimizer, train, held, settings, torch.device("cpu"), seed=1)
    assert work["updates"] > 0 and work["holdout_mse_best"] == work["holdout_mse_before"]
    assert all(torch.equal(before[k], v) for k, v in critic.state_dict().items())
    assert optimizer.state_dict()["state"] == {}  # no momentum left from the rejected updates


# --- control check ---------------------------------------------------------------------------


def test_the_control_check_needs_complete_records() -> None:
    plan = PLANS["control-v29"]
    entry: dict[str, Any] = {
        "round": 2,
        "runs": {"deck": {"policy_shares": {"rest": {"rate": 0.5, "menus": 3}}}},
        "branches": {
            "by_menu": {"upgrade_or_cancel": {"compared": 2}},
            "follow_through": {"upgrade_or_cancel": {"finished": 2}},
        },
    }
    assert v29_problems(plan, [entry]) == []
    broken = copy.deepcopy(entry)
    broken["runs"]["deck"] = {}
    broken["branches"]["follow_through"]["upgrade_or_cancel"] = {"finished": 1, "missing": 1}
    text = " | ".join(v29_problems(plan, [broken]))
    assert "own rates were not recorded" in text and "1 pair sides recorded no" in text
    assert "only 1 of 2 compared cancel pairs" in " | ".join(v28_problems(plan, {}, [broken]))
    assert pack(smith_menu())
