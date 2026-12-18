"""main-v26: situated draws for pair sides, boss-marked map pairs, a max-HP reward,
Crystal Sphere save-start skip and save-failure log tidying (docs/entity-learning-v26.md)."""

from __future__ import annotations

import copy
import sys
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from spireshift import entity_ppo  # noqa: E402
from spireshift.entity_choice_fast import FastGuardV3, ScreenIds, trial_copy  # noqa: E402
from spireshift.entity_policy import Chooser, pack, situation  # noqa: E402
from spireshift.entity_ppo import (  # noqa: E402
    Settings,
    episode_rewards,
    luck_alignment,
    luck_report,
    reward_id,
)
from spireshift.entity_save_start import map_row, tidy_failures  # noqa: E402
from spireshift.entity_training import PLANS, control_verdict, v26_problems  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from test_entity_v9 import menu  # noqa: E402
from test_entity_v25 import ByMenu, shop, to_common  # noqa: E402

V25 = Settings(**PLANS["main-v25"]["ppo"])
V26 = Settings(**PLANS["main-v26"]["ppo"])


# --- plans --------------------------------------------------------------------------------


def test_main_v26_is_main_v25_with_the_four_changes() -> None:
    v25, v26 = PLANS["main-v25"], PLANS["main-v26"]
    changed = {k for k in {*v25, *v26} if v25.get(k) != v26.get(k)}
    assert changed == {
        "area",
        "train_prefix",
        "continue_from",
        "ppo",
        "situated_draws",
        "map_mark_boss",
        "tidy_save_failures",
    }
    assert v26["continue_from"] == {"area": "artifacts/entity-learning/main-v25", "round": "latest"}
    ppo = {k for k in {*v25["ppo"], *v26["ppo"]} if v25["ppo"].get(k) != v26["ppo"].get(k)}
    assert ppo == {"max_hp_reward"} and V26.max_hp_reward == pytest.approx(0.1 / 80)
    assert V25.max_hp_reward == 0.0
    prefixes = [p["train_prefix"] for p in PLANS.values()]
    control = PLANS["control-v26"]
    assert prefixes.count(v26["train_prefix"]) == prefixes.count(control["train_prefix"]) == 1
    assert control["continue_from"] == v26["continue_from"]
    assert control["situated_draws"] and control["map_mark_boss"]
    assert control["ppo"]["max_hp_reward"] == V26.max_hp_reward


# --- situated draws -----------------------------------------------------------------------


COUNT = iter(range(10**9))


def at(kind: str, floor: int, turn: int | None = None) -> dict[str, Any]:
    """A two-answer menu (each one different: the cycle guard withholds answers on a
    repeated identical menu); in a fight (``turn``) its context names the combat round."""
    public = menu(kind, floor)
    public["candidates"][0]["label"] += f" {next(COUNT)}"
    if turn is not None:
        public["context"]["interaction"]["content"] = {"context": {"kind": "combat", "round": turn}}
    return public


def test_a_situation_names_the_floor_menu_and_fight_turn() -> None:
    assert situation(at("rest_site", 5)) == ("a1|f5", "a1|f5|rest_site")
    assert situation(at("combat_turn", 6, 2)) == ("a1|f6", "a1|f6|combat_turn|r2")


def draws(chooser: Chooser, menus: list[dict[str, Any]]) -> list[int]:
    return [chooser(m)["effective_action_index"] for m in menus]


def test_situated_draws_line_up_after_an_extra_step() -> None:
    """Side b takes one extra step on floor 5; at floor 6 both sides draw alike again
    with situated draws, while a running count stays shifted."""
    later = [at("combat_turn", 6, t) for t in (1, 1, 2, 2, 3)] + [at("rest_site", 7)]
    a_menus = [at("card_reward_selection", 5), *later]
    b_menus = [at("card_reward_selection", 5), at("card_reward_selection", 5), *later]
    same_count = same_situated = 0
    for n in range(40):
        rows = []
        for situated in (False, True):
            a = Chooser(ByMenu(), f"a{n}")  # type: ignore[arg-type]
            b = Chooser(ByMenu(), f"b{n}")  # type: ignore[arg-type]
            for c in (a, b):
                to_common(c, f"common{n}")
                c.situated = situated
            got_a, got_b = draws(a, a_menus), draws(b, b_menus)
            rows.append(got_a[1:] == got_b[2:])
            if situated:
                assert a.label == b.label == "a1|f7|rest_site|0"
        same_count += rows[0]
        same_situated += rows[1]
    assert same_situated == 40 and same_count < 40


def test_repeated_draws_in_one_situation_are_distinct_and_counted() -> None:
    chooser = Chooser(ByMenu(), "s")  # type: ignore[arg-type]
    chooser.situated = True
    turn = at("combat_turn", 6, 1)
    labels = []
    for _ in range(3):
        chooser(turn)
        labels.append(chooser.label)
    assert labels == [f"a1|f6|combat_turn|r1|{k}" for k in range(3)]
    assert chooser.draws == 3  # the running count still advances (pair reports use it)
    chooser(at("rest_site", 7))
    assert chooser.seen == {"a1|f7|rest_site": 1}  # a new floor starts a new count


def test_a_trial_copy_keeps_its_own_situation_counts() -> None:
    ids = ScreenIds()
    chooser = Chooser(ByMenu(), "s", FastGuardV3(ids), identify=ids)  # type: ignore[arg-type]
    chooser.situated = True
    chooser(at("combat_turn", 6, 1))
    trial = trial_copy(chooser)
    trial(at("combat_turn", 6, 1))
    assert chooser.seen == {"a1|f6|combat_turn|r1": 1}
    assert trial.seen == {"a1|f6|combat_turn|r1": 2}


def test_training_runs_and_tests_keep_running_count_draws() -> None:
    chooser = Chooser(ByMenu(), "run")  # type: ignore[arg-type]
    chooser(shop())
    assert chooser.last is not None
    assert not chooser.situated and chooser.label == "" and chooser.last.draw == ""


# --- luck report and control check --------------------------------------------------------


def labelled(labels: list[str]) -> list[dict[str, Any]]:
    return [{"facts": {}}] + [{"facts": {"draw": x}} for x in labels]


def test_luck_alignment_by_count_and_by_situation() -> None:
    a = labelled(["f5|x|0", "f6|y|0", "f6|y|1"])
    b = labelled(["f5|x|0", "f5|x|1", "f6|y|0", "f6|y|1"])
    by_count, by_situation = luck_alignment(a, b)  # type: ignore[misc]
    assert by_count == pytest.approx(1 / 3) and by_situation == 1.0
    assert luck_alignment(labelled([]), b) is None
    report = luck_report({"rest": [(0.25, 0.75), (0.75, 1.0)]})
    assert report["pairs"] == 2 and report["same_luck_by_situation"] == pytest.approx(0.875)


def test_the_control_check_asks_for_shared_luck() -> None:
    good = {
        "branches": {"luck": {"pairs": 4, "same_luck_by_count": 0.3, "same_luck_by_situation": 0.8}}
    }
    assert v26_problems([good]) == []
    bad = copy.deepcopy(good)
    bad["branches"]["luck"]["same_luck_by_situation"] = 0.2
    assert v26_problems([bad])
    assert v26_problems([{"branches": {}}]) == ["no pair recorded the situations of its draws"]
    verdict = control_verdict({"rounds": 1, "situated_draws": True}, {"rounds": [{"round": 1}]})
    assert "no pair recorded the situations of its draws" in verdict["problems"]


# --- max HP -------------------------------------------------------------------------------


def test_a_max_hp_gain_at_full_hp_is_paid() -> None:
    def step(hp: int, max_hp: int) -> dict[str, Any]:
        return {"facts": {"floor": 5, "hp": hp, "max_hp": max_hp, "combat": False}}

    episode = {"status": "horizon", "steps": [step(80, 80)]}
    after = {"floor": 5, "hp": 87, "max_hp": 87, "combat": False}
    old = episode_rewards(episode, after)
    new = episode_rewards(episode, after, max_hp_reward=V26.max_hp_reward)
    assert old == [pytest.approx(0.0)]
    assert new[0] == pytest.approx(7 * 0.1 / 80)
    assert reward_id(V26) != reward_id(V25) and reward_id(V25) == entity_ppo.reward_id(V25)


# --- save starts --------------------------------------------------------------------------


def event_step(event: str) -> dict[str, Any]:
    public = menu("event_option", 4)
    public["context"]["interaction"]["content"] = {"context": {"event_id": event}}
    return {"factors": [(pack(public), 0)], "facts": {"kind": "event_option"}}


def test_crystal_sphere_rooms_have_no_save_start() -> None:
    def game(event: str) -> dict[str, Any]:
        mapped = {
            "factors": [(pack(menu("map_navigation", 3)), 0)],
            "facts": {"kind": "map_navigation"},
        }
        return {"steps": [mapped, event_step(event), event_step(event)]}

    assert map_row(game("ABYSSAL_BATHS"), 2) == 0
    assert map_row(game("CRYSTAL_SPHERE"), 2) is None


def test_earlier_save_failure_logs_are_tidied(tmp_path: Path) -> None:
    for name in ("r0003-b001-x0", "r0004-b002-x1", "r0005-b003-x0"):
        (tmp_path / "save-start-failures" / name / "probe" / "worker").mkdir(parents=True)
        (tmp_path / "save-start-failures" / name / "failure.json").write_text("{}")
    assert tidy_failures(tmp_path, 5) == 2
    kept = [p.parent.name for p in (tmp_path / "save-start-failures").glob("*/probe")]
    assert kept == ["r0005-b003-x0"]
    assert len(list((tmp_path / "save-start-failures").glob("*/failure.json"))) == 3
    assert tidy_failures(tmp_path / "missing", 5) == 0
