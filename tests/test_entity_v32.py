"""main-v32 (docs/entity-learning-v32.md): one game program kept from game to game (game
build v69), each round's choices read once with most very sure fight choices left out,
mostly near-term credit, and every answer outside fights tried now and then."""

from __future__ import annotations

import copy
import math
import os
import random
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from spireshift import (  # noqa: E402
    entity_adapter,
    entity_game_build,
    entity_pooled_game,
    entity_tuning,
)
from spireshift.entity_choice_fast import (  # noqa: E402
    CHOOSER_FIELDS,
    SPEEDUPS_V2,
    SPEEDUPS_V3,
)
from spireshift.entity_model import new_model  # noqa: E402
from spireshift.entity_policy import Chooser, Player, even_mixture  # noqa: E402
from spireshift.entity_ppo import (  # noqa: E402
    Settings,
    fit,
    forced_step,
    minibatch,
    prepare,
    value_function,
    without_most_sure,
)
from spireshift.entity_speed_check import compare, paired  # noqa: E402
from spireshift.entity_training import (  # noqa: E402
    ADAPTER_V8,
    GAME_BUILD_V68,
    GAME_BUILD_V69,
    PLANS,
    Trainer,
    v31_problems,
    v32_problems,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from test_entity_learning import SMALL  # noqa: E402
from test_entity_v9 import recorded_run  # noqa: E402

CPU = torch.device("cpu")
V32 = Settings(**PLANS["main-v32"]["ppo"])


# --- plans ----------------------------------------------------------------------------------


def test_main_v32_is_main_v31_with_the_declared_changes() -> None:
    v31, v32 = PLANS["main-v31"], PLANS["main-v32"]
    changed = {k for k in {*v31, *v32} if v31.get(k) != v32.get(k)}
    assert changed == {
        "area",
        "train_prefix",
        "continue_from",
        "control_run",
        "speedups",
        "game_build",
        "adapter",
        "live_faster_learning",
        "explore_any",
        "ppo",
    }
    ppo = {k for k in {*v31["ppo"], *v32["ppo"]} if v31["ppo"].get(k) != v32["ppo"].get(k)}
    assert ppo == {"epochs", "policy_minibatch", "sure_share", "near_share", "tried_weight"}
    # One pass in halves makes as many updates as two passes in wholes did.
    assert V32.policy_minibatch * 2 == V32.minibatch_steps
    assert v32["continue_from"]["area"] == v31["area"] and v32["replaces"] == []
    control = PLANS["control-v32"]
    prefixes = [p["train_prefix"] for p in PLANS.values()]
    assert prefixes.count(v32["train_prefix"]) == prefixes.count(control["train_prefix"]) == 1


def test_the_v32_settings_are_live_and_each_change_can_be_turned_off() -> None:
    plan = PLANS["main-v32"]
    values = entity_tuning.defaults(plan, V32, 7.5e-5, 1.5e-5)
    assert {*entity_tuning.V32_FIELDS} <= set(values)
    off = {
        "epochs": 2,
        "policy_minibatch": 4096,
        "sure_share": 1.0,
        "near_share": 0.5,
        "tried_weight": 0.0,
        "explore_any": 0.0,
    }
    checked, problems = entity_tuning.check({**values, **off}, values)
    assert problems == []
    settings, tuned = entity_tuning.apply(V32, plan, checked)
    v31 = Settings(**PLANS["main-v31"]["ppo"])
    assert replace(settings, policy_minibatch=0) == v31 and tuned["explore_any"] == 0.0
    _, problems = entity_tuning.check({**values, "explore_any": 0.5, "epochs": 1.5}, values)
    assert len(problems) == 2
    older = entity_tuning.defaults(PLANS["main-v31"], v31, 7.5e-5, 1.5e-5)
    assert not {*entity_tuning.V32_FIELDS} & set(older)


# --- trying every answer outside fights -----------------------------------------------------


def menu(kind: str, labels: list[tuple[str, str]]) -> dict[str, Any]:
    return {
        "context": {"interaction": {"kind": kind, "content": {}}, "persistent": {}, "reads": []},
        "candidates": [
            {"verb": "activate", "label": label, "subject": {"role": role}}
            for role, label in labels
        ],
    }


def test_an_even_pick_is_mixed_in_and_recorded() -> None:
    logs = [math.log(0.999), math.log(0.001), -math.inf, math.log(1e-9)]
    mixed = [math.exp(v) for v in even_mixture(logs, (0, 1, 3), 0.03)]
    assert sum(mixed) == pytest.approx(1.0, abs=1e-6)
    assert mixed[2] == 0.0  # not in the group: only the policy draws it
    assert mixed[3] == pytest.approx(0.01, rel=1e-3) and mixed[0] == pytest.approx(0.97903)


def test_answers_are_tried_outside_fights_at_the_deck_and_path_menus_only() -> None:
    chooser = Chooser(Player(new_model(SMALL, 5)), "s")
    event = menu("event_option", [("option", "A"), ("option", "B"), ("potion", "Discard X")])
    chooser.potions = ((), (2,))
    assert chooser.tried(event) == ()  # off by default
    chooser.explore_any = 0.025
    assert chooser.tried(event) == ()  # the loop has not said the player is outside a fight
    chooser.fighting = False
    assert chooser.tried(event) == (0, 1)
    assert chooser.tried({**event, "context": {"interaction": {"kind": "reward_claim"}}}) == ()
    chooser.potions = ((1,), (2,))
    assert chooser.tried(event) == ()  # one answer besides the potions: nothing to try
    chooser.potions = ((), ())
    chooser.model = Player(new_model(SMALL, 5), greedy=True)
    assert chooser.tried(event) == ()  # tests always play the player's own best answer
    assert {"explore_any", "fighting"} <= CHOOSER_FIELDS


def test_only_training_games_try_answers_and_the_live_value_decides() -> None:
    trainer = Trainer.__new__(Trainer)
    trainer.plan = PLANS["main-v32"]
    assert trainer.exploration({})["explore_any"] == 0.025
    off = {"live_tuning": {"applied": {"explore_any": 0.0}}}
    assert "explore_any" not in trainer.exploration(off)
    trainer.plan = PLANS["main-v31"]
    assert "explore_any" not in trainer.exploration({})


# --- one pass, fewer sure choices, tried answers count --------------------------------------


def steps_of(settings: Settings, model: Any) -> list[Any]:
    runs = [recorded_run(Player(model), f"W{i}") for i in range(4)]
    return prepare(runs, value_function(model, CPU), settings)


def small(**changes: Any) -> Settings:
    common = {"minibatch_steps": 16, "death_credit": 0.0, "critic_epochs": 0}
    return Settings(**{**PLANS["main-v32"]["ppo"], **common, "policy_minibatch": 8, **changes})


def test_a_kept_sure_choice_counts_for_the_ones_left_out() -> None:
    model = new_model(SMALL, 61)
    settings = small()
    steps = [s for s in steps_of(settings, model) if not forced_step(s)]
    sure = [s for s in steps if not s.big_picture]
    many = [replace(s, old_log_probability=math.log(0.999)) for s in sure] * 200
    others = [s for s in steps if s.big_picture] + sure
    kept, left_out = without_most_sure([*others, *many], settings, random.Random(3))
    assert kept[: len(others)] == others and all(s.weight == 1.0 for s in others)
    counted = kept[len(others) :]
    assert len(counted) + left_out == len(many)
    assert {s.weight for s in counted} == {5.0} and all(s.weight == 1.0 for s in many)
    assert sum(s.weight for s in counted) == pytest.approx(len(many), rel=0.15)


def test_a_tried_answer_counts_in_full_outside_fights() -> None:
    model = new_model(SMALL, 62)
    settings = small()
    steps = steps_of(settings, model)
    for s in steps:
        s.proximal_log_probability = s.old_log_probability
    scale = {True: (0.0, 1.0), False: (0.0, 1.0)}
    least = minibatch(steps, settings, scale, True).least
    assert least is not None
    assert least.tolist() == [1.0 if s.big_picture else 0.0 for s in steps]
    assert minibatch(steps, replace(settings, tried_weight=0.0), scale, True).least is None


def test_the_update_reads_each_choice_once_in_smaller_updates() -> None:
    settings = small(sure_cap=0.05)  # nearly every fight choice counts as sure here
    model = new_model(SMALL, 63)
    steps = steps_of(settings, model)
    weights = [s.weight for s in steps]

    def learned(chosen: Settings) -> dict[str, Any]:
        player, critic = copy.deepcopy(model), new_model(SMALL, 64)
        work: dict[str, Any] = fit(
            player,
            copy.deepcopy(player),
            torch.optim.AdamW(player.parameters(), lr=1e-3),
            steps,
            chosen,
            CPU,
            seed=1,
            critic=critic,
            critic_optimizer=torch.optim.AdamW(critic.parameters(), lr=1e-3),
        )
        return work

    work = learned(settings)
    assert work["sure_steps_left_out"] > 0 and len(work["level_kls_by_pass"]) == 1
    assert work["steps"] + work["sure_steps_left_out"] + work["forced_steps_left_out"] == len(steps)
    assert work["updates"] == math.ceil(work["steps"] / 8)
    assert [s.weight for s in steps] == weights  # the critic's phase reads them unchanged
    whole = learned(replace(settings, sure_share=1.0))
    assert "sure_steps_left_out" not in whole and whole["steps"] > work["steps"]


# --- one program for many games -------------------------------------------------------------


def test_game_build_v69_lets_a_used_program_load_a_save() -> None:
    spec = entity_game_build.SPECS[entity_game_build.LOAD_RESET_PATCH]
    assert spec["patches"] == (
        *entity_game_build.SPECS[entity_game_build.DAMAGE_PATCH]["patches"],
        entity_game_build.LOAD_RESET_PATCH,
    )
    doc = entity_game_build.declaration(ROOT, GAME_BUILD_V69)  # checks the patch bytes
    assert doc["replaces"] == entity_game_build.declaration(ROOT, GAME_BUILD_V68)["replaces"]
    assert doc["build"]["report"] == spec["workspace"] + "/report.json"
    assert (ROOT / doc["evidence"]).exists()
    adapter = entity_adapter.declaration(ROOT, ADAPTER_V8)
    assert adapter["build"]["report"] == entity_adapter.WORKSPACE_V8 + "/report.json"
    patch = (ROOT / entity_game_build.LOAD_RESET_PATCH).read_text().splitlines()
    files = {line[6:] for line in patch if line.startswith(("--- a/", "+++ b/"))}
    assert files == {
        "src/Sts2Headless/Program.cs",
        "src/Sts2Headless/RunSimulator.cs",
    }
    # A load after another game starts from fresh progress, as every normal start does.
    added = [line[1:].strip() for line in patch if line.startswith("+")]
    assert "RunSimulator.NativeBenchmarkProfile.Install();" in added


class Program:
    """A stand-in for the long-lived helper."""

    made: list[Program] = []

    def __init__(self, ctx: dict[str, Any], folder: Path) -> None:
        folder.mkdir(parents=True)
        self.workspace, self.closed, self.cpu = folder, False, 0.0
        self.child = self
        self.ended = ""
        Program.made.append(self)

    def poll(self) -> None:
        return None

    def request(self, command: str, timeout: float = 0, **values: Any) -> dict[str, Any]:
        self.cpu += 1.5
        if command == "finish":
            return {"usage": {"native_cpu_seconds": self.cpu}}
        return {
            "snapshot": {"snapshot_id": self.cpu},
            "frame": {"observation": {"snapshot_id": self.cpu}},
        }

    def close(self) -> None:
        self.closed, self.ended = True, "closed"

    def stop(self) -> None:
        self.closed, self.ended = True, "stopped"


def test_a_program_plays_many_games_and_a_failed_game_takes_it_along(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    Program.made = []
    monkeypatch.setattr(entity_pooled_game, "pooled_worker", Program)
    monkeypatch.setattr(entity_pooled_game, "HELD", {})
    monkeypatch.setattr(entity_pooled_game, "GAMES", 3)
    game = entity_pooled_game.PooledGame
    for i in range(4):
        assert game.needs_start(tmp_path) is (i in (0, 3))
        one = game({}, tmp_path, tmp_path / f"aside-{i}")
        first = one.request("mount")
        frame = one.project(first["snapshot"], first["reads"], None, math.inf)
        assert frame["observation"] == first["snapshot"]
        with pytest.raises(ValueError, match="not the one just delivered"):
            one.project(first["snapshot"], None, None, math.inf)  # each screen is read once
        assert one.finish() == pytest.approx(3.0)  # this game's own processor time
        one.stop()
    assert [p.ended for p in Program.made] == ["closed", ""]  # replaced after three games
    assert not Program.made[0].workspace.exists()
    failed = game({}, tmp_path, tmp_path / "aside")
    failed.stop()
    assert Program.made[1].ended == "stopped" and (tmp_path / "aside").is_dir()
    assert game.needs_start(tmp_path)


def test_folders_of_programs_whose_process_is_gone_are_deleted(tmp_path: Path) -> None:
    hosts = tmp_path / entity_pooled_game.FOLDER
    for name in (f"{os.getpid()}-1", "99999999-1", "kept"):
        (hosts / name).mkdir(parents=True)
    assert entity_pooled_game.tidy(tmp_path) == 1
    assert {p.name for p in hosts.iterdir()} == {f"{os.getpid()}-1", "kept"}
    assert entity_pooled_game.tidy(tmp_path / "nothing") == 0


def test_the_live_check_compares_the_third_speedups_with_the_second() -> None:
    job = {"kind": "run", "seed": "S", "tag": "t", "speedups": SPEEDUPS_V3, "stream": "x"}
    fast, old = paired(job)
    assert (fast["speedups"], old["speedups"]) == (SPEEDUPS_V3, SPEEDUPS_V2)
    new_game = {"tag": "a", "status": "died", "steps": [{"value": 0.0}], "speedups": SPEEDUPS_V3}
    old_game = {**new_game, "tag": "b", "speedups": SPEEDUPS_V2}
    assert compare(new_game, old_game, v3=True)["identical"] is True
    other = {**old_game, "steps": [{"value": 0.1}]}
    assert compare(new_game, other, v3=True)["identical"] is False
    assert compare(new_game, new_game, v3=True)["identical"] is False  # not the declared path


# --- control check --------------------------------------------------------------------------


def test_the_control_check_reads_the_v32_changes() -> None:
    plan = PLANS["control-v32"]
    names = (*entity_tuning.V31_FIELDS, *entity_tuning.V32_FIELDS)
    entry: dict[str, Any] = {
        "round": 1,
        "speedups": SPEEDUPS_V3,
        "credit": {"near_share": 0.8},
        "fit": {
            "forced_steps_left_out": 9,
            "sure_steps_left_out": 4,
            "level_kls_by_pass": [[0.1, 0.1]],
        },
        "tuning": {"values": {name: 1 for name in names}},
    }
    assert v31_problems(plan, [entry]) == [] and v32_problems(plan, [entry]) == []
    assert len(v32_problems(plan, [{"round": 1}])) == 3
