"""main-v31 (docs/entity-learning-v31.md): near-term credit mixed into the choices outside
fights, pairs that only measure, removals finished at least half the time, a run that stops
itself when it keeps backing out of upgrades, damage shown as plain facts in table rows of
their own, single answers neither scored nor trained, and game build v68."""

from __future__ import annotations

import copy
import math
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from spireshift import entity_adapter, entity_game_build, entity_tuning  # noqa: E402
from spireshift.entity_choice_fast import SPEEDUPS, SPEEDUPS_V2  # noqa: E402
from spireshift.entity_damage import damage_view  # noqa: E402
from spireshift.entity_encoder import FACT_ROWS, TABLE_ROWS, rows  # noqa: E402
from spireshift.entity_encoder_v2 import encode_v3  # noqa: E402
from spireshift.entity_model import (  # noqa: E402
    EntityPolicy,
    ModelConfig,
    collate,
    model_identity,
    new_model,
)
from spireshift.entity_policy import Player, removal_mixture  # noqa: E402
from spireshift.entity_ppo import (  # noqa: E402
    Settings,
    blended_advantages,
    fit,
    forced_step,
    prepare,
    two_level_advantages,
    value_function,
)
from spireshift.entity_speed_check import compare, paired  # noqa: E402
from spireshift.entity_training import (  # noqa: E402
    ADAPTER_V7,
    DRIFT,
    GAME_BUILD_V67,
    GAME_BUILD_V68,
    PLANS,
    Trainer,
    drift_stop,
    grow_facts,
    v30_problems,
    v31_problems,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from test_entity_learning import SMALL  # noqa: E402
from test_entity_v9 import branch_episode, recorded_run  # noqa: E402

CPU = torch.device("cpu")
V31 = Settings(**PLANS["main-v31"]["ppo"])


# --- plans ----------------------------------------------------------------------------------


def test_main_v31_is_main_v30_with_the_declared_changes() -> None:
    v30, v31 = PLANS["main-v30"], PLANS["main-v31"]
    changed = {k for k in {*v30, *v31} if v30.get(k) != v31.get(k)}
    counts = {
        "branch_points",
        "pick_pairs",
        "potion_pairs",
        "removal_pairs",
        "shop_pairs",
        "ancient_pairs",
        "rest_pairs",
        "skip_pairs",
        "cancel_pairs",
    }
    assert changed == counts | {
        "area",
        "train_prefix",
        "replaces",
        "control_run",
        "speedups",
        "damage_facts",
        "game_build",
        "adapter",
        "model",
        "live_near_credit",
        "stop_smith_cancel",
        "finish_rate",
        "ppo",
    }
    ppo = {k for k in {*v30["ppo"], *v31["ppo"]} if v30["ppo"].get(k) != v31["ppo"].get(k)}
    assert ppo == {"near_share", "near_lam", "pairs_teach", "skip_forced"}
    # The same starting player as main-v30, and neither earlier run's files are given up.
    assert v31["continue_from"] == v30["continue_from"] and v31["replaces"] == []
    assert (v31["game_build"], v31["adapter"]) == (GAME_BUILD_V68, ADAPTER_V7)
    total = 0
    for name in counts:
        value = v31[name]
        total += sum(value.values()) if isinstance(value, dict) else value
    assert total == 42
    control = PLANS["control-v31"]
    assert "replaces" not in control and not Settings(**control["ppo"]).pairs_teach
    prefixes = [p["train_prefix"] for p in PLANS.values()]
    assert prefixes.count(v31["train_prefix"]) == prefixes.count(control["train_prefix"]) == 1


def test_the_v31_settings_are_live_and_checked() -> None:
    plan = PLANS["main-v31"]
    values = entity_tuning.defaults(plan, V31, 7.5e-5, 1.5e-5)
    assert {*entity_tuning.V31_FIELDS} <= set(values)
    checked, problems = entity_tuning.check(
        {**values, "near_share": 0.25, "near_lam": 0.4, "runs_per_round": 512}, values
    )
    assert checked["near_share"] == 0.25 and checked["near_lam"] == V31.near_lam
    assert checked["runs_per_round"] == 512 and len(problems) == 1
    settings, _ = entity_tuning.apply(V31, plan, checked)
    assert settings.near_share == 0.25
    v30 = PLANS["main-v30"]
    older = entity_tuning.defaults(v30, Settings(**v30["ppo"]), 7.5e-5, 1.5e-5)
    assert not {*entity_tuning.V31_FIELDS} & set(older)


# --- credit ---------------------------------------------------------------------------------


def test_near_credit_is_mixed_outside_fights_only() -> None:
    rewards = [0.0, 0.1, 0.0, -0.2, 0.0, 0.0, 0.0, 1.0]
    values = [0.3, 0.25, 0.4, 0.2, 0.3, 0.5, 0.45, 0.6]
    fighting = [False, False, True, True, False, False, False, False]
    base = replace(V31, near_share=0.0)
    whole = two_level_advantages(rewards, values, 0.0, fighting, base, big_values=values)
    near = two_level_advantages(
        rewards, values, 0.0, fighting, replace(base, run_lam=0.97), big_values=values
    )
    assert blended_advantages(rewards, values, 0.0, fighting, base, values) == whole
    mixed = blended_advantages(rewards, values, 0.0, fighting, V31, values)
    for w, n, m, fight in zip(whole, near, mixed, fighting, strict=True):
        assert m == (w if fight else pytest.approx(0.5 * w + 0.5 * n))
    assert mixed[0] != whole[0]


def test_pairs_measure_but_do_not_teach_and_single_answers_are_left_out() -> None:
    model = new_model(SMALL, 61)
    player = Player(model)
    runs = [recorded_run(player, f"W{i}") for i in range(3)]
    sides = [branch_episode(player, x, f"p{k}", "died") for k in range(3) for x in (0, 1)]
    for episode in sides:
        episode["steps"][-1]["facts"]["floor"] = 40 if episode["branch"]["side"] == 0 else 2
    common = {"minibatch_steps": 16, "death_credit": 0.0, "critic_epochs": 0}
    settings = Settings(**{**PLANS["main-v31"]["ppo"], **common})
    teach = replace(settings, pairs_teach=True)
    report: dict[str, Any] = {}
    steps = prepare([*runs, *sides], value_function(model, CPU), settings, report=report)
    assert not any(s.branch for s in steps)
    assert sum(s.branch for s in prepare([*runs, *sides], value_function(model, CPU), teach)) == 3
    assert report["compared"] == 3
    forced = sum(forced_step(s) for s in steps)
    critic = new_model(SMALL, 62)
    work = fit(
        model,
        copy.deepcopy(model),
        torch.optim.AdamW(model.parameters(), lr=1e-3),
        steps,
        settings,
        CPU,
        seed=1,
        critic=critic,
        critic_optimizer=torch.optim.AdamW(critic.parameters(), lr=1e-3),
    )
    assert work["steps"] + forced == len(steps) and work["forced_steps_left_out"] == forced
    assert work["direct"]["certainty_before"]["menus"] > 0


# --- removals and the stop ------------------------------------------------------------------


def test_a_removal_is_finished_at_least_half_the_time() -> None:
    logs = [math.log(p) for p in (0.001, 0.003, 0.996)]  # two cards and Cancel
    mixed = [math.exp(v) for v in removal_mixture(logs, (0, 1), 0.5)]
    assert sum(mixed) == pytest.approx(1.0)
    assert 0.5 <= mixed[0] + mixed[1] < 0.51 and mixed[1] == pytest.approx(3 * mixed[0])
    assert mixed[2] > 0.49  # Cancel is still played, so the player learns about it too
    trainer = Trainer.__new__(Trainer)
    trainer.plan = PLANS["main-v31"]
    assert trainer.exploration({}) == {"explore_removal": 0.05, "finish_rate": 0.5}
    trainer.plan = PLANS["main-v30"]
    assert trainer.exploration({}) == {"explore_removal": 0.05, "finish_removal": True}


def test_the_run_stops_itself_when_it_keeps_backing_out_of_upgrades() -> None:
    def progress(*shares: float, stops: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        rounds = [
            {
                "round": i + 1,
                "runs": {"deck": {"smith_chosen": 1000, "smith_cancelled": round(1000 * s)}},
            }
            for i, s in enumerate(shares)
        ]
        return {"rounds": rounds, "stops": stops or []}

    calm = [0.1] * 5
    assert drift_stop(progress(*calm, 0.22, 0.25, 0.3, 0.35, 0.4), 0.2)
    assert drift_stop(progress(*calm, 0.22, 0.25, 0.19, 0.35, 0.4), 0.2) is None  # dipped
    assert drift_stop(progress(*[0.5] * 5, 0.4, 0.4, 0.3, 0.3, 0.25), 0.2) is None  # falling
    assert drift_stop(progress(0.3, 0.4, 0.5), 0.2) is None  # too few rounds
    rising = (*calm, 0.22, 0.25, 0.3, 0.35, 0.4)
    assert drift_stop(progress(*rising), 1.0) is None  # turned off
    stopped = [{"after_round": 10, "request": DRIFT}]
    assert drift_stop(progress(*rising, stops=stopped), 0.2) is None  # restarted on purpose


# --- damage facts ---------------------------------------------------------------------------


def fight_frame() -> dict[str, Any]:
    def card(slot: int, stats: dict[str, int]) -> dict[str, Any]:
        view = {"interaction:/context/player/hand/*": {"stats": stats}}
        return {
            "entity_id": {"public_slot": slot},
            "definition_id": "BASH",
            "properties": {"public_card_views": view},
        }

    bash = card(5, {"damage": 8, "on_0_hit": 12, "on_0_hits": 1, "on_0_loss": 7, "on_0_left": 13})
    bash["properties"]["public_card_views"]["interaction:/context/player/hand/*"]["stats"] |= {
        "on_1_hit": 8,
        "on_1_hits": 1,
        "on_1_loss": 6,
        "on_1_left": 0,
    }
    enemies = [
        {
            "entity_id": {"public_slot": 1},
            "definition_id": "NIBBIT",
            "hp": 20,
            "block": 5,
            "intents": [{"damage": 6, "total_damage": 12}],
        },
        {
            "entity_id": {"public_slot": 2},
            "definition_id": "SLIME",
            "hp": 6,
            "block": 0,
            "intents": [{"damage": 3}],
        },
    ]

    def play(target: int) -> dict[str, Any]:
        aim = {"role": "target", "entity": {"public_slot": target}}
        return {"verb": "play", "label": "Play Bash", "subject": bash, "arguments": [aim]}

    context = {"kind": "combat", "enemies": enemies, "player": {"block": 4, "hand": [bash]}}
    return {
        "actions": ["a", "b", "c"],
        "public_input": {
            "context": {
                "interaction": {"kind": "combat", "content": {"context": context}},
                "persistent": {"player": {"hp": 11}},
                "reads": [],
            },
            "candidates": [play(1), play(2), {"verb": "end_turn", "label": "End turn"}],
        },
    }


def test_damage_facts_say_what_each_answer_does_and_change_no_menu() -> None:
    frame = fight_frame()
    before = copy.deepcopy(frame)
    shown = damage_view(frame)
    assert frame == before and shown["actions"] == frame["actions"]
    first, second, end = shown["public_input"]["candidates"]
    assert first["preview"] == {"hit": 12, "hits": 1, "hp_loss": 7, "kills": False, "hp_left": 13}
    assert second["preview"] == {"hit": 8, "hits": 1, "hp_loss": 6, "kills": True, "hp_left": 0}
    ahead = {"incoming_damage": 15, "after_block": 11, "hp_after": 0, "would_die": True}
    assert end["preview"] == ahead
    fight = shown["public_input"]["context"]["interaction"]["content"]["context"]
    assert fight["player"]["ahead"] == ahead
    # The build's own keys are gone, the card's printed damage stays.
    assert "on_0_" not in str(shown) and "'damage': 8" in str(shown)
    # A number whose HP is another enemy's stops the game instead of misleading it.
    frame["public_input"]["context"]["interaction"]["content"]["context"]["enemies"].reverse()
    with pytest.raises(ValueError, match="does not belong"):
        damage_view(frame)


def without_facts(public: dict[str, Any]) -> dict[str, Any]:
    public = copy.deepcopy(public)
    for candidate in public["candidates"]:
        candidate.pop("preview", None)
    public["context"]["interaction"]["content"]["context"]["player"].pop("ahead", None)
    return public


def test_the_facts_have_table_rows_of_their_own() -> None:
    public = damage_view(fight_frame())["public_input"]
    with_facts, plain = encode_v3(public), encode_v3(without_facts(public))
    own = with_facts.table_row >= TABLE_ROWS
    assert own.any() and not (plain.table_row >= TABLE_ROWS).any()
    assert with_facts.table_row.max() < TABLE_ROWS + FACT_ROWS
    # Every older fact reads exactly as before.
    assert (with_facts.table_row[~own] == plain.table_row).all()
    assert (with_facts.weight[~own] == plain.weight).all()
    assert all(r < TABLE_ROWS for r in rows("hp#12"))
    assert all(r >= TABLE_ROWS for r in rows("fact:preview/hit#12"))


def test_a_grown_player_answers_exactly_as_before_and_can_learn_the_facts() -> None:
    small = replace(SMALL, encoder="entity-public-items-v3")
    model = new_model(small, 5)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for p in model.parameters():
        p.grad = torch.ones_like(p)
    optimizer.step()
    saved = {
        "config": dict(small.__dict__),
        "model": model.state_dict(),
        "ema": copy.deepcopy(model.state_dict()),
        "optimizer": optimizer.state_dict(),
        "critic": copy.deepcopy(model.state_dict()),
        "critic_optimizer": copy.deepcopy(optimizer.state_dict()),
    }
    assert grow_facts(saved, 0) is saved
    grown = grow_facts(saved, FACT_ROWS)
    config = ModelConfig(**grown["config"])
    assert config.as_dict()["fact_rows"] == FACT_ROWS and "fact_rows" not in small.as_dict()
    larger = EntityPolicy(config)
    larger.load_state_dict(grown["model"])
    assert saved["model"]["table.weight"].shape[0] == TABLE_ROWS  # the source is not changed
    public = damage_view(fight_frame())["public_input"]
    facts, plain = encode_v3(public), encode_v3(without_facts(public))
    with torch.no_grad():
        new = larger(collate([facts]))
        old = model(collate([plain]))
    assert all(torch.equal(a, b) for a, b in zip(new, old, strict=True))
    assert model_identity(larger) != model_identity(model)
    again = grow_facts(grown, FACT_ROWS)
    assert torch.equal(again["model"]["table.weight"], grown["model"]["table.weight"])
    # The optimizer goes on: old rows keep their averages, new ones start at none.
    step = torch.optim.AdamW(larger.parameters(), lr=1e-3)
    step.load_state_dict(grown["optimizer"])
    logits, _ = larger(collate([facts]))
    logits[0, 0].backward()
    step.step()
    assert float(larger.table.weight.detach()[TABLE_ROWS:].abs().sum()) > 0.0
    with pytest.raises(ValueError, match="added facts"):
        ModelConfig(fact_rows=7).as_dict()


def test_the_plan_turns_the_facts_on_for_every_game() -> None:
    trainer = Trainer.__new__(Trainer)
    trainer.plan = PLANS["main-v31"]
    assert trainer.fight_rule()["damage_facts"] is True
    trainer.plan = PLANS["main-v30"]
    assert "damage_facts" not in trainer.fight_rule()


# --- game build v68 and the speedups ---------------------------------------------------------


def test_game_build_v68_declares_the_damage_numbers_on_top_of_v67() -> None:
    spec = entity_game_build.SPECS[entity_game_build.DAMAGE_PATCH]
    assert spec["patches"] == (
        *entity_game_build.SPECS[entity_game_build.QUEUE_PATCH]["patches"],
        entity_game_build.DAMAGE_PATCH,
    )
    doc = entity_game_build.declaration(ROOT, GAME_BUILD_V68)  # checks the patch bytes
    earlier = entity_game_build.declaration(ROOT, GAME_BUILD_V67)
    assert doc["replaces"] == earlier["replaces"]
    assert doc["build"]["report"] == spec["workspace"] + "/report.json"
    assert (ROOT / doc["evidence"]).exists()
    adapter = entity_adapter.declaration(ROOT, ADAPTER_V7)
    assert adapter["build"]["report"] == entity_adapter.WORKSPACE_V7 + "/report.json"
    patch = (ROOT / entity_game_build.DAMAGE_PATCH).read_text().splitlines()
    files = {line[6:] for line in patch if line.startswith(("--- a/", "+++ b/"))}
    assert files == {"src/Sts2Headless/RunSimulator.cs"}


class Menu:
    def __init__(self, answers: int):
        self.answers = answers


def test_the_live_check_compares_the_second_speedups_with_the_first() -> None:
    job = {"kind": "run", "seed": "S", "tag": "t", "speedups": SPEEDUPS_V2, "stream": "x"}
    fast, old = paired(job)
    assert (fast["speedups"], old["speedups"]) == (SPEEDUPS_V2, SPEEDUPS)

    def game(speedups: str, single: float, many: float) -> dict[str, Any]:
        steps = [
            {"encoded": [Menu(1)], "value": single},
            {"encoded": [Menu(1), Menu(3)], "value": many},
        ]
        return {"tag": speedups, "status": "died", "steps": steps, "speedups": speedups}

    old_game = game(SPEEDUPS, 0.4, 0.5)
    assert compare(game(SPEEDUPS_V2, 0.0, 0.5), old_game, True)["identical"] is True
    assert compare(game(SPEEDUPS_V2, 0.0, 0.6), old_game, True)["identical"] is False
    assert compare(game(SPEEDUPS_V2, 0.0, 0.5), old_game)["identical"] is False


# --- control check --------------------------------------------------------------------------


def test_the_control_check_reads_the_v31_changes() -> None:
    plan = PLANS["control-v31"]
    names = (*entity_tuning.V30_FIELDS, *entity_tuning.V31_FIELDS)
    entry: dict[str, Any] = {
        "round": 2,
        "speedups": SPEEDUPS_V2,
        "credit": {"near_share": 0.5},
        "fit": {"direct": {"certainty_before": {"menus": 5}}, "forced_steps_left_out": 9},
        "tuning": {"values": {name: 1 for name in names}},
    }
    assert v31_problems(plan, [entry]) == [] and v30_problems(plan, [entry]) == []
    assert len(v31_problems(plan, [{"round": 1}])) == 4
    taught = copy.deepcopy(entry)
    taught["fit"]["direct"]["pairs"] = {"pairs": 2, "largest_push": 1.0}
    assert any("only measures" in p for p in v30_problems(plan, [taught]))


def test_a_save_starts_replay_sees_the_screens_its_source_game_saw() -> None:
    from spireshift.entity_save_start import prefix_jobs

    base = {
        "kind": "own_fight",
        "seed": "W000001",
        "start": {"recorded": [["d", 0], ["e", 1]], "map_row": 1},
        "model_path": "m",
        "out": "o",
        "fight_rule": "combat_owner_v1",
    }
    new = {**base, "speedups": SPEEDUPS_V2, "damage_facts": True}
    [prefix], owner = prefix_jobs([new], "r1", "x")
    assert owner == {0: 0} and prefix["damage_facts"] is True
    assert prefix["speedups"] == SPEEDUPS_V2 and prefix["fight_rule"] == "combat_owner_v1"
    [older], _ = prefix_jobs([{**base, "speedups": SPEEDUPS}], "r1", "x")
    assert "damage_facts" not in older and "speedups" not in older
