"""main-v13: removal pairs, potion pairs scored after the next elite or boss fight (with
replays), the lower Discard entropy weight and the grouped pairs' weight cap."""

from __future__ import annotations

import copy
import math
import random
import sys
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from spireshift.entity_policy import (  # noqa: E402
    CONTRACT,
    PairChooser,
    pack,
    removal_answers,
    sample_within,
    uniform,
)
from spireshift.entity_ppo import (  # noqa: E402
    Prepared,
    Settings,
    branch_credit,
    episode_rewards,
    normalized,
    score_check,
)
from spireshift.entity_sources import removal_menu, select_sources  # noqa: E402
from spireshift.entity_training import PLANS, decayed_rate  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
import test_entity_v9  # noqa: E402
from test_entity_learning import combat, fake_trainer  # noqa: E402
from test_entity_v9 import own_game, script  # noqa: E402
from test_entity_v12_inputs import Greedless, potion_menu  # noqa: E402


def shop(public: dict[str, Any]) -> dict[str, Any]:
    """A shop menu: buy a card, open the card removal, or close the inventory."""
    public = copy.deepcopy(public)
    public["context"]["interaction"]["kind"] = "shop_inventory"
    removal = {"public_slot": 40, "role": "card_removal", "label": None}
    public["candidates"] = [
        {"verb": "activate", "label": "Buy Anger for 50 gold", "arguments": []},
        {
            "verb": "open",
            "label": "Choose a card to remove for 100 gold",
            "arguments": [],
            "subject": removal,
        },
        {"verb": "cancel", "label": "Close shop inventory", "arguments": []},
    ]
    return public


def test_plans_declare_the_four_changes_on_top_of_main_v12() -> None:
    v12, v13 = PLANS["main-v12"], PLANS["main-v13"]
    different = {k for k in set(v12) | set(v13) if v12.get(k) != v13.get(k)}
    assert different == {
        "area",
        "train_prefix",
        "continue_from",
        "removal_pairs",
        "potion_score",
        "potion_replays",
        "learning_rate_decay",
        "ppo",
        "speedups",  # exact game speedups (entity_choice_fast): no learning change
    }
    assert v13["speedups"] == PLANS["control-v13"]["speedups"] == "entity_game_speedups_v1"
    assert v13["continue_from"] == {"area": v12["area"], "round": "latest"}
    assert (v13["removal_pairs"], v13["potion_score"], v13["potion_replays"]) == (
        8,
        "elite_boss",
        3,
    )
    assert v13["learning_rate_decay"] == {**v12["learning_rate_decay"], "continue": True}
    changed = {k for k in set(v12["ppo"]) | set(v13["ppo"]) if v12["ppo"].get(k) != v13["ppo"][k]}
    assert changed == {"discard_entropy", "group_weight_cap"}
    assert (v13["ppo"]["discard_entropy"], v13["ppo"]["group_weight_cap"]) == (0.003, 32.0)
    control = PLANS["control-v13"]
    assert control["continue_from"] == v13["continue_from"]
    assert control["ppo"] == v13["ppo"] and control["removal_pairs"] == 2
    assert control["potion_score"] == "elite_boss" and control["potion_replays"] == 3


def test_a_continued_schedule_picks_up_the_earlier_runs_cosine() -> None:
    decay = PLANS["main-v13"]["learning_rate_decay"]
    assert decayed_rate(1.5e-4, decay, 1, 20) == pytest.approx(decayed_rate(1.5e-4, decay, 21))
    assert decayed_rate(1.5e-4, decay, 41, 20) == pytest.approx(3e-5)


def test_removal_answers_name_the_shops_card_removal() -> None:
    public = shop(combat(60, 40, 12))
    assert removal_answers(public) == (1,)
    assert removal_answers(combat(60, 40, 12)) == ()


def test_a_removal_pair_draws_the_removal_on_side_0_and_anything_else_on_side_1() -> None:
    logs = [math.log(p) for p in (0.6, 0.01, 0.39)]
    drawn = []
    for side in (0, 1):
        chooser = PairChooser(
            Greedless(),  # type: ignore[arg-type]
            "s",
            pair=("x0", "x1"),
            side=side,
            group="remove",
        )
        chooser.removals = (1,)
        drawn.append(chooser.select(logs, f"{CONTRACT}|x{side}|0"))
        assert chooser.weight == pytest.approx(0.01)
    assert drawn[0] == 1
    assert drawn[1] == sample_within(logs, (0, 2), uniform(f"{CONTRACT}|x1|0"))


def removal_game(hp: int, side: int, status: str = "died") -> dict[str, Any]:
    blob = pack(shop(combat(60, 40, 12)))
    facts = {"floor": 5, "hp": hp, "max_hp": 80, "in_fight": False}
    return {
        "kind": "branch",
        "status": status,
        "steps": [{"factors": [(blob, 1 if side == 0 else 2)], "facts": facts}],
        "branch": {"pair": "r", "side": side, "group": "remove", "menu": "removal", "weight": 0.05},
    }


def test_branch_credit_scores_removal_pairs_against_the_critic() -> None:
    report: dict[str, Any] = {}
    entries = [([Prepared([], 0.0, 0.3)], removal_game(80, s), None, s) for s in (0, 1)]
    a, b = branch_credit(entries, {}, Settings(), report)
    # Each side dies at once and loses its HP potential (R = -0.1); V = 0.3.
    assert a.advantage == pytest.approx(0.05 * (-0.1 - 0.3))
    assert b.advantage == pytest.approx(0.95 * (-0.1 - 0.3))
    assert a.removal and b.removal and not a.potion and not a.in_fight
    assert report["by_menu"]["removal"]["compared"] == 1
    assert report["by_menu"]["removal"]["mean_result_gap"] == 0.0
    # main-v21: the tie is reported as a tie (both sides died), with its signed gap.
    assert report["by_menu"]["removal"]["ties"] == {"both_died": 1}
    assert report["by_menu"]["removal"]["group_answer"]["ties"] == 1
    scale = {"removal": (0.0, 2.0), "branch": (0.0, 1.0), "potion": (0.0, 1.0)}
    assert normalized(a, scale) == pytest.approx(a.advantage / 2.0)


def potion_game(side: int, hp: list[int], checkpoint: int | None, status: str) -> dict[str, Any]:
    """A drink pair's side: one step per entry of ``hp`` (floors 3, 4, ...)."""
    blob = pack(potion_menu(combat(60, 40, 12)))
    steps: list[dict[str, Any]] = [
        {
            "factors": [(blob, 3 if side == 0 else 0)],
            "facts": {"floor": 3, "hp": hp[0], "max_hp": 80, "in_fight": True},
        }
    ] + [
        {"facts": {"floor": 3 + i, "hp": h, "max_hp": 80, "in_fight": False}}
        for i, h in enumerate(hp)
        if i
    ]
    episode: dict[str, Any] = {
        "kind": "branch",
        "status": status,
        "steps": steps,
        "branch": {
            "pair": "p",
            "side": side,
            "potion": "drink",
            "menu": "potion_drink",
            "weight": 0.25,
            "score": "elite_boss",
            "replay": 0,
            "replays": 3,
        },
    }
    if checkpoint is not None:
        mark = combat(hp[checkpoint], 0, 0, floor=3 + checkpoint)
        mark["context"]["interaction"]["kind"] = "map_navigation"
        episode["checkpoint"] = {"decisions": checkpoint, "public": pack(mark)}
    return episode


def test_an_early_scored_potion_pair_is_scored_at_its_checkpoint_and_checked_at_the_end() -> None:
    games = [potion_game(0, [60, 60, 70, 10], 2, "died"), potion_game(1, [60, 50, 50], 2, "died")]
    entries = [([Prepared([], 0.0, 0.2)], g, None, i) for i, g in enumerate(games)]
    marked = {0: 0.5, 1: 0.4}  # the critic's value of each side's checkpoint menu
    report: dict[str, Any] = {}
    settings = Settings()
    a, b = branch_credit(entries, {}, settings, report, marked)

    def early(g: dict[str, Any], v: float) -> float:
        upto = {**g, "steps": g["steps"][:2], "status": "horizon"}
        facts = {"floor": 5, "hp": g["steps"][2]["facts"]["hp"], "max_hp": 80, "in_fight": False}
        return math.fsum(episode_rewards(upto, facts)) + v

    assert a.advantage == pytest.approx(0.25 * (early(games[0], 0.5) - 0.2))
    assert b.advantage == pytest.approx(0.75 * (early(games[1], 0.4) - 0.2))
    assert a.potion and a.replays == 3 and b.replays == 3
    check = report["score_check"]
    assert check["pairs"] == 1 and check["both_decided"] == 1
    # Early: side 0 is ahead (70 HP against 50, worth more); whole game: both died, side 0
    # with more floors, so the order agrees.
    assert check["same_order"] == 1


def test_an_early_scored_side_without_a_checkpoint_keeps_its_whole_result() -> None:
    games = [potion_game(0, [60, 0], None, "died"), potion_game(1, [60, 50, 50], 2, "died")]
    entries = [([Prepared([], 0.0, 0.2)], g, None, i) for i, g in enumerate(games)]
    a, _ = branch_credit(entries, {}, Settings(), {}, {1: 0.4})
    whole = math.fsum(episode_rewards(games[0], None))
    assert a.advantage == pytest.approx(0.25 * (whole - 0.2))
    with pytest.raises(ValueError, match="scoring menu"):
        branch_credit(entries, {}, Settings(), {}, {})


def test_score_check_counts_order_agreement() -> None:
    check = score_check([(0.1, 0.2), (0.1, -0.3), (0.0, 0.4), (-0.2, 1e-17)])
    assert check["pairs"] == 4 and check["early_ties"] == 1 and check["whole_ties"] == 1
    assert (check["both_decided"], check["same_order"]) == (2, 1)


# --- a round with removal pairs and replayed potion pairs -----------------------------------


def shop_script(act: int = 1) -> list[tuple[dict[str, Any], bool]]:
    out: list[tuple[dict[str, Any], bool]] = []
    for public, fighting in script(act):
        if not fighting and public["context"]["interaction"]["kind"] == "card_reward_selection":
            out.append((shop(public), fighting))
        out.append((potion_menu(public), fighting))
    return out


def test_sources_pick_removal_menus_only_when_the_removal_is_offered() -> None:
    games = [
        {
            "kind": "run",
            "status": "died",
            "seed": "S1",
            "tag": "t",
            "steps": [
                {
                    "factors": [(pack(shop(combat(60, 40, 12))), 0)],
                    "facts": {"kind": "shop_inventory", "in_fight": False, "act": 1, "floor": 5},
                },
                {
                    "factors": [(pack(potion_menu(combat(60, 40, 12))), 0)],
                    "facts": {"kind": "shop_inventory", "in_fight": False, "act": 1, "floor": 5},
                },
            ],
        }
    ]
    assert removal_menu(games[0], 0) and not removal_menu(games[0], 1)
    sources = select_sources(games, {"removal_pairs": 2}, random.Random(1), 1)
    assert [s["group"] for s in sources["branches"]] == ["remove"]
    assert sources["shortfall"] == {"removal": 1}


def test_rounds_play_removal_pairs_and_replayed_early_scored_potion_pairs(
    tmp_path: Path, monkeypatch: Any
) -> None:
    from spireshift import entity_game
    from spireshift.entity_model import EntityPolicy, ModelConfig

    monkeypatch.setattr(test_entity_v9, "script", shop_script)
    trainer = fake_trainer(
        tmp_path,
        monkeypatch,
        rounds=3,
        overlap=True,
        potion_pairs={"drink": 1},
        removal_pairs=1,
        potion_score="elite_boss",
        potion_replays=3,
        branch_horizon="run",
        ppo={
            "minibatch_steps": 8,
            "decoupled": True,
            "credit": "two_level",
            "branch_share": 0.1,
            "branch_weight_cap": 16.0,
            "group_weight_cap": 32.0,
            "fight_entropy": 0.003,
            "discard_entropy": 0.003,
        },
    )
    jobs: list[dict[str, Any]] = []

    def game(job: dict[str, Any]) -> dict[str, Any]:
        saved = torch.load(job["model_path"], weights_only=False)
        module = EntityPolicy(ModelConfig(**saved["config"]))
        module.load_state_dict(saved["weights"])
        jobs.append(job)
        result = own_game(job, module, saved["model_id"])
        branch = job.get("branch") or {}
        if branch.get("score") == "elite_boss" and job["branch_horizon"] != "elite_boss":
            # The pair played on to the end: its scoring menu is the last one it saw.
            result = {
                **result,
                "status": "died",
                "checkpoint": {"decisions": 1, "public": result["final_public"]},
            }
        return result

    monkeypatch.setattr(entity_game, "episode", game)
    progress = trainer.train()
    branches = [j for j in jobs if j["kind"] == "branch"]
    potions = [j for j in branches if "potion" in j["branch"]]
    removals = [j for j in branches if j["branch"].get("group") == "remove"]
    assert removals and all(j["branch"]["menu"] == "removal" for j in removals)
    assert all(j["branch_horizon"] == "run" for j in removals)
    # Each potion start: three pairs, the first played to the end, the others stopped.
    assert sorted({j["branch"]["replay"] for j in potions}) == [0, 1, 2]
    assert {j["branch_horizon"] for j in potions if j["branch"]["replay"] == 0} == {"run"}
    assert {j["branch_horizon"] for j in potions if j["branch"]["replay"] > 0} == {"elite_boss"}
    assert len({j["branch"]["pair"] for j in potions}) == len(potions) // 2
    for r in progress["rounds"][1:]:
        stats = r["fit"]["branch"]
        assert stats["potion_steps"] == 6 and stats["removal_steps"] == 2
        assert stats["group_weight_multiplier"] <= 32.0
        assert r["branches"]["score_check"]["pairs"] == 1
        assert set(r["branches"]["games"]["seconds_by_menu"]) >= {"potion_drink", "removal"}
