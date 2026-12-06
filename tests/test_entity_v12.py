"""main-v12: whole-game branches at more menus, more exploration and longer credit
outside fights, a per-game choice log and a fixed learning-rate schedule."""

from __future__ import annotations

import gzip
import json
import math
import sys
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from spireshift.entity_game import boss_deck, log_choice  # noqa: E402
from spireshift.entity_ppo import Settings  # noqa: E402
from spireshift.entity_training import (  # noqa: E402
    BRANCH_KINDS_V12,
    PLANS,
    decayed_rate,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from test_entity_learning import fake_trainer  # noqa: E402
from test_entity_v9 import own_game  # noqa: E402


def test_main_v12_is_main_v11_with_its_declared_switches() -> None:
    v11, v12 = PLANS["main-v11"], PLANS["main-v12"]
    different = {k for k in set(v11) | set(v12) if v11.get(k) != v12.get(k)}
    assert different == {
        "area",
        "train_prefix",
        "continue_from",
        "branch_points",
        "potion_pairs",
        "branch_horizon",
        "choice_log",
        "kept_records",
        "kept_test_records",
        "learning_rate_decay",
        "model",
        "ppo",
    }
    assert v12["continue_from"] == {"area": v11["area"], "round": "latest"}
    assert v12["model"] == {**v11["model"], "encoder": "entity-public-items-v3"}
    assert v12["potion_pairs"] == {"drink": 8, "discard": 6}
    assert (v12["kept_records"], v12["kept_test_records"]) == (4, 2)
    assert {k: v for k, v in v12["ppo"].items() if v11["ppo"].get(k) != v} == {
        "entropy": 0.02,
        "run_lam": 0.998,
        "discard_entropy": 0.01,
    }
    assert Settings(**v11["ppo"]).entropy == 0.01  # Discard keeps main-v11's weight
    assert v12["ppo"]["fight_entropy"] == 0.003
    assert v12["branch_horizon"] == "run"
    assert v12["branch_points"] == BRANCH_KINDS_V12
    assert set(v11["branch_points"]) < set(BRANCH_KINDS_V12)
    assert sum(BRANCH_KINDS_V12.values()) == 56
    control = PLANS["control-v12"]
    assert control["ppo"] == v12["ppo"]
    assert control["continue_from"] == v12["continue_from"]
    assert control["learning_rate_decay"] == v12["learning_rate_decay"]
    assert control["branch_horizon"] == "run" and control["choice_log"]
    assert control["model"] == v12["model"] and control["potion_pairs"]
    prefixes = [p["train_prefix"] for p in PLANS.values()]
    assert len(prefixes) == len(set(prefixes))


def test_the_learning_rate_follows_a_fixed_cosine_then_holds() -> None:
    decay = PLANS["main-v12"]["learning_rate_decay"]
    start = PLANS["main-v12"]["ppo"]["learning_rate"]
    assert decayed_rate(start, decay, 1) == pytest.approx(1.5e-4)
    assert decayed_rate(start, decay, 31) == pytest.approx((1.5e-4 + 3e-5) / 2)
    assert decayed_rate(start, decay, 61) == pytest.approx(3e-5)
    assert decayed_rate(start, decay, 200) == pytest.approx(3e-5)
    rates = [decayed_rate(start, decay, r) for r in range(1, 62)]
    assert all(a > b for a, b in zip(rates, rates[1:], strict=False))


def test_longer_credit_keeps_most_of_a_runs_ending_for_an_early_choice() -> None:
    v11, v12 = PLANS["main-v11"]["ppo"], PLANS["main-v12"]["ppo"]
    # About 117 choices outside fights in a game: the share of the ending's credit that
    # reaches the first of them.
    before = (v11.get("gamma", 0.999) * v11.get("run_lam", 0.99)) ** 117
    after = (0.999 * v12["run_lam"]) ** 117
    assert before < 0.3 < 0.65 < after


def card(name: str, upgraded: bool = False) -> dict[str, Any]:
    return {"name": name, "is_upgraded": upgraded, "definition_id": name.upper()}


def public(kind: str, labels: list[str], cards: list[dict[str, Any]] | None = None) -> Any:
    surface = {"cards": cards} if cards is not None else {}
    return {
        "candidates": [{"label": x} for x in labels],
        "context": {
            "interaction": {"kind": kind, "content": {"surface": surface}},
            "persistent": {
                "run": {"act": 1, "floor": 3},
                "player": {"hp": 50, "relics": [{"name": "Burning Blood"}]},
            },
            "reads": [
                {
                    "kind": "run_deck",
                    "content": {"cards": [card("Strike"), card("Bash", True), card("Defend")]},
                }
            ],
        },
    }


def test_the_choice_log_keeps_offers_answers_and_boss_decks() -> None:
    log: list[dict[str, Any]] = []
    reward = public(
        "card_reward_selection",
        ["Skip", "Take Inflame", "Take Anger+"],
        [card("Inflame"), card("Anger", True)],
    )
    log_choice(log, reward, 1)
    log_choice(log, public("relic_choice", ["Take Lantern", "Take Anchor"]), 0)
    log_choice(log, public("combat_turn", ["End turn"]), 0)  # fights are never logged
    log_choice(log, public("card_selection", ["Select Strike", "Select Defend"], [card("x")]), 0)
    assert log == [
        {
            "act": 1,
            "floor": 3,
            "kind": "card_reward_selection",
            "answers": ["Skip", "Take Inflame", "Take Anger+"],
            "chosen": "Take Inflame",
            "cards": ["Inflame", "Anger+"],
        },
        {
            "act": 1,
            "floor": 3,
            "kind": "relic_choice",
            "answers": ["Take Lantern", "Take Anchor"],
            "chosen": "Take Lantern",
        },
        {
            "act": 1,
            "floor": 3,
            "kind": "card_selection",
            "answers": ["Select Strike", "Select Defend"],
            "chosen": "Select Strike",
        },
    ]
    assert boss_deck(reward) == {
        "deck_cards": ["Bash+", "Defend", "Strike"],
        "relic_names": ["Burning Blood"],
        "hp": 50,
    }


def test_rounds_write_choice_logs_play_whole_game_branches_and_decay_the_rate(
    tmp_path: Path, monkeypatch: Any
) -> None:
    from spireshift import entity_game
    from spireshift.entity_model import EntityPolicy, ModelConfig

    decay = {"to": 1e-4, "rounds": 2}
    trainer = fake_trainer(
        tmp_path,
        monkeypatch,
        rounds=3,
        overlap=True,
        branch_points={"card_reward_selection": 2, "rest_site": 1},
        branch_horizon="run",
        choice_log=True,
        learning_rate_decay=decay,
        ppo={
            "minibatch_steps": 8,
            "decoupled": True,
            "credit": "two_level",
            "branch_share": 0.1,
            "learning_rate": 3e-4,
        },
    )
    jobs: list[dict[str, Any]] = []

    def game(job: dict[str, Any]) -> dict[str, Any]:
        saved = torch.load(job["model_path"], weights_only=False)
        module = EntityPolicy(ModelConfig(**saved["config"]))
        module.load_state_dict(saved["weights"])
        jobs.append(job)
        result = own_game(job, module, saved["model_id"])
        if job["kind"] == "run":
            boss = {"type": "boss", "floor": 17, "won": True, "deck_cards": ["Strike"]}
            result.update(choice_log=[{"kind": "rest_site", "chosen": "Rest"}], fights=[boss])
        return result

    monkeypatch.setattr(entity_game, "episode", game)
    progress = trainer.train()
    rates = [r["learning_rate"] for r in progress["rounds"]]
    assert rates == pytest.approx([3e-4, 2e-4, 1e-4])
    assert progress["schedule"]["learning_rate"] == pytest.approx(1e-4)
    assert all(j["choice_log"] for j in jobs if j["kind"] == "run")
    branches = [j for j in jobs if j["kind"] == "branch"]
    assert branches and all(j["branch_horizon"] == "run" for j in branches)
    logs = sorted(p.name for p in (tmp_path / "area" / "choice-log").iterdir())
    assert logs == ["r0001.json.gz", "r0002.json.gz", "r0003.json.gz"]
    rows = json.loads(gzip.decompress((tmp_path / "area/choice-log/r0002.json.gz").read_bytes()))
    assert len(rows) == 3
    assert rows[0]["choices"] == [{"kind": "rest_site", "chosen": "Rest"}]
    assert rows[0]["bosses"][0]["deck_cards"] == ["Strike"]
    fit = progress["rounds"][-1]["fit"]
    assert {"big_picture_mean_entropy", "fight_mean_entropy"} <= set(fit)
    assert all(
        v is None or (math.isfinite(v) and v >= 0)
        for v in (fit["big_picture_mean_entropy"], fit["fight_mean_entropy"])
    )


def test_a_branch_stops_at_the_boss_unless_declared_whole_game() -> None:
    source = (ROOT / "src/spireshift/entity_game.py").read_text()
    assert 'job.get("branch_horizon", "boss") == "boss"' in source
