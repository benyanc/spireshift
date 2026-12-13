"""main-v10: main-v9 from main-v8 round 60 with value scale 1, a held learning rate,
capped branch weight, per-menu branch reports and three-test averages."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from spireshift.entity_model import new_model  # noqa: E402
from spireshift.entity_policy import Player  # noqa: E402
from spireshift.entity_ppo import Settings, fit, prepare, value_function  # noqa: E402
from spireshift.entity_training import (  # noqa: E402
    NEVER,
    PLANS,
    Trainer,
    recent_tests,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from test_entity_learning import SMALL  # noqa: E402
from test_entity_v9 import branch_episode, recorded_run  # noqa: E402


def test_main_v10_is_main_v9_from_v8_round_60_with_scale_1_held_rate_and_cap_16() -> None:
    v9, v10 = PLANS["main-v9"], PLANS["main-v10"]
    different = {k for k in set(v9) | set(v10) if v9.get(k) != v10.get(k)}
    assert different == {"area", "train_prefix", "continue_from", "plateau_rounds", "ppo"}
    assert v10["continue_from"] == {
        "area": "artifacts/entity-learning/main-v8",
        "round": 60,
        "inherit_schedule": True,
    }
    assert v10["plateau_rounds"] == NEVER
    assert {k: v for k, v in v10["ppo"].items() if v9["ppo"].get(k) != v} == {
        "value_scale": 1.0,
        "branch_weight_cap": 16.0,
    }
    control = PLANS["control-v10"]
    assert control["ppo"] == v10["ppo"]
    assert control["continue_from"] == {"area": "artifacts/entity-learning/main-v8", "round": 60}
    assert control["branch_points"] == PLANS["control-v9b"]["branch_points"]
    prefixes = [p["train_prefix"] for p in PLANS.values()]
    assert len(prefixes) == len(set(prefixes))
    Settings(**v10["ppo"])


def test_a_never_plateau_holds_the_learning_rate() -> None:
    def run(plateau: int) -> dict[str, Any]:
        trainer = SimpleNamespace(plan={"plateau_rounds": plateau, "max_runs_per_round": 768})
        optimizer = SimpleNamespace(param_groups=[{"lr": 3.75e-5}])
        schedule = {
            "learning_rate": 3.75e-5,
            "runs_per_round": 384,
            "best_floor": 23.6,
            "best_round": 0,
            "changes": [],
        }
        progress: dict[str, Any] = {"schedule": schedule, "rounds": []}
        for r in range(1, 61):  # training floors never beat the inherited best
            entry = {"round": r, "runs": {"mean_floor": 20.0}}
            Trainer.update_schedule(trainer, progress, entry, optimizer)  # type: ignore[arg-type]
            progress["rounds"].append(entry)
        return {**schedule, "lr": optimizer.param_groups[0]["lr"]}

    held = run(NEVER)
    assert held["learning_rate"] == held["lr"] == 3.75e-5 and held["changes"] == []
    halved = run(30)  # main-v9's rule halves after 30 flat rounds
    assert halved["learning_rate"] < 3.75e-5 and halved["changes"]


def test_last_three_tests_average_each_fixed_game_and_show_on_the_banner() -> None:
    from spireshift.entity_training import test_banner

    def test(r: int, floors: dict[str, int | None]) -> dict[str, Any]:
        return {
            "round": r,
            "games": len(floors),
            "mean_floor": 0,
            "games_detail": [{"seed": s, "maximum_floor": f} for s, f in floors.items()],
        }

    tests = [
        test(10, {"a": 10, "b": 20, "c": 30}),
        test(20, {"a": 13, "b": None, "c": 33}),  # b failed in this test
        test(30, {"a": 16, "b": 26, "c": 36}),
    ]
    assert recent_tests(tests[:2]) is None
    recent = recent_tests(tests)
    assert recent == {"rounds": [10, 20, 30], "games": 2, "mean_floor": 23.0}
    assert "last 3 tests (rounds 10-30) 23.0 ===" in test_banner(
        {**tests[-1], "last_3_tests": recent}
    )
    assert "last 3 tests" not in test_banner(tests[-1])


def test_branch_reports_name_the_menu_and_answers_of_each_pair() -> None:
    player = Player(new_model(SMALL, 31))
    episodes = []
    for i, menu in enumerate(("rest_site", "rest_site", "shop_inventory")):
        for side in (0, 1):
            e = branch_episode(player, side, f"p{i}", "horizon")
            episodes.append({**e, "branch": {**e["branch"], "menu": menu}})
    report: dict[str, Any] = {}
    prepare(
        episodes,
        lambda items: [0.25] * len(items),
        Settings(credit="two_level", branch_share=0.1),
        report=report,
    )
    assert report["compared"] == 3
    assert {k: v["compared"] for k, v in report["by_menu"].items()} == {
        "rest_site": 2,
        "shop_inventory": 1,
    }
    rows = report["compared_pairs"]
    assert [r["menu"] for r in rows] == ["rest_site", "rest_site", "shop_inventory"]
    for row in rows:
        if "tie" in row:  # main-v21: a tied pair names no better answer
            assert set(row) == {"menu", "tie", "answers", "gap"} and row["gap"] == 0.0
            continue
        assert set(row) == {"menu", "better", "worse", "gap"} and row["gap"] > 0
        assert row["better"] != row["worse"] or row["better"] is None


def test_branch_weight_is_capped() -> None:
    model = new_model(SMALL, 32)
    player = Player(model)
    runs = [recorded_run(player, f"W{i}") for i in range(3)]
    pairs = [branch_episode(player, s, f"p{i}", "horizon") for i in range(2) for s in (0, 1)]
    settings = Settings(
        credit="two_level", branch_share=0.5, branch_weight_cap=2.0, minibatch_steps=8
    )
    steps = prepare(runs + pairs, value_function(model, torch.device("cpu")), settings)
    ordinary = sum(s.big_picture and not s.branch for s in steps)
    assert ordinary / 4 > 2.0  # the declared share alone would weigh each more than 2
    ema = new_model(SMALL, 32)
    ema.load_state_dict(model.state_dict())
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    work = fit(model, ema, optimizer, steps, settings, torch.device("cpu"), seed=3)
    assert work["branch"]["weight_multiplier"] == 2.0
    assert math.isclose(
        work["branch"]["share_of_big_picture_loss"], round(8 / (8 + ordinary), 4), abs_tol=1e-4
    )
