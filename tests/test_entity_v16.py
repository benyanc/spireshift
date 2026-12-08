"""main-v16: a lower entropy bonus outside fights, the critic's own learning-rate
schedule, live settings read between rounds, and the critic accuracy reports."""

from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from spireshift import entity_tuning  # noqa: E402
from spireshift.entity_ppo import Settings, critic_accuracy, fit_quality  # noqa: E402
from spireshift.entity_training import (  # noqa: E402
    PLANS,
    control_verdict,
    short_round,
    tuning_line,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))


def plan_values(rate: float = 9e-5) -> dict[str, Any]:
    plan = PLANS["main-v16"]
    return entity_tuning.defaults(plan, Settings(**plan["ppo"]), rate)


# --- plans --------------------------------------------------------------------------------


def test_plans_declare_the_v16_changes_on_top_of_main_v15() -> None:
    v15, v16 = PLANS["main-v15"], PLANS["main-v16"]
    different = {k for k in set(v15) | set(v16) if v15.get(k) != v16.get(k)}
    assert different == {
        "area",
        "train_prefix",
        "continue_from",
        "learning_rate_decay",
        "ppo",
        "live_tuning",
        "critic_report",
    }
    assert {k for k in v15["ppo"] if v15["ppo"][k] != v16["ppo"][k]} == {"entropy"}
    assert v15["ppo"]["entropy"] == 0.02 and v16["ppo"]["entropy"] == 0.007
    assert v16["continue_from"] == {"area": "artifacts/entity-learning/main-v15", "round": "latest"}
    assert v16["learning_rate_decay"] is None
    control = PLANS["control-v16"]
    assert control["live_tuning"] == v16["live_tuning"] and control["critic_report"]
    assert control["ppo"] == v16["ppo"]
    prefixes = [p.get("train_prefix") for p in PLANS.values()]
    assert prefixes.count(v16["train_prefix"]) == prefixes.count(control["train_prefix"]) == 1


def test_the_first_settings_file_holds_the_plans_values() -> None:
    values = plan_values(8.8e-5)
    v16 = PLANS["main-v16"]
    assert values["learning_rate"] == {
        "start": 8.8e-5,  # main-v15's current rate: the player continues without a jump
        "rounds": 50,
        "floor": 5e-5,
        "hold": False,
    }
    assert values["critic_learning_rate"]["start"] == 3e-5
    assert values["entropy"] == 0.007 and values["fight_entropy"] == 0.003
    assert values["discard_entropy"] == 0.003 and values["run_lam"] == 0.998
    assert values["branch_weight_cap"] == 16.0 and values["group_weight_cap"] == 32.0
    assert values["target_kl"] == 0.03 and values["clip"] == 0.2
    assert values["branch_points"] == v16["branch_points"]
    assert values["pick_pairs"] == {"remove": 6, "upgrade": 8}
    assert values["potion_pairs"] == {"drink": 8, "discard": 6}
    assert values["removal_pairs"] == 8 and values["boss_practice"] == "loss_rate"
    assert values["boss_starts"] == {"1": 6, "2": 12, "3": 4}
    assert set(values) == {"schema", *entity_tuning.FIELDS}


# --- the settings file --------------------------------------------------------------------


def write(path: Path, data: Any) -> None:
    path.write_text(data if isinstance(data, str) else json.dumps(data))


def test_valid_edits_are_taken_and_bad_fields_keep_their_last_values(tmp_path: Path) -> None:
    previous = plan_values()
    path = tmp_path / "tuning.json"
    edited = copy.deepcopy(previous)
    edited.update(entropy=0.005, run_lam=0.97, removal_pairs=4)
    edited["pick_pairs"] = {"remove": 10, "upgrade": 2}
    edited["boss_practice"] = "uniform"
    write(path, edited)
    values, problems, digest = entity_tuning.read(path, previous)
    assert problems == [] and digest is not None and digest.startswith("sha256:")
    assert values == edited
    assert entity_tuning.changes(previous, values) == {
        "entropy": [0.007, 0.005],
        "run_lam": [0.998, 0.97],
        "pick_pairs": [{"remove": 6, "upgrade": 8}, {"remove": 10, "upgrade": 2}],
        "removal_pairs": [8, 4],
        "boss_practice": ["loss_rate", "uniform"],
    }
    bad = copy.deepcopy(edited)
    bad.update(entropy=0.5, run_lam="high", clip=True, pages=3)
    bad["potion_pairs"] = {"drink": 2, "smash": 1}
    bad["boss_starts"] = {"1": -1}
    bad["learning_rate"] = {**bad["learning_rate"], "floor": 1.0}
    del bad["target_kl"]
    write(path, bad)
    values, problems, _ = entity_tuning.read(path, edited)
    for name in (
        "entropy",
        "run_lam",
        "clip",
        "potion_pairs",
        "boss_starts",
        "learning_rate",
        "target_kl",
    ):
        assert values[name] == edited[name], name
        assert any(p.startswith(f"{name}:") for p in problems), name
    assert any(p.startswith("pages: not a live setting") for p in problems)
    assert len(problems) == 8


def test_an_unreadable_file_keeps_every_value(tmp_path: Path) -> None:
    previous = plan_values()
    path = tmp_path / "tuning.json"
    write(path, "{ not json")
    values, problems, digest = entity_tuning.read(path, previous)
    assert values == previous and digest is not None and "not valid JSON" in problems[0]
    write(path, "[1, 2]")
    assert entity_tuning.read(path, previous)[0] == previous
    values, problems, digest = entity_tuning.read(tmp_path / "missing.json", previous)
    assert values == previous and digest is None and "unreadable" in problems[0]


def test_the_declared_values_must_be_in_bounds() -> None:
    plan = {**PLANS["main-v16"], "ppo": {**PLANS["main-v16"]["ppo"], "entropy": 0.5}}
    with pytest.raises(ValueError, match="out of bounds"):
        entity_tuning.defaults(plan, Settings(**plan["ppo"]), 9e-5)


def test_settings_and_plan_take_the_live_values() -> None:
    plan = PLANS["main-v16"]
    values = plan_values()
    values.update(entropy=0.004, target_kl=0.02, removal_pairs=3)
    values["boss_starts"] = {"1": 2, "2": 20}
    settings, tuned = entity_tuning.apply(Settings(**plan["ppo"]), plan, values)
    assert (settings.entropy, settings.target_kl, settings.fight_entropy) == (0.004, 0.02, 0.003)
    assert settings.learning_rate == plan["ppo"]["learning_rate"]  # rates: the schedules
    assert tuned["removal_pairs"] == 3
    assert tuned["own_fight_starts"]["boss"] == {"1": 2, "2": 20}
    assert tuned["own_fight_starts"]["elite"] == plan["own_fight_starts"]["elite"]
    assert plan["removal_pairs"] == 8  # the declared plan is untouched


# --- learning-rate schedules --------------------------------------------------------------


def run_schedule(specs: dict[int, dict[str, Any]], rounds: int) -> list[float]:
    """Each round's rate when ``specs[r]`` is the file's schedule from round r on."""
    state, current, out, spec = None, None, [], None
    for r in range(1, rounds + 1):
        spec = specs.get(r, spec)
        assert spec is not None
        current, state = entity_tuning.schedule_rate(spec, state, r, current)
        out.append(current)
    return out


BASE = {"start": 1e-4, "rounds": 10, "floor": 2e-5, "hold": False}


def test_a_schedule_falls_from_its_start_to_its_floor_and_stays() -> None:
    rates = run_schedule({1: BASE}, 14)
    assert rates[0] == pytest.approx(1e-4)
    assert rates[5] == pytest.approx(6e-5)  # half way
    assert rates[10:] == [pytest.approx(2e-5)] * 4
    assert all(a >= b for a, b in zip(rates, rates[1:], strict=False))


def test_editing_rounds_or_floor_continues_from_the_current_rate() -> None:
    rates = run_schedule({1: BASE, 6: {**BASE, "rounds": 20, "floor": 1e-5}}, 26)
    # Round 6 starts the new cosine from round 5's rate: no jump.
    assert rates[5] == pytest.approx(rates[4])
    assert rates[25] == pytest.approx(1e-5)
    assert all(a >= b for a, b in zip(rates, rates[1:], strict=False))


def test_editing_start_jumps_on_purpose() -> None:
    rates = run_schedule({1: BASE, 4: {**BASE, "start": 3e-5}}, 6)
    assert rates[3] == pytest.approx(3e-5)


def test_hold_keeps_or_sets_the_rate_and_release_continues_from_it() -> None:
    rates = run_schedule(
        {1: BASE, 4: {**BASE, "hold": True}, 7: {**BASE, "hold": 5e-5}, 9: BASE}, 12
    )
    assert rates[3:6] == [pytest.approx(rates[2])] * 3
    assert rates[6:8] == [5e-5, 5e-5]
    assert rates[8] == pytest.approx(5e-5)  # released: the cosine continues from 5e-5
    assert rates[11] < 5e-5


# --- critic accuracy ----------------------------------------------------------------------


def test_fit_quality_and_the_critic_report() -> None:
    target = np.array([0.0, 1.0, 2.0, 3.0])
    assert fit_quality(target, target)["explained_variance"] == 1.0
    assert fit_quality(target, np.full(4, 1.5))["explained_variance"] == 0.0
    rng = np.random.default_rng(3)
    rows = []
    for i in range(300):
        act = 1 + i % 3
        floor = 17 * (act - 1) + 1 + i % 17
        t = float(rng.normal())
        good = t + 0.1 * float(rng.normal())
        rows.append((act, floor, "map_navigation" if i % 2 else "rest_site", t, good))
    rows += [(3, 50, "shop_inventory", 1.0, 0.0)] * 5  # too few to report alone
    report = critic_accuracy(rows)
    assert report["all"]["steps"] == 305
    assert set(report["by_act"]) == {"1", "2", "3"}
    assert all(v["explained_variance"] > 0.9 for v in report["by_act"].values())
    assert "shop_inventory" not in report["by_kind"]
    assert set(report["by_floor"]) <= {f"{lo:02d}-{hi:02d}" for lo, hi in entity_tuning_bands()}
    assert critic_accuracy(rows[:1]) == {}


def entity_tuning_bands() -> tuple[tuple[int, int], ...]:
    from spireshift.entity_ppo import FLOOR_BANDS

    return FLOOR_BANDS


# --- the training loop --------------------------------------------------------------------


def test_a_run_reads_its_settings_between_rounds(
    tmp_path: Path, monkeypatch: Any, capsys: Any
) -> None:
    from test_entity_learning import fake_trainer
    from test_entity_v9 import own_game

    from spireshift import entity_game
    from spireshift.entity_model import EntityPolicy, ModelConfig
    from spireshift.entity_training import Trainer

    trainer = fake_trainer(
        tmp_path,
        monkeypatch,
        rounds=3,
        overlap=True,
        console="short",
        live_tuning=PLANS["main-v16"]["live_tuning"],
        critic_report=True,
        ppo={
            "minibatch_steps": 8,
            "decoupled": True,
            "credit": "two_level",
            "separate_critic": True,
            "entropy": 0.007,
            "fight_entropy": 0.003,
        },
    )

    def game(job: dict[str, Any]) -> dict[str, Any]:
        saved = torch.load(job["model_path"], weights_only=False)
        module = EntityPolicy(ModelConfig(**saved["config"]))
        module.load_state_dict(saved["weights"])
        return own_game(job, module, saved["model_id"])

    monkeypatch.setattr(entity_game, "episode", game)
    real_tune = Trainer.tune
    fits: list[float] = []

    def tune(self: Any, progress: dict[str, Any], r: int, *args: Any) -> Any:
        if r == 2:
            # Edited while round 2's games play: applied at the next boundary only.
            path = self.out / "tuning.json"
            data = json.loads(path.read_text())
            data["entropy"] = 0.004
            data["critic_learning_rate"]["hold"] = 1e-5
            data["clip"] = 9.0  # out of bounds: kept, reported
            path.write_text(json.dumps(data))
        out = real_tune(self, progress, r, *args)
        fits.append(out[0].entropy)
        return out

    monkeypatch.setattr(Trainer, "tune", tune)
    progress = trainer.train()
    rounds = progress["rounds"]
    assert fits == [0.007, 0.004, 0.004]
    first, second, third = (r["tuning"] for r in rounds)
    assert first["changed"] == {} and first["problems"] == []
    assert set(second["changed"]) == {"entropy", "critic_learning_rate"}
    assert len(second["problems"]) == 1 and second["problems"][0].startswith("clip:")
    assert third["changed"] == {} and third["problems"] == second["problems"]  # still bad
    assert rounds[0]["learning_rate"] == pytest.approx(3e-4)  # the fake plan's own rate
    assert rounds[0]["critic_learning_rate"] == pytest.approx(3e-5)
    assert rounds[1]["critic_learning_rate"] == rounds[2]["critic_learning_rate"] == 1e-5
    assert rounds[1]["learning_rate"] < rounds[0]["learning_rate"]
    assert progress["live_tuning"]["applied"]["entropy"] == 0.004
    for r in rounds:
        accuracy = r["critic_accuracy"]
        assert accuracy["unseen"]["all"]["steps"] > 0
        sample = accuracy["seen_sample"]
        assert sample["before_update"]["steps"] == sample["after_update"]["steps"] > 0
    out = capsys.readouterr().out
    lines = [x for x in out.splitlines() if x.startswith("r")]
    assert [x.split()[0] for x in lines] == ["r1", "r2", "r3"]
    assert all(" critic " in x for x in lines)
    notes = [x for x in out.splitlines() if x.startswith("  settings")]
    assert len(notes) == 2, notes
    assert notes[0].startswith("  settings r2: critic_learning_rate {"), notes
    assert "'hold': 1e-05}; entropy 0.007 -> 0.004 |" in notes[0]
    assert "problems: clip:" in notes[0] and notes[1].startswith("  settings r3: unchanged")
    verdict = control_verdict({"rounds": 3, "live_tuning": True, "critic_report": True}, progress)
    live = [p for p in verdict["problems"] if "live settings" in p or "critic" in p]
    assert live == [f"round {r}: live settings not applied cleanly" for r in (2, 3)]


def test_the_console_shows_the_critic_rate_and_settings_changes() -> None:
    entry: dict[str, Any] = {
        "round": 4,
        "runs": {"mean_floor": 25.0, "games": 384, "failed": 0},
        "learning_rate": 8.8e-5,
        "critic_learning_rate": 3e-5,
        "tuning": {"changed": {"entropy": [0.007, 0.005]}, "problems": []},
    }
    assert "lr 8.8e-05 critic 3e-05 |" in short_round(entry)
    assert tuning_line(entry) == "  settings r4: entropy 0.007 -> 0.005"
    del entry["critic_learning_rate"]
    assert "critic" not in short_round(entry)
    assert math.isfinite(entry["learning_rate"])
