"""main-v20: boss tries scored by how close they came and drawn at a temperature,
campfire pairs from 40% HP and skip-or-take card pairs judged at the act's end, potions
at every fight, and human games for the critic's side predictions only
(docs/entity-learning-v20.md)."""

from __future__ import annotations

import copy
import gzip
import json
import math
import pickle
import random
import sys
import threading
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from spireshift import entity_tuning  # noqa: E402
from spireshift.entity_policy import (  # noqa: E402
    CONTRACT,
    Chooser,
    PairChooser,
    pack,
    sample,
    skip_answers,
    tempered,
    uniform,
)
from spireshift.entity_ppo import (  # noqa: E402
    FIGHT_REWARD,
    Prepared,
    Settings,
    branch_credit,
    close_credit,
    pair_scale,
    practice_baselines,
    removed_share,
    value_weights,
)
from spireshift.entity_sources import select_sources, skip_menu  # noqa: E402
from spireshift.entity_training import (  # noqa: E402
    PLANS,
    Trainer,
    control_verdict,
    deck_summary,
    write_choice_log,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from test_entity_learning import combat  # noqa: E402
from test_entity_v9 import menu  # noqa: E402
from test_entity_v19 import rest_site, step  # noqa: E402

V19 = Settings(**PLANS["main-v19"]["ppo"])
V20 = Settings(**PLANS["main-v20"]["ppo"])


# --- plans --------------------------------------------------------------------------------


def test_main_v20_is_main_v19_with_the_approved_changes() -> None:
    v19, v20 = PLANS["main-v19"], PLANS["main-v20"]
    changed = {k for k in {*v19, *v20} if v19.get(k) != v20.get(k)}
    assert changed == {
        "area",
        "train_prefix",
        "continue_from",
        "ppo",
        "live_tuning",
        "rest_site_hp",
        "scored_pairs",
        "act_end_pairs",
        "skip_pairs",
        "boss_temperature",
    }
    assert v20["continue_from"] == {"area": "artifacts/entity-learning/main-v19", "round": "latest"}
    ppo = {k for k in {*v19["ppo"], *v20["ppo"]} if v19["ppo"].get(k) != v20["ppo"].get(k)}
    assert ppo == {"practice_close", "human_value"}
    assert (V20.practice_close, V20.human_value, V20.human_share) == (1.0, False, 0.5)
    # Randomness elsewhere stays: the entropy bonuses and the removal exploration.
    assert (V20.entropy, V20.fight_entropy, V20.discard_entropy) == (
        V19.entropy,
        V19.fight_entropy,
        V19.discard_entropy,
    )
    assert v20["explore_removal"] == v19["explore_removal"]
    assert v20["boss_temperature"] == 1.5 and v20["skip_pairs"] == 12
    assert v20["rest_site_hp"] == {"at_least": 0.4, "share": 0.7}
    assert set(v20["act_end_pairs"]) == {"rest_or_smith", "rest_site", "skip_or_take"}
    assert not set(v20["act_end_pairs"]) & set(v20["scored_pairs"])
    assert set(v19["scored_pairs"]) - set(v20["scored_pairs"]) == {"rest_or_smith", "rest_site"}
    assert v20["live_tuning"]["learning_rate"]["start"] == "continue"
    assert v20["development_worlds"] == v19["development_worlds"]
    prefixes = [p["train_prefix"] for p in PLANS.values()]
    assert prefixes.count(v20["train_prefix"]) == 1
    assert prefixes.count(PLANS["control-v20"]["train_prefix"]) == 1
    control = PLANS["control-v20"]
    assert control["continue_from"] == v20["continue_from"]
    assert control["skip_pairs"] and control["boss_temperature"] == 1.5


# --- 1. lost boss tries scored by how close they came -------------------------------------


def try_row(start: str, status: str, left: int | None, rewards: float = -0.06) -> dict[str, Any]:
    fight = {"type": "boss", "enemy_hp_start": 200, "enemy_hp_left": left}
    return {
        "episode": {"kind": "own_fight", "start": start, "status": status, "fights": [fight]},
        "rewards": [rewards],
        "last": 0.0,
    }


def test_a_loss_that_nearly_kills_the_boss_beats_a_quick_loss() -> None:
    rows = [
        try_row("S#1", "died", 10),  # boss at 10 of 200 HP
        try_row("S#1", "died", 190),  # boss barely touched
        try_row("S#1", "fight_won", 0, rewards=0.15 + 0.01),  # a win, low HP
    ]
    rows[2]["last"] = 0.2
    plain = practice_baselines(rows, V19)
    assert plain[0] == pytest.approx(plain[1])  # v19: every loss counted the same
    report: dict[str, Any] = {}
    out = practice_baselines(rows, V20, report)
    assert out[0] > out[1]  # closer to winning, better
    assert out[2] > out[0]  # every win above every loss
    results = {
        n: math.fsum(r["rewards"]) + r["last"] + (close_credit(r["episode"], s, V20) if s else 0.0)
        for n, r in enumerate(rows)
        for s in [removed_share(r["episode"]) if r["episode"]["status"] == "died" else None]
    }
    assert results[0] - results[1] == pytest.approx(FIGHT_REWARD["boss"] * 180 / 200)
    assert results[2] > max(results[0], results[1])
    groups = report["practice_groups"]
    assert groups["close"] == 1.0 and groups["losses_credited"] == 2
    assert groups["mean_enemy_hp_removed"] == pytest.approx((0.95 + 0.05) / 2)
    assert groups["starts_with_different_results"] == 1


def test_closeness_is_bounded_and_needs_a_fight_record() -> None:
    assert removed_share(try_row("S", "died", 0)["episode"]) == 1.0
    assert removed_share(try_row("S", "died", 260)["episode"]) == 0.0  # healed or revived
    assert removed_share({"fights": []}) is None
    assert removed_share({"fights": [{"enemy_hp_start": None}]}) is None
    episode = try_row("S", "died", 0)["episode"]
    # The full share earns the fight's declared reward, never more.
    assert close_credit(episode, 1.0, V20) == pytest.approx(FIGHT_REWARD["boss"])
    # A loss without a fight record is left as it was.
    rows = [try_row("S#1", "died", 10), try_row("S#1", "died", 100)]
    rows[0]["episode"]["fights"] = []
    out = practice_baselines(rows, V20)
    assert out[0] == pytest.approx(-(0.5 * FIGHT_REWARD["boss"]))


# --- 2. repeated boss tries draw at a temperature -----------------------------------------


def test_tempered_draws_are_flatter_and_keep_impossible_answers_impossible() -> None:
    logs = [math.log(0.7), math.log(0.2), math.log(0.1), -math.inf]
    assert tempered(logs, 1.0) == pytest.approx(logs)
    hot = tempered(logs, 1.5)
    probs = [math.exp(v) for v in hot]
    assert math.fsum(probs) == pytest.approx(1.0)
    assert probs[0] < 0.7 and probs[2] > 0.1 and probs[3] == 0.0
    assert probs[0] > probs[1] > probs[2]  # same order as the policy


class Sampled:
    greedy = False
    model_id = "m"

    def __init__(self, logs: list[float]) -> None:
        self.logs = logs

    def encode(self, public: dict[str, Any]) -> Any:
        return None

    def score(self, encoded: Any) -> tuple[list[float], list[float]]:
        return list(self.logs), [0.1]


def test_a_tempered_chooser_records_the_tempered_probability() -> None:
    public = combat(60, 40, 12)
    public["candidates"] = public["candidates"][:3]
    logs = [math.log(0.6), math.log(0.3), math.log(0.1)]
    plain = Chooser(Sampled(logs), "s")  # type: ignore[arg-type]
    hot = Chooser(Sampled(logs), "s", temperature=1.5)  # type: ignore[arg-type]
    a, b = plain(public), hot(public)
    key = f"{CONTRACT}|s|0"
    behavior = tempered(logs, 1.5)
    assert b["effective_action_index"] == sample(behavior, uniform(key))
    assert b["log_probability"] == pytest.approx(behavior[b["effective_action_index"]])
    assert b["policy_log_probability"] == pytest.approx(logs[b["effective_action_index"]])
    assert a["log_probability"] == pytest.approx(logs[a["effective_action_index"]])


def boss_game(seed: str, act: int = 2) -> dict[str, Any]:
    steps = [
        step(menu("card_reward_selection", 1), kind="card_reward_selection", act=act),
        step(combat(60, 30, 6, floor=6), kind="combat_turn", in_fight=True, floor=6, act=act),
    ]
    steps[1]["facts"]["encounter"] = "boss"
    return {
        "kind": "run",
        "status": "died",
        "seed": seed,
        "tag": f"t-{seed}",
        "steps": steps,
        "fights": [{"type": "boss", "floor": 6, "act": act, "enemies": ["X"], "won": False}],
    }


def test_only_repeated_boss_starts_carry_the_temperature() -> None:
    games = [boss_game("A", 1), boss_game("B", 2)]
    plan = {
        "own_fight_starts": {"boss": {"1": 1, "2": 1}},
        "boss_attempts": {"1": 1, "2": 5},
        "boss_temperature": 1.5,
    }
    fights = select_sources(games, plan, random.Random(1), 1)["own_fights"]
    by_act = {f["act"]: f for f in fights}
    assert by_act[2]["temperature"] == 1.5 and by_act[2]["attempts"] == 5
    assert "temperature" not in by_act[1]  # one try: nothing to compare
    plan["boss_temperature"] = 1.0
    fights = select_sources(games, plan, random.Random(1), 1)["own_fights"]
    assert not any("temperature" in f for f in fights)


# --- 3. campfire pairs from 40% HP --------------------------------------------------------


def test_rest_pairs_now_start_from_40_percent_hp() -> None:
    steps = [
        step(rest_site(), kind="rest_site", hp=56, max_hp=80),  # 70%
        step(rest_site(), kind="rest_site", hp=40, max_hp=80),  # 50%
        step(rest_site(), kind="rest_site", hp=24, max_hp=80),  # 30%
        step(rest_site(), kind="rest_site", hp=80, max_hp=80),  # full
    ]
    game = {"kind": "run", "status": "died", "seed": "S", "tag": "t", "steps": steps}
    plan = {"rest_pairs": 4, "rest_site_hp": PLANS["main-v20"]["rest_site_hp"]}
    sources = select_sources([game], plan, random.Random(1), 1)
    assert sorted(s["index"] for s in sources["branches"]) == [0, 1]
    assert sources["shortfall"] == {"rest": 2}


# --- 6. skip-or-take card-reward pairs ----------------------------------------------------


def card_reward(*labels: str) -> dict[str, Any]:
    public = menu("card_reward_selection", 3)
    public["candidates"] = [
        {"verb": "activate", "label": label, "arguments": [], "subject": None} for label in labels
    ]
    return public


def test_skip_answers_need_a_card_reward_of_skip_and_cards_only() -> None:
    assert skip_answers(card_reward("Skip", "Take Anger", "Take Havoc")) == (0,)
    assert skip_answers(card_reward("Discard Fire Potion", "Skip", "Take Anger")) == ()
    assert skip_answers(card_reward("Take Anger", "Take Havoc")) == ()
    assert skip_answers(card_reward("Skip")) == ()
    assert skip_answers(rest_site()) == ()
    game = {"steps": [step(card_reward("Skip", "Take Anger")), step(card_reward("Take Anger"))]}
    assert [skip_menu(game, t) for t in range(2)] == [True, False]


def test_skip_pairs_start_at_card_rewards_and_draw_skip_against_a_card() -> None:
    from test_entity_v12_inputs import Greedless

    steps = [
        step(card_reward("Skip", "Take Anger", "Take Havoc"), kind="card_reward_selection"),
        step(card_reward("Discard Fire Potion", "Skip", "Take A"), kind="card_reward_selection"),
    ]
    game = {"kind": "run", "status": "died", "seed": "S", "tag": "t", "steps": steps}
    sources = select_sources([game], {"skip_pairs": 2}, random.Random(1), 1)
    assert [(s["index"], s["group"]) for s in sources["branches"]] == [(0, "skip")]
    assert sources["shortfall"] == {"skip": 1}
    logs = [math.log(0.2), math.log(0.5), math.log(0.3)]
    drawn = []
    for side in (0, 1):
        chooser = PairChooser(
            Greedless(),  # type: ignore[arg-type]
            "s",
            pair=("x0", "x1"),
            side=side,
            group="skip",
        )
        chooser.skips = skip_answers(card_reward("Skip", "Take Anger", "Take Havoc"))
        drawn.append(chooser.select(logs, f"{CONTRACT}|x{side}|0"))
        assert chooser.weight == pytest.approx(0.2)
    assert drawn[0] == 0 and drawn[1] in (1, 2)


def skip_side(hp_end: int, side: int) -> dict[str, Any]:
    facts = {"floor": 5, "hp": hp_end, "max_hp": 80, "in_fight": False}
    public = card_reward("Skip", "Take Anger")
    return {
        "kind": "branch",
        "status": "died",
        "steps": [{"factors": [(pack(public), side)], "facts": facts}],
        "branch": {
            "pair": "k",
            "side": side,
            "group": "skip",
            "menu": "skip_or_take",
            "weight": 0.25,
        },
    }


def test_skip_pairs_are_credited_against_the_critic_and_scaled_apart() -> None:
    report: dict[str, Any] = {}
    entries = [([Prepared([], 0.0, 0.2)], skip_side(70, s), None, s) for s in (0, 1)]
    a, b = branch_credit(entries, {}, V20, report)
    assert a.skip and b.skip and not a.rest and not a.purchase
    assert pair_scale(a) == "skip"
    assert a.advantage / b.advantage == pytest.approx(0.25 / 0.75)
    assert report["by_menu"]["skip_or_take"]["compared"] == 1


# --- 4. potions at every fight ------------------------------------------------------------


def test_reports_count_potions_at_every_fight(tmp_path: Path) -> None:
    def fight(act: int, kind: str, start: int, end: int | None) -> dict[str, Any]:
        return {
            "type": kind,
            "act": act,
            "floor": 3,
            "potions": start,
            "potions_end": end,
            "won": True,
            "hp_start": 50,
            "max_hp_start": 80,
        }

    runs = [
        {"fights": [fight(1, "monster", 2, 1), fight(1, "boss", 1, 0)], "rest_sites": {}},
        {"fights": [fight(1, "monster", 0, 0), fight(2, "elite", 3, None)], "rest_sites": {}},
    ]
    assert deck_summary(runs)["fight_potions"] == {
        "act1:boss": {"fights": 1, "mean_held": 1.0, "none": 0.0, "mean_used": 1.0},
        "act1:monster": {"fights": 2, "mean_held": 1.0, "none": 0.5, "mean_used": 0.5},
        "act2:elite": {"fights": 1, "mean_held": 3.0, "none": 0.0, "mean_used": None},
    }
    path = tmp_path / "log.json.gz"
    write_choice_log(path, [{**r, "status": "died", "seed": "S"} for r in runs])
    rows = json.loads(gzip.decompress(path.read_bytes()))
    assert rows[0]["fight_potions"] == [[1, 3, "monster", 2, 1, True], [1, 3, "boss", 1, 0, True]]


# --- 5. human games teach side predictions only -------------------------------------------


def test_human_examples_teach_only_side_predictions(tmp_path: Path) -> None:
    trainer = Trainer.__new__(Trainer)
    trainer.root, trainer.name = tmp_path, "t"
    trainer.plan = {"human_examples": "human.pkl"}
    pool = [
        Prepared([], float(i), 0.0, auxiliary_mask=[0.0, 0.0, 1.0, 1.0], target=0.7)
        for i in range(8)
    ]
    (tmp_path / "human.pkl").write_bytes(pickle.dumps({"steps": pool, "id": "h1"}))
    chosen = trainer.human_steps(10, 1, V20)
    assert len(chosen) == 5 and (trainer.human_report or {})["teaches"] == "side_only"
    assert all(c.value_mask == 0.0 and c.auxiliary_mask == [0, 0, 1, 1] for c in chosen)
    assert all(p.value_mask == 1.0 for p in pool)  # the pool stays as read
    assert all(c.value_mask == 1.0 for c in trainer.human_steps(10, 1, V19))
    assert (trainer.human_report or {})["teaches"] == "value_and_side"


def test_value_weights_leave_masked_rows_out_and_keep_each_levels_share() -> None:
    weights = torch.tensor([0.25, 0.25, 0.25, 0.125, 0.125])
    mask = torch.tensor([1.0, 0.0, 0.0, 1.0, 1.0])
    levels = {True: [0, 1, 2], False: [3, 4]}
    out = value_weights(weights, mask, levels, torch.device("cpu"))
    assert out.tolist() == pytest.approx([0.75, 0.0, 0.0, 0.125, 0.125])


def critic_after(human_value: bool, extra: bool) -> dict[str, Any]:
    """One critic update on own steps, with or without masked copies of them added."""
    from test_entity_learning import SMALL
    from test_entity_v9 import recorded_run

    from spireshift.entity_model import new_model
    from spireshift.entity_policy import Player
    from spireshift.entity_ppo import fit_critic, prepare, value_function

    settings = Settings(
        **{
            **PLANS["main-v20"]["ppo"],
            "human_value": human_value,
            "minibatch_steps": 10_000,  # one minibatch: the same draws either way
            "decoupled": False,
            "critic_epochs": 1,
            "critic_patience": 8,
        }
    )
    runs = [recorded_run(Player(new_model(SMALL, 61)), f"W{i}") for i in range(3)]
    critic = new_model(SMALL, 62)
    steps = prepare(runs, value_function(critic, torch.device("cpu")), settings)
    held = [s for s in steps if s.episode == 2 and s.big_picture]
    train = [s for s in steps if s.episode != 2]
    if extra:
        for s in [s for s in train if s.big_picture]:
            human = copy.copy(s)
            human.value_mask, human.target = 0.0, s.target + 5.0
            human.auxiliary_mask = [0.0] * len(s.auxiliary_mask)
            train.append(human)
    optimizer = torch.optim.AdamW(critic.parameters(), lr=1e-3)
    fit_critic(critic, optimizer, train, held, settings, torch.device("cpu"), seed=1)
    return {k: v.clone() for k, v in critic.state_dict().items()}


def test_the_critic_value_learns_as_if_side_only_examples_were_not_there() -> None:
    plain = critic_after(False, extra=False)
    masked = critic_after(False, extra=True)
    # Equal up to float noise (Adam's first step scales even near-zero gradients to the
    # learning rate, 1e-3, so the attention biases' rounding shows at about 4e-6).
    assert all(torch.allclose(plain[k], masked[k], atol=1e-4) for k in plain)
    # v19's weighting let rows without a value target dilute the value term.
    old = critic_after(True, extra=True)
    assert not all(torch.allclose(plain[k], old[k], atol=1e-4) for k in plain)


# --- live settings and the control check --------------------------------------------------


def test_the_v20_settings_are_live_and_checked() -> None:
    plan = PLANS["main-v20"]
    values = entity_tuning.defaults(plan, V20, 8.6e-5, 1.5e-5)
    later = {
        *entity_tuning.V21_FIELDS,
        *entity_tuning.V24_FIELDS,
        *entity_tuning.V27_FIELDS,
        *entity_tuning.V28_PLAN,
        *entity_tuning.V30_FIELDS,
        *entity_tuning.V31_FIELDS,
        *entity_tuning.V32_FIELDS,
        *entity_tuning.V33_PLAN,
        *entity_tuning.V34_SETTINGS,
        *entity_tuning.V35_FIELDS,
        *entity_tuning.V36_FIELDS,
        *entity_tuning.V37_FIELDS,
        *entity_tuning.V38_FIELDS,
        *entity_tuning.V39_PLAN,
        *entity_tuning.V40_PLAN,
    }
    assert set(values) == {"schema", *entity_tuning.ALL_FIELDS} - later
    assert values["practice_close"] == 1.0 and values["boss_temperature"] == 1.5
    assert values["skip_pairs"] == 12
    assert values["act_end_pairs"] == ["rest_or_smith", "rest_site", "skip_or_take"]
    edited = {
        **copy.deepcopy(values),
        "practice_close": 0.5,
        "boss_temperature": 2.0,
        "skip_pairs": 6,
        "act_end_pairs": ["skip_or_take"],
    }
    checked, problems = entity_tuning.check(edited, values)
    assert problems == []
    settings, tuned = entity_tuning.apply(V20, plan, checked)
    assert settings.practice_close == 0.5
    assert (tuned["boss_temperature"], tuned["skip_pairs"]) == (2.0, 6)
    assert tuned["act_end_pairs"] == ["skip_or_take"]
    bad = {
        **copy.deepcopy(values),
        "practice_close": 4.0,
        "boss_temperature": 0.5,
        "skip_pairs": 99,
        "act_end_pairs": ["combat_turn"],
    }
    checked, problems = entity_tuning.check(bad, values)
    assert sorted(p.split(":")[0] for p in problems) == [
        "act_end_pairs",
        "boss_temperature",
        "practice_close",
        "skip_pairs",
    ]
    assert checked["boss_temperature"] == 1.5
    # A main-v19 file has no v20 fields and stays fully valid.
    old = entity_tuning.defaults(PLANS["main-v19"], V19, 1e-4, 1.5e-5)
    assert not set(entity_tuning.V20_FIELDS) & set(old)
    assert entity_tuning.check(copy.deepcopy(old), old)[1] == []


def test_the_control_check_asks_for_the_v20_pieces() -> None:
    plan = {"rounds": 1, "boss_temperature": 1.5, "skip_pairs": 1}
    round_: dict[str, Any] = {
        "round": 1,
        "branches": {"by_menu": {}},
        "credit": {"practice_groups": {}},
        "own_fights": {"boss": {"act2": {"fights": 3, "failed": 0, "won": 0}}},
        "critic_phase": {"human": {"used": 5, "teaches": "value_and_side"}},
        "runs": {"deck": {}},
        "tuning": {"values": {}},
    }
    problems = control_verdict(plan, {"rounds": [round_]})["problems"]
    for text in (
        "practice groups were not credited by closeness",
        "no boss practice try drew at its temperature",
        "no skip-or-take pair compared",
        "no potions per fight reported",
        "human examples taught the critic's main value",
        "round 1: the v20 settings are not live",
    ):
        assert text in problems
    round_["branches"] = {"by_menu": {"skip_or_take": {"compared": 1}}}
    round_["credit"] = {"practice_groups": {"close": 1.0}}
    round_["own_fights"]["boss"]["act2"]["tempered"] = 3
    round_["critic_phase"]["human"]["teaches"] = "side_only"
    round_["runs"] = {"deck": {"fight_potions": {"act1:boss": {}}}}
    round_["tuning"]["values"] = {name: 0 for name in entity_tuning.V20_FIELDS}
    problems = control_verdict(plan, {"rounds": [round_]})["problems"]
    assert not any(
        w in p
        for p in problems
        for w in ("closeness", "temperature", "skip-or", "potions", "human", "v20")
    )


# --- a round with every v20 piece ---------------------------------------------------------


def test_rounds_play_every_v20_piece(tmp_path: Path, monkeypatch: Any) -> None:
    import test_entity_v9
    from test_entity_learning import fake_trainer
    from test_entity_v9 import own_game
    from test_entity_v19 import v19_script

    from spireshift import entity_game
    from spireshift.entity_game import start_key
    from spireshift.entity_model import EntityPolicy, ModelConfig

    monkeypatch.setattr(test_entity_v9, "script", v19_script)
    ppo = {**PLANS["main-v20"]["ppo"], "minibatch_steps": 8, "critic_rounds": 2}
    trainer = fake_trainer(
        tmp_path,
        monkeypatch,
        rounds=3,
        overlap=True,
        own_fight_starts={"boss": {"1": 1, "2": 1}},
        own_fight_attempts={"boss": 1},
        boss_attempts={"1": 3, "2": 1},
        boss_temperature=1.5,
        branch_points={"card_reward_selection": 2},
        rest_pairs=1,
        skip_pairs=1,
        rest_site_hp={"at_least": 0.4, "share": 0.7},
        scored_pairs=["card_reward_selection"],
        act_end_pairs=["rest_or_smith", "skip_or_take"],
        practice_log=True,
        human_templates=True,
        human_examples="human.pkl",
        branch_horizon="run",
        ppo=ppo,
    )
    jobs: list[dict[str, Any]] = []
    lock = threading.Lock()
    history = tmp_path / "area" / "critic-history" / "r0001.pkl"

    def game(job: dict[str, Any]) -> dict[str, Any]:
        with lock:
            human = tmp_path / "human.pkl"
            if not human.exists() and history.exists():
                with history.open("rb") as handle:
                    steps = pickle.load(handle)
                human.write_bytes(pickle.dumps({"steps": steps, "id": "test"}))
        saved = torch.load(job["model_path"], weights_only=False)
        module = EntityPolicy(ModelConfig(**saved["config"]))
        module.load_state_dict(saved["weights"])
        jobs.append(job)
        result = own_game(job, module, saved["model_id"])
        if job["kind"] == "own_fight":
            # Two of each start's tries lose, with the boss at different HP.
            n = int(job["tag"][-2:])
            fight = {"type": "boss", "enemy_hp_start": 100, "enemy_hp_left": 30 * n, "won": n == 0}
            result = {
                **result,
                "kind": "own_fight",
                "start": start_key(job["start"]),
                "status": "fight_won" if n == 0 else "died",
                "fights": [fight],
                **({"temperature": job["temperature"]} if job.get("temperature") else {}),
            }
        return result

    monkeypatch.setattr(entity_game, "episode", game)
    progress = trainer.train()
    rounds = progress["rounds"]
    own = [j for j in jobs if j["kind"] == "own_fight"]
    assert len(own) == 2 * 4  # rounds 2 and 3: 3 + 1 tries
    assert {j.get("temperature") for j in own if j["start"]["act"] == 1} == {1.5}
    assert all("temperature" not in j for j in own if j["start"]["act"] == 2)
    branches = [j for j in jobs if j["kind"] == "branch"]
    for menu_name in ("rest_or_smith", "skip_or_take"):
        found = [j for j in branches if j["branch"]["menu"] == menu_name]
        assert found and all(
            j["branch_horizon"] == "boss" and "score" not in j["branch"] for j in found
        )
    cards = [j for j in branches if j["branch"]["menu"] == "card_reward_selection"]
    assert cards and all(j["branch_horizon"] == "elite_boss" for j in cards)
    for r in rounds[1:]:
        groups = r["credit"]["practice_groups"]
        assert groups["close"] == 1.0 and groups["losses_credited"] == 2
        assert groups["starts_with_different_results"] == 1
        assert r["own_fights"]["boss"]["act1"]["tempered"] == 3
        assert r["branches"]["by_menu"]["skip_or_take"]["compared"] == 1
        assert r["branches"]["by_menu"]["rest_or_smith"]["compared"] == 1
    assert rounds[-1]["critic_phase"]["human"]["teaches"] == "side_only"
    assert "fight_potions" in rounds[-1]["runs"]["deck"]
    lines = gzip.decompress((tmp_path / "area/practice/r0003.jsonl.gz").read_bytes()).splitlines()
    temperatures = sorted(json.loads(x)["temperature"] for x in lines)
    assert temperatures == [1.0, 1.5, 1.5, 1.5]
