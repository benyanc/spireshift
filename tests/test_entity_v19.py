"""main-v19: repeated boss tries compared with each other, a saved result per practice
fight, a faster learning rate, human games for the critic, deck pairs scored at the next
elite or boss, card-removal exploration, more pairs without ties, keep-for-the-boss
potion pairs and rest-or-Smith pairs (docs/entity-learning-v19.md)."""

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
    HoldPairChooser,
    PairChooser,
    pack,
    removal_mixture,
    rest_answers,
    sample,
    uniform,
)
from spireshift.entity_ppo import (  # noqa: E402
    Prepared,
    Settings,
    branch_credit,
    pair_scale,
    practice_baselines,
)
from spireshift.entity_sources import (  # noqa: E402
    potion_pair_points,
    rest_menu,
    select_sources,
    start_weight,
)
from spireshift.entity_training import (  # noqa: E402
    PLANS,
    TEMPLATES_KEEP,
    Trainer,
    control_verdict,
    write_practice_log,
    write_templates,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from test_entity_learning import combat  # noqa: E402
from test_entity_v9 import menu, script  # noqa: E402

V19 = Settings(**PLANS["main-v19"]["ppo"])


def rest_site(hp: int = 60) -> dict[str, Any]:
    public = copy.deepcopy(combat(hp, 0, 0, floor=5))
    public["context"]["interaction"] = {"kind": "rest_site", "content": {}}
    public["context"]["reads"] = []
    public["candidates"] = [
        {"verb": "choose", "label": label, "arguments": [], "subject": None}
        for label in ("Rest", "Smith")
    ]
    return public


def potion_turn() -> dict[str, Any]:
    public = copy.deepcopy(combat(60, 40, 12))
    potion = {"public_slot": 50, "role": "potion", "label": None}
    public["candidates"] = [
        {"verb": "play", "label": "Play Strike", "arguments": [], "subject": None},
        {"verb": "use", "label": "Use Fire Potion", "arguments": [], "subject": potion},
        {"verb": "activate", "label": "Discard Fire Potion", "arguments": [], "subject": potion},
        {"verb": "end", "label": "End turn", "arguments": [], "subject": None},
    ]
    return public


def step(public: dict[str, Any], **facts: Any) -> dict[str, Any]:
    return {"factors": [(pack(public), 0)], "facts": {"floor": 5, "act": 1, **facts}}


# --- plans --------------------------------------------------------------------------------


def test_main_v19_is_main_v18_with_the_nine_changes() -> None:
    v18, v19 = PLANS["main-v18"], PLANS["main-v19"]
    changed = {k for k in {*v18, *v19} if v18.get(k) != v19.get(k)}
    assert changed == {
        "area",
        "train_prefix",
        "continue_from",
        "ppo",
        "live_tuning",
        "branch_points",
        "pick_pairs",
        "potion_pairs",
        "shop_pairs",
        "removal_pairs",
        "rest_pairs",
        "own_fight_starts",
        "boss_attempts",
        "boss_focus",
        "scored_pairs",
        "explore_removal",
        "practice_log",
        "human_templates",
        "human_examples",
    }
    assert v19["continue_from"] == {"area": "artifacts/entity-learning/main-v18", "round": "latest"}
    ppo = {k for k in {*v18["ppo"], *v19["ppo"]} if v18["ppo"].get(k) != v19["ppo"].get(k)}
    assert ppo == {"entropy", "practice_group_mix", "drop_tied_pairs", "human_share"}
    assert (V19.entropy, V19.practice_group_mix, V19.drop_tied_pairs, V19.human_share) == (
        0.01,
        0.5,
        True,
        0.5,
    )
    assert v19["live_tuning"]["learning_rate"] == {
        "start": 1e-4,
        "rounds": 60,
        "floor": 5e-5,
        "hold": False,
    }
    assert v19["boss_attempts"] == {"1": 2, "2": 5, "3": 2}
    assert v19["own_fight_starts"]["boss"] == {"1": 3, "2": 12, "3": 3}
    assert v19["potion_pairs"]["save"] == 6 and v19["rest_pairs"] == 8
    assert v19["branch_points"]["card_reward_selection"] == 32
    # The same 256 fixed test games; new training worlds.
    assert v19["development_worlds"] == v18["development_worlds"]
    assert v19["train_prefix"] not in {
        p["train_prefix"] for n, p in PLANS.items() if n != "main-v19"
    }
    control = PLANS["control-v19"]
    assert control["continue_from"] == v19["continue_from"]
    assert control["train_prefix"] != v19["train_prefix"]
    for name in ("boss_attempts", "scored_pairs", "rest_pairs", "practice_log", "human_examples"):
        assert control[name]


# --- repeated boss tries ------------------------------------------------------------------


def practice_row(start: str | None, rewards: list[float], last: float = 0.0) -> dict[str, Any]:
    return {"episode": {"kind": "own_fight", "start": start}, "rewards": rewards, "last": last}


def test_each_try_is_compared_with_the_other_tries_from_its_start() -> None:
    rows = [
        practice_row("S#1", [1.0]),
        practice_row("S#1", [0.0], last=0.5),
        practice_row("S#1", [-1.0]),
        practice_row("T#2", [2.0]),  # one try only: left alone
        {"episode": {"kind": "run", "start": None}, "rewards": [5.0], "last": 0.0},
    ]
    report: dict[str, Any] = {}
    out = practice_baselines(rows, V19, report)
    assert out == pytest.approx({0: 1.0 - (-0.25), 1: 0.5 - 0.0, 2: -1.0 - 0.75})
    assert report["practice_groups"] == {
        "mix": 0.5,
        "starts": 1,
        "tries": 3,
        "mean_result_spread": 2.0,
        "starts_with_different_results": 1,
    }
    assert practice_baselines(rows, Settings(), {}) == {}


def test_boss_starts_name_their_boss_tries_and_declared_focus() -> None:
    def run(seed: str, enemies: list[str]) -> dict[str, Any]:
        steps = [
            step(menu("card_reward_selection", 1), kind="card_reward_selection"),
            step(combat(60, 30, 6, floor=6), kind="combat_turn", in_fight=True, floor=6),
        ]
        steps[1]["facts"]["encounter"] = "boss"
        return {
            "kind": "run",
            "status": "died",
            "seed": seed,
            "tag": f"t-{seed}",
            "steps": steps,
            "fights": [{"type": "boss", "floor": 6, "act": 2, "enemies": enemies, "won": False}],
        }

    games = [run("A", ["CRUSHER", "ROCKET"]), run("B", ["KNOWLEDGE_DEMON"])]
    rates = {("2", "CRUSHER+ROCKET"): {"weight": 0.4}, ("2", "KNOWLEDGE_DEMON"): {"weight": 0.4}}
    focus = {"act2:CRUSHER+ROCKET": 2.0}
    assert start_weight(rates, games[0], 1, focus) == pytest.approx(0.8)
    assert start_weight(rates, games[1], 1, focus) == pytest.approx(0.4)
    assert start_weight(rates, games[0], 1, {"act2:CRUSHER+ROCKET": 0.0}) == 1e-6
    for g in games:
        g["steps"][0]["facts"]["act"] = g["steps"][1]["facts"]["act"] = 2
    plan = {"own_fight_starts": {"boss": {"2": 2}}, "boss_attempts": {"2": 5}}
    fights = select_sources(games, plan, random.Random(1), 1)["own_fights"]
    assert sorted(f["boss"] for f in fights) == ["CRUSHER+ROCKET", "KNOWLEDGE_DEMON"]
    assert {f["attempts"] for f in fights} == {5}


# --- saved practice results and map templates ---------------------------------------------


def test_every_practice_fight_has_its_own_line(tmp_path: Path) -> None:
    fight = {
        "type": "boss",
        "act": 2,
        "floor": 33,
        "enemies": ["CRUSHER", "ROCKET"],
        "hp_start": 50,
        "hp_end": 12,
        "max_hp": 85,
        "enemy_hp_start": 400,
        "enemy_hp_left": 0,
    }
    results: list[dict[str, Any]] = [
        {"tag": "r0002-own-003-a0", "start": "W#40", "status": "fight_won", "fights": [fight]},
        {"tag": "r0002-own-003-a1", "start": "W#40", "status": "died", "fights": [fight]},
        {"tag": "r0002-own-004-a0", "start": "W#9", "status": "failed", "error": "x" * 500},
        {"tag": "r0002-run-W", "status": "died", "fights": [fight]},
    ]
    path = tmp_path / "practice" / "r0002.jsonl.gz"
    write_practice_log(path, results, ["own-boss", "own-boss", "own-elite", "run"])
    rows = [json.loads(x) for x in gzip.decompress(path.read_bytes()).decode().splitlines()]
    assert [(r["try"], r["won"], r["status"]) for r in rows] == [
        ("a0", True, "fight_won"),
        ("a1", False, "died"),
        ("a0", False, "failed"),
    ]
    assert rows[0]["enemies"] == ["CRUSHER", "ROCKET"] and rows[0]["hp_end"] == 12
    assert len(rows[2]["error"]) == 200 and rows[0]["error"] is None


def test_map_templates_are_sampled_and_old_rounds_go(tmp_path: Path) -> None:
    run = {
        "status": "died",
        "steps": [
            step(menu("map_navigation", 2), kind="map_navigation"),
            step(menu("card_reward_selection", 3), kind="card_reward_selection"),
            step(menu("map_navigation", 4, act=2), kind="map_navigation", act=2, floor=4),
        ],
    }
    failed = {**run, "status": "failed"}
    for r in range(1, TEMPLATES_KEEP + 3):
        write_templates(tmp_path, f"r{r:04d}", [run, failed], r)
    names = sorted(p.name for p in tmp_path.iterdir())
    assert names == [f"r{r:04d}.pkl" for r in range(3, TEMPLATES_KEEP + 3)]
    with (tmp_path / names[-1]).open("rb") as handle:
        rows = pickle.load(handle)
    assert sorted((x["act"], x["floor"]) for x in rows) == [(1, 5), (2, 4)]


# --- human games for the critic -----------------------------------------------------------


def test_the_critic_draws_its_declared_share_of_human_examples(tmp_path: Path) -> None:
    trainer = Trainer.__new__(Trainer)
    trainer.root, trainer.name = tmp_path, "t"
    trainer.plan = {"human_examples": "human.pkl"}
    assert trainer.human_steps(10, 1, V19) == []
    assert trainer.human_report == {"share": 0.5, "missing": "human.pkl"}
    pool = [Prepared([], float(i), 0.0) for i in range(8)]
    (tmp_path / "human.pkl").write_bytes(pickle.dumps({"steps": pool, "id": "h1"}))
    chosen = trainer.human_steps(10, 1, V19)
    assert len(chosen) == 5 and trainer.human_report == {
        "share": 0.5,
        "file": "human.pkl",
        "file_id": "h1",
        "available": 8,
        "used": 5,
        "teaches": "value_and_side",
    }
    assert all(c is not p for c in chosen for p in pool)  # copies: the pool stays as read
    assert [c.old_log_probability for c in chosen] == [
        c.old_log_probability for c in trainer.human_steps(10, 1, V19)
    ]
    assert len(trainer.human_steps(100, 2, V19)) == 8
    assert trainer.human_steps(10, 1, Settings()) == [] and trainer.human_report is None


# --- deck pairs without ties --------------------------------------------------------------


def card_side(hp: int, side: int, pair: str = "c") -> dict[str, Any]:
    facts = {"floor": 5, "hp": hp, "max_hp": 80, "in_fight": False}
    return {
        "kind": "branch",
        "status": "died",
        "steps": [{"factors": [(pack(menu("card_reward_selection", 5)), side)], "facts": facts}],
        "branch": {"pair": pair, "side": side, "menu": "card_reward_selection", "weight": 0.5},
    }


def test_tied_ordinary_pairs_are_left_out_and_counted() -> None:
    def credit(settings: Settings, hp_b: int) -> tuple[list[Prepared], dict[str, Any]]:
        report: dict[str, Any] = {}
        entries = [
            ([Prepared([], 0.0, 0.0)], card_side(hp, s), None, s) for s, hp in ((0, 60), (1, hp_b))
        ]
        return branch_credit(entries, {}, settings, report), report

    kept, report = credit(Settings(), 60)
    assert len(kept) == 2 and "tied_dropped" not in report
    kept, report = credit(V19, 60)
    assert kept == [] and report["tied_dropped"] == {"card_reward_selection": 1}
    kept, report = credit(V19, 50)
    assert len(kept) == 2 and report["tied_dropped"] == {}


# --- rest-or-Smith pairs ------------------------------------------------------------------


def test_rest_answers_are_rest_at_a_campfire_offering_smith() -> None:
    assert rest_answers(rest_site()) == (0,)
    only_rest = rest_site()
    only_rest["candidates"] = only_rest["candidates"][:1]
    assert rest_answers(only_rest) == ()
    assert rest_answers(menu("card_reward_selection", 3)) == ()
    game = {"steps": [step(rest_site()), step(only_rest)]}
    assert [rest_menu(game, t) for t in range(2)] == [True, False]


def rest_side(hp_end: int, side: int) -> dict[str, Any]:
    facts = {"floor": 5, "hp": hp_end, "max_hp": 80, "in_fight": False}
    return {
        "kind": "branch",
        "status": "died",
        "steps": [{"factors": [(pack(rest_site()), side)], "facts": facts}],
        "branch": {
            "pair": "r",
            "side": side,
            "group": "rest",
            "menu": "rest_or_smith",
            "weight": 0.3,
        },
    }


def test_rest_pairs_are_credited_against_the_critic_and_scaled_apart() -> None:
    report: dict[str, Any] = {}
    entries = [([Prepared([], 0.0, 0.2)], rest_side(70, s), None, s) for s in (0, 1)]
    a, b = branch_credit(entries, {}, V19, report)
    assert a.rest and b.rest and not a.purchase and not a.potion
    assert pair_scale(a) == "rest"
    # Each side: its share of the pair (w, 1 - w) times its result minus the critic.
    assert a.advantage < 0 and a.advantage / b.advantage == pytest.approx(0.3 / 0.7)
    # Grouped pairs are never dropped as ties: each is credited against the critic.
    assert report["tied_dropped"] == {}


def test_a_rest_pair_rests_on_side_0_and_does_something_else_on_side_1() -> None:
    from test_entity_v12_inputs import Greedless

    logs = [math.log(0.4), math.log(0.6)]
    drawn = []
    for side in (0, 1):
        chooser = PairChooser(
            Greedless(),  # type: ignore[arg-type]
            "s",
            pair=("x0", "x1"),
            side=side,
            group="rest",
        )
        chooser.rests = rest_answers(rest_site())
        drawn.append(chooser.select(logs, f"{CONTRACT}|x{side}|0"))
        assert chooser.weight == pytest.approx(0.4)
    assert drawn == [0, 1]


def test_rest_pairs_start_at_campfires_at_the_declared_hp() -> None:
    steps = [
        step(rest_site(), kind="rest_site", hp=56, max_hp=80),  # 70%
        step(rest_site(), kind="rest_site", hp=40, max_hp=80),  # 50%
        step(rest_site(), kind="rest_site", hp=80, max_hp=80),  # full
    ]
    game = {"kind": "run", "status": "died", "seed": "S", "tag": "t", "steps": steps}
    sources = select_sources([game], {"rest_pairs": 3}, random.Random(1), 1)
    assert [(s["index"], s["group"]) for s in sources["branches"]] == [(0, "rest")]
    assert sources["shortfall"] == {"rest": 2}


# --- keep-for-the-boss potion pairs -------------------------------------------------------


def test_keep_pairs_start_outside_boss_fights_and_hold_through_the_boss() -> None:
    from spireshift.entity_policy import pair_chooser

    steps = [
        step(potion_turn(), kind="combat_turn", in_fight=True, encounter="elite"),
        step(potion_turn(), kind="combat_turn", in_fight=True, encounter="boss"),
        step(potion_turn(), kind="combat_turn", in_fight=True, encounter="monster"),
    ]
    game = {"kind": "run", "status": "died", "seed": "S", "tag": "t", "steps": steps}
    assert potion_pair_points(game, "save") == [0, 2]
    sources = select_sources([game], {"potion_pairs": {"save": 4}}, random.Random(1), 1)
    starts = sources["branches"]
    assert sorted(s["index"] for s in starts) == [0, 2]
    assert {(s["potion"], s["hold_until"]) for s in starts} == {("save", "boss")}
    job = {
        "stream": "s",
        "pair_streams": ("x0", "x1"),
        "branch": {"side": 1, "potion": "save", "hold": True, "hold_until": "boss"},
    }
    chooser = pair_chooser(None, job, None)  # type: ignore[arg-type]
    assert isinstance(chooser, HoldPairChooser)
    assert (chooser.group, chooser.until) == ("drink", "boss")


def test_a_keep_pair_holds_through_an_elite_fight_and_ends_after_the_boss() -> None:
    chooser = HoldPairChooser(None, "s", None, group="drink", until="boss")  # type: ignore[arg-type]
    chooser.held = "FIRE_POTION"
    elite = combat(60, 30, 6)  # an elite fight
    boss = copy.deepcopy(elite)
    boss["context"]["interaction"]["content"]["context"]["encounter_type"] = "boss"
    for public, inside in ((elite, True), (menu("map_navigation", 6), False)):
        chooser.inside = inside
        chooser.note(public)
    assert chooser.held == "FIRE_POTION" and not chooser.fought
    for public, inside in ((boss, True), (menu("card_reward_selection", 7), False)):
        chooser.inside = inside
        chooser.note(public)
    assert chooser.held is None


# --- removal exploration ------------------------------------------------------------------


def test_the_removal_mixture_raises_the_removal_to_its_floor_and_keeps_the_rest_in_ratio() -> None:
    logs = [math.log(p) for p in (0.6, 0.38, 0.02)] + [-math.inf]
    mixed = [math.exp(x) for x in removal_mixture(logs, (2,), 0.05)]
    assert mixed[2] == pytest.approx(0.95 * 0.02 + 0.05)
    assert mixed[0] / mixed[1] == pytest.approx(0.6 / 0.38)
    assert sum(mixed) == pytest.approx(1.0) and mixed[3] == 0.0
    # Already at least the floor: the policy itself.
    assert removal_mixture(logs, (0,), 0.05) == logs
    # The policy gives the removal nothing: the floor's share still reaches it.
    zero = [math.log(0.5), math.log(0.5), -math.inf]
    assert math.exp(removal_mixture(zero, (2,), 0.1)[2]) == pytest.approx(0.1)
    # Drawing from the mixture uses the declared stream, like a plain draw.
    key = "k|0"
    assert sample(removal_mixture(logs, (2,), 0.05), uniform(key)) in (0, 1, 2)


def test_training_runs_carry_the_live_removal_exploration() -> None:
    trainer = Trainer.__new__(Trainer)
    trainer.plan = {"explore_removal": 0.05}
    assert trainer.exploration({}) == {"explore_removal": 0.05}
    live = {"live_tuning": {"applied": {"explore_removal": 0.2}}}
    assert trainer.exploration(live) == {"explore_removal": 0.2}
    assert trainer.exploration({"live_tuning": {"applied": {"explore_removal": 0.0}}}) == {}
    trainer.plan = {}
    assert trainer.exploration(live) == {}


# --- live settings ------------------------------------------------------------------------


def test_the_v19_settings_are_live_and_checked() -> None:
    plan = PLANS["main-v19"]
    values = entity_tuning.defaults(plan, V19, 1e-4, 1.5e-5)
    later = {
        *entity_tuning.V20_FIELDS,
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
    assert values["boss_attempts"] == {"1": 2, "2": 5, "3": 2}
    assert values["practice_group_mix"] == 0.5 and values["explore_removal"] == 0.05
    assert values["potion_pairs"]["save"] == 6 and values["rest_pairs"] == 8
    edited = {
        **copy.deepcopy(values),
        "boss_attempts": {"2": 6},
        "boss_focus": {"act2:CRUSHER+ROCKET": 3.0, "act3:QUEEN": 0.5},
        "practice_group_mix": 0.25,
        "human_share": 0.0,
        "scored_pairs": ["card_reward_selection"],
        "rest_pairs": 4,
        "explore_removal": 0.1,
    }
    checked, problems = entity_tuning.check(edited, values)
    assert problems == []
    settings, tuned = entity_tuning.apply(V19, plan, checked)
    assert (settings.practice_group_mix, settings.human_share) == (0.25, 0.0)
    assert tuned["boss_attempts"] == {"2": 6} and tuned["rest_pairs"] == 4
    assert tuned["scored_pairs"] == ["card_reward_selection"] and tuned["explore_removal"] == 0.1
    assert tuned["boss_focus"]["act3:QUEEN"] == 0.5
    bad = {
        **copy.deepcopy(values),
        "boss_attempts": {"2": 9},
        "boss_focus": {"CRUSHER": 2.0},
        "practice_group_mix": 1.5,
        "scored_pairs": ["combat_turn"],
        "rest_pairs": -1,
        "explore_removal": 0.5,
    }
    checked, problems = entity_tuning.check(bad, values)
    assert sorted(p.split(":")[0] for p in problems) == [
        "boss_attempts",
        "boss_focus",
        "explore_removal",
        "practice_group_mix",
        "rest_pairs",
        "scored_pairs",
    ]
    assert checked["boss_attempts"] == values["boss_attempts"]
    # A main-v18 file has no v19 fields and stays fully valid.
    old = entity_tuning.defaults(
        PLANS["main-v18"], Settings(**PLANS["main-v18"]["ppo"]), 5e-5, 1.5e-5
    )
    assert not set(entity_tuning.V19_FIELDS) & set(old)
    assert entity_tuning.check(copy.deepcopy(old), old)[1] == []


def test_the_control_check_asks_for_the_v19_pieces() -> None:
    plan = {
        "rounds": 1,
        "boss_attempts": {"1": 2},
        "potion_pairs": {"save": 1},
        "rest_pairs": 1,
        "scored_pairs": ["card_reward_selection"],
    }
    round_: dict[str, Any] = {
        "round": 1,
        "branches": {"by_menu": {}, "games": {"horizons": {}}},
        "credit": {},
        "tuning": {"values": {}},
    }
    problems = control_verdict(plan, {"rounds": [round_]})["problems"]
    for text in (
        "no practice start had two tries to compare",
        "no keep-for-the-boss pair compared",
        "no rest-or-Smith pair compared",
        "no deck pair stopped at its next elite or boss fight",
        "round 1: the v19 settings are not live",
    ):
        assert text in problems
    round_["branches"] = {
        "by_menu": {"potion_save": {"compared": 1}, "rest_or_smith": {"compared": 1}},
        "games": {"horizons": {"elite_boss": 2}},
    }
    round_["credit"] = {"practice_groups": {"starts": 1}}
    round_["tuning"]["values"] = {name: 0 for name in entity_tuning.V19_FIELDS}
    problems = control_verdict(plan, {"rounds": [round_]})["problems"]
    assert not any(
        w in p for p in problems for w in ("tries", "keep-for", "rest-or", "deck pair", "v19")
    )


# --- a round with every v19 piece ---------------------------------------------------------


def v19_script(act: int = 1) -> list[tuple[dict[str, Any], bool]]:
    """test_entity_v9's run with a campfire offering Rest and Smith."""
    out = []
    for public, fighting in script(act):
        if public["context"]["interaction"]["kind"] == "rest_site":
            public = rest_site()
            public["context"]["persistent"]["run"]["act"] = act
        out.append((public, fighting))
    return out


def test_rounds_play_every_v19_piece(tmp_path: Path, monkeypatch: Any) -> None:
    import test_entity_v9
    from test_entity_learning import fake_trainer
    from test_entity_v9 import own_game

    from spireshift import entity_game
    from spireshift.entity_game import start_key
    from spireshift.entity_model import EntityPolicy, ModelConfig

    monkeypatch.setattr(test_entity_v9, "script", v19_script)
    ppo = {**PLANS["main-v19"]["ppo"], "minibatch_steps": 8, "critic_rounds": 2}
    trainer = fake_trainer(
        tmp_path,
        monkeypatch,
        rounds=3,
        overlap=True,
        own_fight_starts={"boss": {"1": 1, "2": 1}},
        own_fight_attempts={"boss": 1},
        boss_attempts={"1": 3, "2": 2},
        branch_points={"card_reward_selection": 2},
        rest_pairs=1,
        scored_pairs=["card_reward_selection"],
        explore_removal=0.05,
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
            # The human examples appear once the run has kept its first critic steps.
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
            result = {**result, "kind": "own_fight", "start": start_key(job["start"])}
        return result

    monkeypatch.setattr(entity_game, "episode", game)
    progress = trainer.train()
    rounds = progress["rounds"]
    runs = [j for j in jobs if j["kind"] == "run"]
    assert runs and all(j["explore_removal"] == 0.05 for j in runs)
    own = [j for j in jobs if j["kind"] == "own_fight"]
    assert len(own) == 2 * 5  # rounds 2 and 3: 3 + 2 tries
    branches = [j for j in jobs if j["kind"] == "branch"]
    cards = [j for j in branches if j["branch"]["menu"] == "card_reward_selection"]
    assert cards and all(
        j["branch_horizon"] == "elite_boss" and j["branch"]["score"] == "elite_boss" for j in cards
    )
    assert any(j["branch"]["menu"] == "rest_or_smith" for j in branches)
    for r in rounds[1:]:
        assert r["credit"]["practice_groups"]["starts"] == 2
        assert r["credit"]["practice_groups"]["tries"] == 5
        assert r["branches"]["by_menu"]["rest_or_smith"]["compared"] == 1
        assert r["branches"]["games"]["horizons"] == {"elite_boss": 4, "boss": 2}
    assert rounds[0]["critic_phase"]["human"]["missing"] == "human.pkl"
    assert rounds[-1]["critic_phase"]["human"]["used"] > 0
    practice = sorted(p.name for p in (tmp_path / "area" / "practice").iterdir())
    assert practice == ["r0001.jsonl.gz", "r0002.jsonl.gz", "r0003.jsonl.gz"]
    lines = gzip.decompress((tmp_path / "area/practice/r0003.jsonl.gz").read_bytes()).splitlines()
    assert len(lines) == 5
    templates = sorted(p.name for p in (tmp_path / "area" / "templates").iterdir())
    assert templates == ["r0001.pkl", "r0002.pkl", "r0003.pkl"]


def test_reports_count_potions_held_at_each_acts_boss() -> None:
    from spireshift.entity_training import deck_summary

    def boss(act: int, potions: int) -> dict[str, Any]:
        return {"type": "boss", "act": act, "potions": potions, "hp_start": 50, "max_hp_start": 80}

    runs = [
        {"fights": [boss(1, 2), boss(2, 0)], "rest_sites": {}},
        {"fights": [{"type": "elite", "act": 1, "potions": 3}, boss(1, 1)], "rest_sites": {}},
    ]
    assert deck_summary(runs)["boss_potions_by_act"] == {
        "act1": {"fights": 2, "mean": 1.5, "none": 0.0},
        "act2": {"fights": 1, "mean": 0.0, "none": 1.0},
    }
