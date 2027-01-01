"""main-v35 (docs/entity-learning-v35.md): training games built around one card theme."""

from __future__ import annotations

import gzip
import json
import math
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from spireshift import entity_themes, entity_tuning  # noqa: E402
from spireshift.entity_choice_fast import CHOOSER_FIELDS  # noqa: E402
from spireshift.entity_encoder import pack_encoded  # noqa: E402
from spireshift.entity_game import log_choice  # noqa: E402
from spireshift.entity_model import new_model  # noqa: E402
from spireshift.entity_policy import Chooser, Player  # noqa: E402
from spireshift.entity_ppo import Prepared, Settings, credit_v17, minibatch  # noqa: E402
from spireshift.entity_training import (  # noqa: E402
    PLANS,
    Trainer,
    save_themes,
    v35_problems,
    write_choice_log,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_entity_learning import SMALL, combat, frame, play  # noqa: E402
from test_entity_v17 import run_episode  # noqa: E402

THEMES = ["self-damage", "block", "exhaust"]


def reward(*cards: str, floor: int = 5) -> dict[str, Any]:
    labels = ["Skip", *(f"Take {c}" for c in cards)]
    return {
        "context": {
            "interaction": {"kind": "card_reward_selection", "content": {}},
            "persistent": {"run": {"act": 1, "floor": floor}},
        },
        "candidates": [{"label": x} for x in labels],
    }


def chooser(theme: str = "block", rate: float = 0.5, greedy: bool = False) -> Chooser:
    out = Chooser(Player(new_model(SMALL, 5), greedy=greedy), "s", theme=theme, theme_rate=rate)
    out.fighting = False
    return out


def test_main_v35_is_main_v34_with_themed_games() -> None:
    v34, v35 = PLANS["main-v34"], PLANS["main-v35"]
    changed = {k for k in {*v34, *v35} if v34.get(k) != v35.get(k)}
    assert changed == {
        "area",
        "train_prefix",
        "continue_from",
        "control_run",
        "themes",
        "theme_share",
        "theme_rate",
        "ppo",
    }
    assert {k for k in v35["ppo"] if v34["ppo"].get(k) != v35["ppo"][k]} == {"theme_near_share"}
    assert v35["themes"] == THEMES == list(entity_themes.THEMES)
    assert v35["continue_from"]["area"] == v34["area"]
    prefixes = [p["train_prefix"] for p in PLANS.values()]
    assert len(prefixes) == len(set(prefixes))


def test_the_card_lists_and_the_matching_pairs() -> None:
    assert {k: len(v) for k, v in entity_themes.CARDS.items()} == {
        "self-damage": 11,
        "block": 19,
        "exhaust": 25,
    }
    pairs = entity_themes.pairs
    assert pairs(["Strike", "Defend", "Bloodletting+", "Hemokinesis"], "self-damage") == 0
    assert pairs(["Bloodletting+", "Hemokinesis", "Rupture"], "self-damage") == 2
    assert pairs(["Inferno"], "self-damage") == 0  # never paired with itself
    assert pairs(["Inferno", "Rupture+2"], "self-damage") == 1
    assert pairs(["Shrug It Off"] * 5 + ["Body Slam"] * 2, "block") == entity_themes.PAIR_CAP


def test_a_quarter_of_the_games_get_a_theme_and_the_themes_are_even() -> None:
    given = entity_themes.assign(THEMES, 0.25, 384, "main-v35-r0001")
    assert Counter(given) == {"": 288, "self-damage": 32, "block": 32, "exhaust": 32}
    assert given == entity_themes.assign(THEMES, 0.25, 384, "main-v35-r0001")
    assert given != entity_themes.assign(THEMES, 0.25, 384, "main-v35-r0002")
    assert set(entity_themes.assign(THEMES, 0.0, 10, "x")) == {""}
    with pytest.raises(ValueError):
        entity_themes.assign(["fire"], 0.5, 10, "x")


def test_only_card_rewards_showing_the_theme_are_tossed_and_once_each() -> None:
    c = chooser()
    here = reward("Taunt+", "Bludgeon", "Body Slam")
    assert c.theme_offers(here) == (1, 3)
    assert c.theme_offers(here) == ()  # left and opened again: the same reward
    assert c.theme_offers(reward("Bludgeon", "Uppercut")) == ()
    assert c.theme_offers(reward("Taunt+", "Bludgeon", "Body Slam", floor=6)) == (1, 3)
    shop = reward("Taunt")
    shop["context"]["interaction"]["kind"] = "shop_inventory"
    assert c.theme_offers(shop) == ()
    c.fighting = True
    assert c.theme_offers(reward("Taunt")) == ()
    assert chooser(greedy=True).theme_offers(reward("Taunt")) == ()  # tests: never
    assert chooser(theme="").theme_offers(reward("Taunt")) == ()
    assert chooser(rate=0.0).theme_offers(reward("Taunt")) == ()
    assert {"theme", "theme_rate", "theme_seen", "theme_pick"} <= CHOOSER_FIELDS


def test_the_coin_takes_a_theme_card_half_the_time_and_the_true_odds_are_recorded() -> None:
    """The menu is a fight's, whose answers stand in for a reward's: only the draw counts."""
    player = Player(new_model(SMALL, 7))
    public = frame(combat(70, 40, 8, floor=3), 0)["public_input"]
    assert len(public["candidates"]) > 2
    seen: Counter[int] = Counter()
    marks: Counter[str] = Counter()
    odds: dict[int, float] = {}
    offered = (0, 1)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(Chooser, "theme_offers", lambda self, effective: offered)
        for n in range(1500):
            c = Chooser(player, f"s{n}", theme="block", theme_rate=0.5)
            c.fighting = False
            c(public)
            assert c.last is not None
            seen[c.last.action] += 1
            marks[c.theme_pick] += 1
            odds[c.last.action] = math.exp(c.last.log_probability)
            if c.theme_pick == entity_themes.FORCED:
                assert c.last.action in offered
    assert abs(marks[entity_themes.FORCED] / 1500 - 0.5) < 0.05
    assert marks[""] == 0
    for action, p in odds.items():
        assert abs(seen[action] / 1500 - p) < 0.05
    assert all(odds[i] >= 0.25 for i in offered)


def themed_run(marks: dict[int, str], seed: str = "W1") -> dict[str, Any]:
    episode = {**run_episode(seed), "theme": "block"}
    for t, mark in marks.items():
        episode["steps"][t]["facts"]["theme"] = mark
    return episode


def credited(episodes: list[dict[str, Any]], settings: Settings) -> tuple[list[Any], Any]:
    rows = []
    for i, e in enumerate(episodes):
        rows.append(([Prepared([], 0.0, 0.1 * (t + 1)) for t in range(5)], e, None, i))
    report: dict[str, Any] = {}
    credit_v17(rows, {}, settings, credit_report=report)
    return [steps for steps, *_ in rows], report


def test_theme_rewards_are_judged_by_the_whole_run_against_their_own_average() -> None:
    settings = Settings(**PLANS["main-v35"]["ppo"])
    whole = replace(settings, near_share=0.0)
    episodes = [themed_run({1: "forced"}), themed_run({1: "own"}, "W2"), run_episode("W3")]
    # The second themed game ends better, so its own answer was the better one.
    episodes[1]["status"] = "victory"
    [forced, own, ordinary], report = credited(episodes, settings)
    judged, _ = credited([run_episode("W1"), {**run_episode("W2"), "status": "victory"}], whole)
    assert forced[1].themed and own[1].themed and not forced[0].themed and not ordinary[1].themed
    gap = own[1].advantage - forced[1].advantage
    assert gap == pytest.approx(judged[1][1].advantage - judged[0][1].advantage) and gap > 0
    # Themed games' averages sit at the ordinary games' (few choices: over all acts).
    usual = [s.advantage for s in ordinary if s.big_picture]
    middle = math.fsum(usual) / len(usual)
    assert (forced[1].advantage + own[1].advantage) / 2 == pytest.approx(middle)
    others = [s.advantage for g in (forced, own) for s in g if s.big_picture and not s.themed]
    assert math.fsum(others) / len(others) == pytest.approx(middle)
    assert report["themes"]["forced"]["choices"] == 1
    # The critic still learns what really happened, and fights are untouched.
    [plain, _], none = credited([run_episode("W1"), run_episode("W3")], settings)
    assert [s.target for s in forced] == [s.target for s in plain]
    assert [s.advantage for s in forced[2:4]] == [s.advantage for s in plain[2:4]]
    assert "themes" not in none


def test_an_ordinary_game_is_credited_as_in_main_v34() -> None:
    v34, v35 = (Settings(**PLANS[f"main-{v}"]["ppo"]) for v in ("v34", "v35"))
    before, _ = credited([run_episode("W1"), run_episode("W2")], v34)
    after, _ = credited([run_episode("W1"), run_episode("W2"), themed_run({1: "own"})], v35)
    for a, b in zip(before, after[:2], strict=True):
        assert [s.advantage for s in a] == [s.advantage for s in b]


def test_a_theme_reward_counts_at_most_once_in_the_update() -> None:
    settings = Settings(**PLANS["main-v35"]["ppo"])
    steps = play(Player(new_model(SMALL, 7)), 2, seed="0").steps
    packed = pack_encoded(steps[0].encoded[0])
    one = Prepared([(packed, 0)], -1.0, 0.0, big_picture=True, proximal_log_probability=-1.0)
    scale: dict[Any, tuple[float, float]] = {True: (0.0, 1.0), False: (0.0, 1.0)}
    assert minibatch([one, one], settings, scale, True).most is None
    most = minibatch([one, replace(one, themed=True)], settings, scale, True).most
    assert most is not None and most.tolist() == [settings.stale_weight_cap, 1.0]


def test_the_settings_are_live_and_bounded() -> None:
    plan, settings = PLANS["main-v35"], Settings(**PLANS["main-v35"]["ppo"])
    values = entity_tuning.defaults(plan, settings, 7.5e-5, 1.5e-5)
    assert [values[k] for k in entity_tuning.V35_FIELDS] == [0.25, 0.5, 0.0]
    checked, problems = entity_tuning.check({**values, "theme_share": 0.0}, values)
    tuned, live = entity_tuning.apply(settings, plan, {**checked, "theme_near_share": 0.8})
    assert problems == [] and live["theme_share"] == 0.0 and tuned.theme_near_share == 0.8
    assert len(entity_tuning.check({**values, "theme_rate": 0.9}, values)[1]) == 1
    older = PLANS["main-v34"]
    assert "theme_share" not in entity_tuning.defaults(older, Settings(**older["ppo"]), 1e-4, 1e-5)


def test_jobs_carry_the_theme_and_the_live_share_switches_it_off() -> None:
    trainer = Trainer.__new__(Trainer)
    trainer.name, trainer.plan = "main-v35", PLANS["main-v35"]
    jobs = trainer.themed_games({}, 384, "r0001")
    assert sum("theme" in j for j in jobs) == 96 and all(j["final_deck"] for j in jobs)
    assert {j["theme_rate"] for j in jobs if "theme" in j} == {0.5}
    for name in ("theme_share", "theme_rate"):
        off = {"live_tuning": {"applied": {name: 0.0}}}
        assert not any("theme" in j for j in trainer.themed_games(off, 384, "r0001"))
    trainer.plan = PLANS["main-v34"]
    assert trainer.themed_games({}, 3, "r0001") == [{}, {}, {}]


def game(theme: str, status: str, deck: list[str], marks: tuple[str, ...] = ()) -> dict[str, Any]:
    return {
        **({"theme": theme} if theme else {}),
        "kind": "run",
        "seed": f"S{theme}{status}",
        "status": status,
        "maximum_floor": 40,
        "completed_acts": 2,
        "final_deck": deck,
        "steps": [{"facts": {"theme": m}} if m else {"facts": {}} for m in marks],
    }


def test_themed_games_are_reported_apart_and_can_be_found_again(tmp_path: Path) -> None:
    matched = ["Taunt", "Rage", "Body Slam"]
    games = [
        game("block", "victory", matched, ("forced", "own", "")),
        game("block", "died", ["Strike"], ("forced",)),
        game("", "died", ["Strike"]),
    ]
    report = entity_themes.theme_report(games, THEMES)
    row = report["block"]
    assert (row["games"], row["wins"], row["forced_picks"], row["own_answers"]) == (2, 1, 2, 1)
    assert (row["matching_share"], row["ordinary_games"]["matching_share"]) == (0.5, 0.0)
    assert "block floor 40 wins 1/2" in entity_themes.theme_line(report).replace(".0", "")
    save_themes(tmp_path, 3, games)
    kept = json.loads((tmp_path / "r0003.themes.json").read_text())
    assert [x["theme"] for x in kept.values()] == ["block", "block", ""]
    write_choice_log(tmp_path / "x.json.gz", games)
    logged = json.loads(gzip.decompress((tmp_path / "x.json.gz").read_bytes()))
    assert [g.get("theme") for g in logged] == ["block", "block", None]
    assert logged[0]["final_deck"] == matched
    log: list[dict[str, Any]] = []
    log_choice(log, reward("Taunt"), 1, "forced")
    log_choice(log, reward("Taunt"), 0)
    assert log[0]["theme"] == "forced" and "theme" not in log[1]


def test_the_control_check_reads_the_themes() -> None:
    plan = PLANS["control-v35"]
    games = [game(t, "died", ["Strike"], ("forced", "own")) for t in THEMES]
    entry: dict[str, Any] = {
        "round": 1,
        "tuning": {"values": dict.fromkeys(entity_tuning.V35_FIELDS, 0.0)},
        "themes": entity_themes.theme_report(games, THEMES),
        "credit": {"themes": {"near_share": 0.0}},
    }
    assert v35_problems(plan, [entry]) == []
    assert len(v35_problems(plan, [{"round": 1}])) == 5
