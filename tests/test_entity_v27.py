"""main-v27: per-level update size, skip and campfire pair fixes, the shadow critic, its
which-is-better head and the critic checks (docs/entity-learning-v27.md)."""

from __future__ import annotations

import copy
import math
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from spireshift import entity_tuning  # noqa: E402
from spireshift.entity_game import branch_answer, count_choice, finished_choices  # noqa: E402
from spireshift.entity_human import next_big  # noqa: E402
from spireshift.entity_model import new_model  # noqa: E402
from spireshift.entity_policy import PairChooser, Player, card_claims, smith_answers  # noqa: E402
from spireshift.entity_ppo import (  # noqa: E402
    CREDIT_LAMS,
    Prepared,
    Settings,
    auxiliary_targets,
    branch_credit,
    credit_v17,
    episode_rewards,
    fit,
    prepare,
    value_function,
)
from spireshift.entity_shadow import (  # noqa: E402
    PairExample,
    agreement,
    check_head,
    fit_head,
    head_advantages,
    head_gaps,
    hp_check,
    raised,
    scores,
)
from spireshift.entity_training import (  # noqa: E402
    PLANS,
    real_skips,
    shadow_line,
    v27_problems,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from test_entity_learning import SMALL, run_episode  # noqa: E402
from test_entity_v9 import branch_job, drive, menu, script  # noqa: E402
from test_entity_v17 import entries  # noqa: E402
from test_entity_v17 import run_episode as plain_run  # noqa: E402

V26 = Settings(**PLANS["main-v26"]["ppo"])
V27 = Settings(**PLANS["main-v27"]["ppo"])
CPU = torch.device("cpu")


# --- plans --------------------------------------------------------------------------------


def test_main_v27_is_main_v26_with_the_fixes_and_the_shadow_critic() -> None:
    v26, v27 = PLANS["main-v26"], PLANS["main-v27"]
    changed = {k for k in {*v26, *v27} if v26.get(k) != v27.get(k)}
    assert changed == {
        "area",
        "train_prefix",
        "continue_from",
        "ppo",
        "no_reclaim",
        "smith_only",
        "campfire_mark_boss",
        "shadow_critic",
        "shadow_start",
    }
    assert v27["continue_from"] == {"area": "artifacts/entity-learning/main-v26", "round": "latest"}
    ppo = {k for k in {*v26["ppo"], *v27["ppo"]} if v26["ppo"].get(k) != v27["ppo"].get(k)}
    assert ppo == {
        "kl_measure",
        "target_kl",
        "big_picture_target_kl",
        "credit_critic",
        "pair_head_mix",
        "shadow_epochs",
        "shadow_patience",
    }
    # The measure changes; the fight limit is v26's declared 0.03.
    assert (V27.kl_measure, V27.target_kl, V27.big_picture_target_kl) == ("levels", 0.03, 0.1)
    assert (V26.kl_measure, V26.target_kl) == ("weighted", 0.03)
    # The shadow critic is report-only until switched in live.
    assert (V27.credit_critic, V27.pair_head_mix) == ("main", 0.0)
    prefixes = [p["train_prefix"] for p in PLANS.values()]
    control = PLANS["control-v27"]
    assert prefixes.count(v27["train_prefix"]) == prefixes.count(control["train_prefix"]) == 1
    assert control["continue_from"] == v27["continue_from"]
    assert control["shadow_critic"] and control["no_reclaim"] and control["smith_only"]
    assert Settings(**control["ppo"]).kl_measure == "levels"


def test_the_v27_settings_are_live_and_checked() -> None:
    plan = PLANS["main-v27"]
    values = entity_tuning.defaults(plan, V27, 7.5e-5, 1.5e-5)
    assert {*entity_tuning.V27_FIELDS} <= set(values)
    assert values["kl_measure"] == "levels" and values["credit_critic"] == "main"
    bad = {
        **values,
        "credit_critic": "both",
        "pair_head_mix": 2.0,
        "shadow_epochs": 1.5,
        "big_picture_target_kl": 0.25,
    }
    checked, problems = entity_tuning.check(bad, values)
    assert checked["credit_critic"] == "main" and checked["pair_head_mix"] == 0.0
    assert checked["shadow_epochs"] == 1 and checked["big_picture_target_kl"] == 0.25
    assert len(problems) == 3
    tuned, _ = entity_tuning.apply(
        V27, plan, {**values, "credit_critic": "shadow", "kl_measure": "weighted"}
    )
    assert (tuned.credit_critic, tuned.kl_measure) == ("shadow", "weighted")
    # A v26 plan has none of them.
    older = entity_tuning.defaults(PLANS["main-v26"], V26, 7.5e-5, 1.5e-5)
    assert not set(entity_tuning.V27_FIELDS) & set(older)


# --- the update's size per level ------------------------------------------------------------


def fitted(settings: Settings, seed: int = 6) -> dict[str, Any]:
    model = new_model(SMALL, seed)
    player = Player(model)
    episodes = [run_episode(player, str(i)) for i in range(6)]
    steps = prepare(episodes, value_function(model, CPU), settings)
    for s in steps[:3]:
        s.weight = 64.0  # pair-like weights: they must not count in the "levels" measure
    ema = new_model(SMALL, seed)
    ema.load_state_dict(model.state_dict())
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    return fit(model, ema, optimizer, steps, settings, CPU, seed=1)


def test_levels_measure_each_level_plainly_against_its_own_limit() -> None:
    base = Settings(minibatch_steps=8, credit="two_level", run_share=0.5, epochs=2)
    wide = replace(base, kl_measure="levels", target_kl=10.0, big_picture_target_kl=10.0)
    work = fitted(wide)
    assert work["stop_reason"] == "epoch_limit" and work["kl_measure"] == "levels"
    assert len(work["level_kls_by_pass"]) == 2
    assert all(f is not None and b is not None for f, b in work["level_kls_by_pass"])
    tight = replace(base, kl_measure="levels", target_kl=1e-12, big_picture_target_kl=10.0)
    work = fitted(tight)
    assert work["stop_reason"] == "fight_kl_after_epoch_1"
    assert len(work["level_kls_by_pass"]) == 1
    outside = replace(base, kl_measure="levels", target_kl=10.0, big_picture_target_kl=-1.0)
    assert fitted(outside)["stop_reason"] == "big_picture_kl_after_epoch_1"
    # The weighted measure is v26's, unchanged.
    weighted = fitted(replace(base, target_kl=10.0))
    assert "kl_measure" not in weighted and weighted["stop_reason"] == "epoch_limit"


# --- the next elite or boss fight -----------------------------------------------------------


def fact(floor: int, encounter: str | None = None, hp: int = 50) -> dict[str, Any]:
    return {
        "facts": {
            "act": 1,
            "floor": floor,
            "hp": hp,
            "max_hp": 80,
            "in_fight": encounter is not None,
            "encounter": encounter,
        }
    }


def test_each_choice_outside_fights_learns_its_next_elite_or_boss_result() -> None:
    steps = [
        fact(1),  # next big fight: the elite on floor 4, won with 40 HP left
        fact(2, "normal"),
        fact(3),
        fact(4, "elite"),
        fact(4, "elite"),
        fact(5, hp=40),  # next big fight: the boss, which kills the run
        fact(6, "boss"),
    ]
    episode = {"kind": "run", "status": "died", "steps": steps, "maximum_floor": 6}
    targets = auxiliary_targets(episode, None)
    assert [t[0][5:] for t in targets] == [
        [1.0, 0.5],
        [0.0, 0.0],
        [1.0, 0.5],
        [0.0, 0.0],
        [0.0, 0.0],
        [0.0, 0.0],
        [0.0, 0.0],
    ]
    assert [t[1][5:] for t in targets] == [
        [1.0, 1.0],
        [0.0, 0.0],
        [1.0, 1.0],
        [0.0, 0.0],
        [0.0, 0.0],
        [1.0, 1.0],
        [0.0, 0.0],
    ]
    # A game stopped before any such fight: unknown.
    short = {**episode, "status": "capped", "steps": steps[:3]}
    assert all(t[1][5:] == [0.0, 0.0] for t in auxiliary_targets(short, None))


def test_human_rooms_give_the_next_elite_or_boss_result() -> None:
    def room(kind: str, hp: int) -> dict[str, Any]:
        return {"type": kind, "stats": {"current_hp": hp, "max_hp": 80}}

    path = [room("monster", 70), room("elite", 40), room("rest", 60), room("boss", 0)]
    assert next_big(path, 0, win=False) == (1.0, 0.5)
    assert next_big(path, 1, win=False) == (0.0, 0.0)  # died at the boss
    assert next_big(path, 3, win=False) is None
    assert next_big(path, 1, win=True) == (1.0, 0.0)


# --- skip pairs -----------------------------------------------------------------------------


def reward_list(card: bool = True) -> dict[str, Any]:
    public = menu("reward_claim", 1)
    claims = [
        {
            "verb": "activate",
            "label": "Claim 12 Gold",
            "arguments": [],
            "subject": {"role": "reward", "properties": {"kind": "gold"}},
        },
        {
            "verb": "activate",
            "label": "Skip remaining rewards and continue",
            "arguments": [],
            "subject": None,
        },
    ]
    if card:
        claims.insert(
            0,
            {
                "verb": "activate",
                "label": "Claim Add a card to your deck.",
                "arguments": [],
                "subject": {"role": "reward", "properties": {"kind": "card"}},
            },
        )
    public["candidates"] = claims
    return public


def test_reward_lists_name_their_card_rewards() -> None:
    assert card_claims(reward_list()) == (0,)
    assert card_claims(reward_list(card=False)) == ()
    assert card_claims(menu("card_reward_selection", 1)) == ()


def test_a_skip_side_cannot_reopen_the_reward_it_skipped() -> None:
    player = Player(new_model(SMALL, 31))
    frames = [(menu("card_reward_selection", 1), False)] + [(reward_list(), False)] * 3
    frames.append((menu("map_navigation", 2), False))
    withheld = 0
    for pair in range(12):
        sides = []
        for side in (0, 1):
            job = branch_job(f"s{pair}", side)
            job["branch"].update(group="skip", no_reclaim=True)
            answer = branch_answer(player, job, new_guard())
            drive(answer, copy.deepcopy(frames[:2]))
            sides.append(answer)
        skip, take = sides
        labels = [s.steps[0].factors[0][1] for s in sides]
        assert labels[0] == 1 and labels[1] == 0  # side 0 skips, side 1 takes
        chooser, other = skip.core.chooser, take.core.chooser
        assert isinstance(chooser, PairChooser) and isinstance(other, PairChooser)
        assert skip.steps[1].factors[0][1] != 0  # never the card reward again
        withheld += chooser.withheld_claims
        assert other.withheld_claims == 0
    assert withheld == 12
    # It stops at the first menu that is not a reward screen.
    job = branch_job("end", 0)
    job["branch"].update(group="skip", no_reclaim=True)
    answer = branch_answer(player, job, new_guard())
    drive(answer, [frames[0], frames[1], frames[-1]])
    last = answer.core.chooser
    assert isinstance(last, PairChooser) and not last.reclaiming


def new_guard() -> Any:
    from spireshift.native_cycle_guard_v3 import new_guard as made

    return made("v3")


def test_runs_report_reopened_rewards_and_a_skip_rate_counting_each_reward_once() -> None:
    tally: dict[str, int] = {}
    card = menu("card_reward_selection", 1)
    count_choice(tally, card, 1, False)  # Skip
    count_choice(tally, reward_list(), 0, False)  # reopened
    count_choice(tally, card, 0, False)  # Take
    count_choice(tally, menu("card_reward_selection", 2), 1, False)  # a real skip
    count_choice(tally, menu("map_navigation", 2), 0, False)
    out = finished_choices(tally)
    assert out == {
        "card_reward_offered": 3,
        "card_reward_skipped": 2,
        "card_reward_reopened": 1,
        "card_reward_retaken": 1,
    }
    from collections import Counter

    report = real_skips(Counter(out))
    # Two rewards offered, one really skipped.
    assert report["card_reward_real_skip_rate"] == 0.5 and report["card_reward_reopened"] == 1


# --- campfire pairs -------------------------------------------------------------------------


def campfire() -> dict[str, Any]:
    public = menu("rest_site", 5)
    public["candidates"] = [
        {"verb": "activate", "label": label, "arguments": [], "subject": None}
        for label in ("Rest", "Smith", "Dig")
    ]
    return public


def test_a_smith_only_campfire_pair_compares_rest_with_smith() -> None:
    assert smith_answers(campfire()) == (1,)
    assert smith_answers(menu("rest_site", 5)) == ()
    player = Player(new_model(SMALL, 33))
    for pair in range(10):
        weights: list[float] = []
        for side in (0, 1):
            job = branch_job(f"c{pair}", side)
            job["branch"].update(group="rest", smith_only=True)
            answer = branch_answer(player, job, new_guard())
            drive(answer, [(campfire(), False)])
            assert answer.steps[0].factors[0][1] == side  # Rest, then Smith, never Dig
            assert answer.weight is not None
            weights.append(answer.weight)
        assert weights[0] == weights[1] and 0 < weights[0] < 1


def test_smith_only_credit_is_the_two_answer_pair_gradient() -> None:
    player = Player(new_model(SMALL, 34))
    episodes = []
    for side in (0, 1):
        job = branch_job("cc", side)
        job["branch"].update(group="rest", smith_only=True)
        answer = branch_answer(player, job, new_guard())
        drive(answer, [(campfire(), False), *script()[6:8]])
        from test_entity_learning import episode_from

        episode = episode_from(answer, "horizon", kind="branch")
        episode["steps"] = episode["steps"][:1] + [
            {"facts": s["facts"]} for s in episode["steps"][1:]
        ]
        episode["branch"] = {
            **job["branch"],
            "menu": "rest_or_smith",
            "weight": answer.weight,
        }
        episodes.append(episode)
    facts = {"floor": 7, "hp": 30, "max_hp": 80, "in_fight": False}
    bootstrap = {0: 0.2, 1: 0.5}
    results = [math.fsum(episode_rewards(e, facts)) + bootstrap[i] for i, e in enumerate(episodes)]
    settings = Settings(credit="two_level", branch_share=0.3)
    a, b = branch_credit(
        [([Prepared([], 0.0, 0.9)], e, facts, i) for i, e in enumerate(episodes)],
        bootstrap,
        settings,
    )
    w = episodes[0]["branch"]["weight"]
    assert a.advantage == pytest.approx(w * (1 - w) * (results[0] - results[1]))
    assert b.advantage == pytest.approx(-a.advantage)  # the critic's 0.9 plays no part
    assert a.rest and b.rest


def test_campfire_pairs_are_marked_after_the_next_boss() -> None:
    source = (ROOT / "src/spireshift/entity_training.py").read_text()
    assert 'self.plan.get("campfire_mark_boss")' in source
    assert PLANS["main-v27"]["campfire_mark_boss"]
    assert {"rest_or_smith", "rest_site"} <= set(PLANS["main-v27"]["two_point_pairs"])


# --- the shadow critic ---------------------------------------------------------------------


def shadow_reader(value: float, logits: list[float]) -> Any:
    def read(items: list[Any]) -> tuple[list[float], list[list[float]]]:
        return [value] * len(items), [list(logits) for _ in items]

    return read


class Menu:
    """A stand-in for a packed menu: ``credit_v17`` only reads ``encoded()``."""

    def encoded(self) -> None:
        return None


def shadowed(episodes: list[dict[str, Any]], values: list[list[float]]) -> list[Any]:
    out = entries(episodes, values)
    for steps, episode, _, _ in out:
        for s, recorded in zip(steps, episode["steps"], strict=True):
            s.factors = [(Menu(), int(recorded["factors"][0][1]))]
    return out


def test_the_shadow_is_scored_beside_the_critic_and_switches_in_live() -> None:
    episode = plain_run("W7")
    episode["steps"][1]["factors"] = [[b"", 1]]
    values = [[0.1, 0.2, 0.3, 0.3, 0.2]]
    credits: dict[str, Any] = {}
    report: dict[str, Any] = {}
    starts = {("W7", 1): "W7#1"}
    main = credit_v17(
        shadowed([episode], values),
        {},
        V27,
        starts=starts,
        credits=credits,
        credit_report=report,
        shadow=shadow_reader(0.6, [0.0, 1.0]),
    )
    names = set(credits["W7#1"]["credits"])
    assert {f"{lam:g}/shadow" for lam in CREDIT_LAMS} <= names
    assert report["shadow"]["choices_read"] == 3  # the run's three choices outside fights
    outside = (0.1 + 0.2 + 0.2) / 3  # the critic's values at those choices
    assert report["shadow"]["mean_shadow_minus_critic"] == pytest.approx(0.6 - outside, abs=1e-5)
    # Report-only: the same advantages as without the shadow.
    plain = credit_v17(shadowed([episode], values), {}, V27)
    assert [s.advantage for s in main] == [s.advantage for s in plain]
    # Switched in: outside fights the chain uses the shadow's values.
    switched = Settings(**{**PLANS["main-v27"]["ppo"], "credit_critic": "shadow"})
    moved = credit_v17(shadowed([episode], values), {}, switched, shadow=shadow_reader(0.6, [0, 1]))
    assert any(
        not math.isclose(x.advantage, y.advantage)
        for x, y in zip(moved, plain, strict=True)
        if x.big_picture
    )
    # The critic's targets do not change with the credit's critic.
    assert [s.target for s in moved] == [s.target for s in plain]


def test_the_head_mixes_its_advantage_into_ordinary_choices() -> None:
    episode = plain_run("W8")
    for s in episode["steps"]:
        s["factors"] = [[b"", 1]]
    values = [[0.1, 0.2, 0.3, 0.3, 0.2]]
    head_on = Settings(**{**PLANS["main-v27"]["ppo"], "pair_head_mix": 0.5})
    plain = credit_v17(shadowed([episode], values), {}, V27)
    mixed = credit_v17(
        shadowed([episode], values),
        {},
        head_on,
        shadow=shadow_reader(0.2, [0.0, 0.4]),
        policy_scores=shadow_reader(0.0, [0.0, 0.0]),
    )
    # The chosen answer (1) scores 0.4 against the policy's even mix's 0.2: +0.2.
    for x, y in zip(mixed, plain, strict=True):
        if x.big_picture:
            assert x.advantage == pytest.approx(0.5 * y.advantage + 0.5 * 0.2)
        else:
            assert x.advantage == y.advantage


def test_head_advantages_and_agreement() -> None:
    out = head_advantages([[1.0, 3.0]], [[0.0, math.log(3.0)]], [1])
    assert out == [pytest.approx(3.0 - (0.25 * 1.0 + 0.75 * 3.0))]
    found = agreement([0.5, -0.2, 0.1, 0.3], [1.0, -1.0, -0.5, 0.0])
    assert found["decided"] == 3 and found["winner_agreement"] == pytest.approx(2 / 3, abs=1e-4)


def pair_menus(model: Any, n: int) -> list[PairExample]:
    from spireshift.entity_encoder import encode, pack_encoded

    out = []
    for i in range(n):
        public = menu("card_reward_selection", 1 + i % 5)
        out.append(PairExample(pack_encoded(encode(public)), 0, 1, 0.3 if i % 2 else 0.2, "x", 1))
    return out


def test_the_head_learns_pair_gaps_without_moving_the_values() -> None:
    model = new_model(SMALL, 41)
    examples = pair_menus(model, 24)
    before = head_gaps(model, examples, CPU)
    values = scores(model, CPU)([e.menu.encoded() for e in examples])[0]
    trunk = {k: v.clone() for k, v in model.state_dict().items() if not k.startswith("policy.")}
    from spireshift.entity_shadow import head_parameters

    optimizer = torch.optim.AdamW(head_parameters(model), lr=1e-2)
    for seed in range(10):
        work = fit_head(model, optimizer, examples, CPU, seed=seed)
    after = head_gaps(model, examples, CPU)
    error = sum((g - e.gap) ** 2 for g, e in zip(after, examples, strict=True))
    assert error < sum((g - e.gap) ** 2 for g, e in zip(before, examples, strict=True))
    assert work["pairs"] == 24 and work["updates"] > 0
    state = model.state_dict()
    assert all(torch.equal(trunk[k], state[k]) for k in trunk)
    again = scores(model, CPU)([e.menu.encoded() for e in examples])[0]
    assert again == pytest.approx(values, abs=1e-5)
    assert all(p.requires_grad for p in model.parameters())
    report = check_head(model, examples, CPU)
    assert report["pairs"] == 24 and report["winner_agreement"] is not None


def test_the_hp_check_raises_hp_by_a_tenth_of_its_maximum() -> None:
    public = menu("map_navigation", 2)
    player = public["context"]["persistent"]["player"]
    player["hp"], player["max_hp"] = 50, 80
    more = raised(public)
    assert more is not None and more["context"]["persistent"]["player"]["hp"] == 58
    assert player["hp"] == 50  # unchanged
    player["hp"] = 75
    assert raised(public) is None

    def by_hp(items: list[Any]) -> list[float]:
        return [float(x) for x in items]

    publics = [menu("map_navigation", 2) for _ in range(5)]
    for p in publics:
        p["context"]["persistent"]["player"].update(hp=40, max_hp=80)
    out = hp_check(
        publics,
        lambda p: p["context"]["persistent"]["player"]["hp"],
        {"critic": by_hp, "flat": lambda items: [0.0] * len(items)},
        seed=1,
    )
    assert out["menus"] == 5
    assert out["critic"] == {"mean_change": 8.0, "rose": 1.0}
    assert out["flat"] == {"mean_change": 0.0, "rose": 0.0}


# --- reports and control checks -------------------------------------------------------------


def test_the_control_check_asks_for_every_v27_report() -> None:
    plan = PLANS["control-v27"]
    problems = v27_problems(plan, [{"round": 1}, {"round": 2}], {"round": 2})
    text = " | ".join(problems)
    for part in (
        "not measured per level",
        "no shadow critic phase",
        "no which-is-better head check",
        "no HP check",
        "the v27 settings are not live",
        "did not score the shadow",
        "no Rest-or-Smith pair compared",
    ):
        assert part in text
    good = {
        "round": 2,
        "fit": {"kl_measure": "levels", "level_kls_by_pass": [[0.01, 0.02]]},
        "critic_phase": {"shadow": {"updates": 3, "holdout_steps": 10}},
        "pair_head": {"unseen": {"pairs": 4}, "fit": {"pairs": 8}},
        "hp_check": {"menus": 5, "critic": {}, "shadow": {}},
        "credit": {"shadow": {"choices_read": 9}},
        "tuning": {"values": dict.fromkeys(entity_tuning.V27_FIELDS, 0)},
        "credit_check": {"cumulative": {"0.998/shadow": {}}},
        "branches": {
            "by_menu": {"rest_or_smith": {"compared": 2}, "skip_or_take": {"compared": 1}},
            "no_reclaim": {"skip_sides": 1},
        },
    }
    assert v27_problems(plan, [good, good], good) == []


def test_the_shadow_line_names_both_critics_the_head_and_the_hp_check() -> None:
    entry = {
        "round": 4,
        "critic_phase": {
            "shadow": {"holdout_r2_before": 0.2, "holdout_r2_best": 0.3, "best_update": 5}
        },
        "credit_check": {
            "cumulative": {
                "0.998/critic": {"correlation": 0.08},
                "0.998/shadow": {"correlation": 0.12},
            }
        },
        "pair_head": {"unseen": {"pairs": 200, "winner_agreement": 0.55, "correlation": 0.1}},
        "hp_check": {
            "menus": 256,
            "critic": {"mean_change": 0.004, "rose": 0.7},
            "shadow": {"mean_change": 0.01, "rose": 0.9},
        },
    }
    line = shadow_line(entry)
    assert line is not None
    assert "shadow r4" in line and "critic 0.08 shadow 0.12" in line
    assert "winner 0.55" in line and "shadow +0.0100 rose 90%" in line
    assert shadow_line({"round": 1}) is None
