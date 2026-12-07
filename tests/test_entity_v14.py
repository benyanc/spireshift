"""main-v14: the slower learning-rate restart, card-pick pairs at removal and upgrade
menus, held drink pairs, loss-weighted boss practice, rest-site pairs at high HP, the
fight that ended each game, the one-line console and the paired test comparison."""

from __future__ import annotations

import copy
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from spireshift.entity_choice_fast import (  # noqa: E402
    FastCore,
    ScreenIds,
    fast_pair_core,
    new_fast_guard,
    trial_copy,
)
from spireshift.entity_game import branch_answer, hold_report  # noqa: E402
from spireshift.entity_model import new_model  # noqa: E402
from spireshift.entity_policy import (  # noqa: E402
    CONTRACT,
    HoldPairChooser,
    PairChooser,
    Player,
    pack,
    pair_chooser,
    potion_answers,
    potion_definition,
    sample_within,
    uniform,
)
from spireshift.entity_sources import (  # noqa: E402
    boss_rates,
    pick_menu,
    select_sources,
    weighted_sample,
)
from spireshift.entity_training import (  # noqa: E402
    ADAPTER_V4,
    GAME_BUILD_V64,
    GAME_BUILD_V65,
    PLANS,
    branch_summary,
    decayed_rate,
    ending_fight,
    ending_summary,
    paired_difference,
    short_round,
    short_test,
)
from spireshift.native_cycle_guard_v3 import new_guard  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from test_entity_learning import SMALL, combat  # noqa: E402
from test_entity_speedups import lockstep  # noqa: E402
from test_entity_v12_inputs import Greedless  # noqa: E402
from test_entity_v13 import shop_script  # noqa: E402  (bound to the original run script)

FIRE = {
    "role": "potion",
    "public_slot": 30,
    "properties": {"definition_id": "FIRE_POTION", "slot": 0},
}
SWIFT = {
    "role": "potion",
    "public_slot": 31,
    "properties": {"definition_id": "SWIFT_POTION", "slot": 1},
}


def potion_candidates(potions: tuple[dict[str, Any], ...], drink: bool) -> list[dict[str, Any]]:
    out = []
    for p in potions:
        name = p["properties"]["definition_id"].title()
        if drink:
            out.append({"verb": "use", "label": f"Use {name}", "arguments": [], "subject": p})
        out.append({"verb": "activate", "label": f"Discard {name}", "arguments": [], "subject": p})
    return out


def turn(
    encounter: str, floor: int = 3, round_: int = 1, potions: tuple[Any, ...] = (FIRE, SWIFT)
) -> dict[str, Any]:
    """A combat turn offering End turn, a Strike and each potion's drink and discard."""
    public = combat(60, 30, 6, floor=floor)
    context = public["context"]["interaction"]["content"]["context"]
    context["encounter_type"] = encounter
    context["round"] = round_
    public["context"]["persistent"]["run"]["act_definition_id"] = "UNDERDOCKS"
    public["candidates"] = [
        {"verb": "end_turn", "label": "End turn", "arguments": [], "subject": None},
        {"verb": "play", "label": "Play Strike", "arguments": [], "subject": None},
        *potion_candidates(potions, drink=True),
    ]
    return public


def outside(kind: str, floor: int, potions: tuple[Any, ...] = (FIRE, SWIFT)) -> dict[str, Any]:
    """A menu outside fights with two answers and each potion's discard."""
    public = combat(60, 0, 0, floor=floor)
    public["context"]["interaction"] = {"kind": kind, "content": {}}
    public["context"]["persistent"]["run"]["act_definition_id"] = "UNDERDOCKS"
    public["context"]["reads"] = []
    public["candidates"] = [
        {"verb": "choose", "label": "Go left", "arguments": [], "subject": None},
        {"verb": "choose", "label": "Go right", "arguments": [], "subject": None},
        *potion_candidates(potions, drink=False),
    ]
    return public


def held_chooser(side: int) -> HoldPairChooser:
    return HoldPairChooser(
        Greedless(),  # type: ignore[arg-type]
        "s",
        pair=("x0", "x1"),
        side=side,
        group="drink",
    )


def ask(chooser: HoldPairChooser, public: dict[str, Any], logs: list[float], key: str) -> int:
    chooser.potions = potion_answers(public)
    return chooser.select_menu(public, logs, key)


def flat(public: dict[str, Any], favored: int | None = None) -> list[float]:
    """Log-probabilities over the menu, most of the mass on ``favored`` if given."""
    n = len(public["candidates"])
    weights = [0.9 if i == favored else 0.1 / max(1, n - 1) for i in range(n)]
    if favored is None:
        weights = [1.0 / n] * n
    return [math.log(w) for w in weights]


# --- plans --------------------------------------------------------------------------------


def test_plans_declare_the_v14_changes_on_top_of_main_v13() -> None:
    v13, v14 = PLANS["main-v13"], PLANS["main-v14"]
    different = {k for k in set(v13) | set(v14) if v13.get(k) != v14.get(k)}
    assert different == {
        "area",
        "train_prefix",
        "continue_from",
        "learning_rate_decay",
        "pick_pairs",
        "potion_hold",
        "drink_elite_boss_share",
        "boss_practice",
        "own_fight_starts",
        "rest_site_hp",
        "console",
        "ppo",
        "game_build",
        "adapter",
    }
    assert (v14["game_build"], v14["adapter"]) == (GAME_BUILD_V65, ADAPTER_V4)
    assert v14["continue_from"] == {"area": v13["area"], "round": "latest"}
    assert v14["learning_rate_decay"] == {"to": 5e-5, "rounds": 100}  # a fresh cosine
    changed = {k for k in set(v13["ppo"]) | set(v14["ppo"]) if v13["ppo"].get(k) != v14["ppo"][k]}
    assert changed == {"learning_rate"} and v14["ppo"]["learning_rate"] == 1.2e-4
    assert v14["pick_pairs"] == {"remove": 6, "upgrade": 8}
    assert v14["own_fight_starts"]["boss"] == {"1": 6, "2": 12, "3": 4}
    assert v14["own_fight_starts"]["elite"] == v13["own_fight_starts"]["elite"]
    assert v14["rest_site_hp"] == {"at_least": 0.7, "share": 0.7}
    prefixes = [p.get("train_prefix") for p in PLANS.values()]
    assert prefixes.count(v14["train_prefix"]) == 1
    assert prefixes.count(PLANS["control-v14"]["train_prefix"]) == 1
    control = PLANS["control-v14"]
    assert control["continue_from"] == v14["continue_from"] and control["ppo"] == v14["ppo"]
    assert control["potion_hold"] and control["boss_practice"] == "loss_rate"
    assert control["console"] == "short" and control["pick_pairs"] == {"remove": 1, "upgrade": 1}
    assert (control["game_build"], control["adapter"]) == (GAME_BUILD_V65, ADAPTER_V4)


def test_game_build_v65_declares_the_combat_start_patch_on_top_of_v64() -> None:
    from spireshift import entity_adapter, entity_game_build

    root = ROOT
    spec = entity_game_build.SPECS[entity_game_build.COMBAT_START_PATCH]
    assert spec["patches"] == (
        *entity_game_build.SPECS[entity_game_build.REWARD_PATCH]["patches"],
        entity_game_build.COMBAT_START_PATCH,
    )
    doc = entity_game_build.declaration(root, GAME_BUILD_V65)  # checks the patch bytes
    v64 = entity_game_build.declaration(root, GAME_BUILD_V64)
    assert doc["replaces"] == v64["replaces"] and doc["build"]["report_id"]
    patch = (root / entity_game_build.COMBAT_START_PATCH).read_text()
    touched = {line[6:] for line in patch.splitlines() if line.startswith(("--- a/", "+++ b/"))}
    assert touched == {"src/Sts2Headless/RunSimulator.cs"}
    assert "CombatHasEnded(player, combatRoom)" in patch
    adapter = entity_adapter.declaration(root, ADAPTER_V4)
    assert adapter["build"]["report"] == entity_adapter.WORKSPACE_V4 + "/report.json"


def test_the_new_schedule_starts_at_1_2e_4_and_reaches_5e_5_after_100_rounds() -> None:
    decay = PLANS["main-v14"]["learning_rate_decay"]
    assert decayed_rate(1.2e-4, decay, 1) == pytest.approx(1.2e-4)
    assert decayed_rate(1.2e-4, decay, 31) == pytest.approx(1.0557e-4, rel=1e-3)
    assert decayed_rate(1.2e-4, decay, 101) == pytest.approx(5e-5)
    assert decayed_rate(1.2e-4, decay, 300) == pytest.approx(5e-5)


# --- held drink pairs -----------------------------------------------------------------------


def test_side_1_of_a_held_drink_pair_keeps_the_potion_side_0_drank() -> None:
    start = turn("elite")
    logs = flat(start)
    use = potion_answers(start)[0]
    drawn, choosers = [], []
    for side in (0, 1):
        chooser = held_chooser(side)
        drawn.append(ask(chooser, start, logs, f"{CONTRACT}|x{side}|0"))
        assert chooser.weight == pytest.approx(math.fsum(math.exp(logs[i]) for i in use))
        assert chooser.pair is None
        choosers.append(chooser)
    drunk = potion_definition(start["candidates"][drawn[0]])
    assert drawn[0] in use and drunk is not None
    # Side 1 neither drinks nor throws away the potion side 0 drank.
    assert drawn[1] not in use
    assert potion_definition(start["candidates"][drawn[1]]) != drunk
    keeping = [
        i
        for i, c in enumerate(start["candidates"])
        if i not in use and potion_definition(c) != drunk
    ]
    assert drawn[1] == sample_within(logs, keeping, uniform(f"{CONTRACT}|x1|0"))
    assert choosers[0].held is None and choosers[1].held == choosers[1].kept == drunk
    # Next turn of the same elite fight: the held potion's answers are never taken, even
    # when the policy puts most of its mass on drinking it.
    side1 = choosers[1]
    following = turn("elite", round_=2)
    index = next(
        i
        for i, c in enumerate(following["candidates"])
        if c["verb"] == "use" and potion_definition(c) == drunk
    )
    for n in range(40):
        answer = ask(side1, following, flat(following, index), f"common|{n}")
        assert potion_definition(following["candidates"][answer]) != drunk
    assert side1.withheld == 40 and side1.fought
    # The first menu after the scored fight ends the hold: the plain policy again.
    reward = outside("reward_claim", 4)
    discard = next(i for i, c in enumerate(reward["candidates"]) if potion_definition(c) == drunk)
    seen = {ask(side1, reward, flat(reward, discard), f"after|{n}") for n in range(40)}
    assert side1.held is None and discard in seen and side1.withheld == 40


def test_a_hallway_start_holds_the_potion_until_the_next_elite_or_boss_fight_ends() -> None:
    start = turn("monster")
    chooser = held_chooser(1)
    ask(chooser, start, flat(start), f"{CONTRACT}|x1|0")
    kept = chooser.held
    assert kept is not None and not chooser.fought
    steps = [
        (outside("map_navigation", 4), True),  # between fights: still kept
        (turn("boss", floor=6), True),  # the scored fight
        (turn("boss", floor=6, round_=2), True),
        (outside("card_reward_selection", 7), False),  # after it: released
    ]
    for n, (public, holding) in enumerate(steps):
        ask(chooser, public, flat(public), f"common|{n}")
        assert (chooser.held == kept) is holding
    assert chooser.withheld == 3 and chooser.fought


def test_a_menu_with_only_the_held_potion_is_answered_unchanged() -> None:
    chooser = held_chooser(1)
    start = turn("elite", potions=(FIRE,))
    ask(chooser, start, flat(start), f"{CONTRACT}|x1|0")
    assert chooser.held == "FIRE_POTION"
    only = turn("elite", round_=2, potions=(FIRE,))
    only["candidates"] = only["candidates"][2:]  # drink and discard of the held potion
    assert ask(chooser, only, flat(only), "common|0") in (0, 1)
    assert chooser.withheld == 0


def test_only_drink_pairs_hold_and_only_declared_ones() -> None:
    def job(branch: dict[str, Any]) -> dict[str, Any]:
        return {"stream": "p-x1", "pair_streams": ["p-x0", "p-x1"], "branch": branch}

    player: Any = Greedless()
    assert type(pair_chooser(player, job({"side": 1, "potion": "drink"}), new_guard("v3"))) is (
        PairChooser
    )
    held = pair_chooser(player, job({"side": 1, "potion": "drink", "hold": True}), new_guard("v3"))
    assert type(held) is HoldPairChooser and held.group == "drink"
    wrong = pair_chooser(
        player, job({"side": 1, "potion": "discard", "hold": True}), new_guard("v3")
    )
    with pytest.raises(ValueError, match="Only a drink pair"):
        wrong.potions = potion_answers(outside("map_navigation", 4))
        wrong.select_menu(outside("map_navigation", 4), flat(outside("map_navigation", 4)), "k")


@pytest.fixture(scope="module")
def player() -> Player:
    return Player(new_model(SMALL, 31))


def held_frames() -> list[tuple[dict[str, Any], bool]]:
    return [
        (turn("elite"), True),
        (turn("elite", round_=2), True),
        (turn("elite", round_=3), True),
        (outside("reward_claim", 4), False),
        (outside("map_navigation", 4), False),
        (turn("monster", floor=5), True),
    ]


def test_held_pairs_answer_identically_on_the_fast_and_original_paths(player: Player) -> None:
    for side in (0, 1):
        job = {
            "stream": f"h-x{side}",
            "pair_streams": ["h-x0", "h-x1"],
            "common_stream": "h-common",
            "branch": {"pair": "h", "side": side, "potion": "drink", "hold": True},
        }
        ids = ScreenIds(verify=True)
        fast = branch_answer(player, job, new_fast_guard("v3", ids), ids)
        slow = branch_answer(player, job, new_guard("v3"))
        assert isinstance(fast.core, FastCore)
        lockstep(fast, slow, held_frames(), ids)
        a, b = fast.core.chooser, slow.core.chooser
        assert isinstance(a, HoldPairChooser) and isinstance(b, HoldPairChooser)
        assert vars(a).keys() == vars(b).keys()
        assert (a.kept, a.withheld, a.held, a.fought) == (b.kept, b.withheld, b.held, b.fought)
        assert fast.weight == slow.weight is not None
        report = hold_report(fast)
        assert report == {"hold": {"kept": a.kept, "withheld_menus": a.withheld}}
        assert (a.kept is None) is (side == 0)
        # Side 1 kept the potion through two more turns of the elite fight that offered it.
        assert a.withheld == (2 if side == 1 else 0) and a.held is None


def test_the_fast_trial_copy_knows_the_holding_choosers_fields(player: Player) -> None:
    ids = ScreenIds()
    job = {
        "stream": "h-x1",
        "pair_streams": ["h-x0", "h-x1"],
        "branch": {"pair": "h", "side": 1, "potion": "drink", "hold": True},
    }
    core = fast_pair_core(player, job, new_fast_guard("v3", ids), ids)
    chooser = core.chooser
    assert isinstance(chooser, HoldPairChooser)
    chooser.held, chooser.kept, chooser.withheld = "FIRE_POTION", "FIRE_POTION", 2
    copied = trial_copy(chooser)
    assert isinstance(copied, HoldPairChooser)
    assert (copied.held, copied.kept, copied.withheld) == ("FIRE_POTION", "FIRE_POTION", 2)
    copied.withheld += 1
    assert chooser.withheld == 2


def test_branch_summary_reports_how_often_the_kept_potion_was_offered_again() -> None:
    def game(side: int, hold: dict[str, Any] | None) -> dict[str, Any]:
        out: dict[str, Any] = {"status": "died", "branch": {"menu": "potion_drink", "side": side}}
        if hold is not None:
            out["hold"] = hold
        return out

    results = [
        game(0, {"kept": None, "withheld_menus": 0}),
        game(1, {"kept": "FIRE_POTION", "withheld_menus": 3}),
        game(1, {"kept": "SWIFT_POTION", "withheld_menus": 0}),
        game(1, None),
    ]
    summary = branch_summary(results, ["branch"] * 4)
    assert summary is not None
    assert summary["hold"] == {"kept": 2, "offered_again": 1, "withheld_menus": 3}


# --- where branch pairs and practice start -------------------------------------------------


def selection(prompt: str, cards: int = 3) -> dict[str, Any]:
    public = outside("card_selection", 6, potions=())
    public["context"]["interaction"]["prompt"] = prompt
    public["candidates"] = [
        {"verb": "confirm", "label": f"Confirm card {i}", "arguments": [], "subject": None}
        for i in range(cards)
    ]
    return public


def game_of(steps: list[tuple[dict[str, Any], dict[str, Any]]], seed: str = "S1") -> dict[str, Any]:
    return {
        "kind": "run",
        "status": "died",
        "seed": seed,
        "tag": f"t-{seed}",
        "steps": [{"factors": [(pack(public), 0)], "facts": facts} for public, facts in steps],
    }


def facts(kind: str, **extra: Any) -> dict[str, Any]:
    return {"kind": kind, "in_fight": False, "act": 1, "floor": 6, "hp": 50, "max_hp": 80, **extra}


def test_card_pick_pairs_start_only_where_the_prompt_asks_to_remove_or_upgrade() -> None:
    menus = [
        selection("Choose a card to Remove."),
        selection("Choose a card to Upgrade."),
        selection("Choose a card to Transform."),
        selection("Choose 2 cards to Remove."),
        selection("Choose a card to Upgrade.", cards=1),  # one answer: no pair
    ]
    game = game_of([(m, facts("card_selection")) for m in menus])
    assert [pick_menu(game, t, "remove") for t in range(5)] == [True, False, False, True, False]
    assert [pick_menu(game, t, "upgrade") for t in range(5)] == [False, True, False, False, False]
    sources = select_sources(
        [game], {"pick_pairs": {"remove": 3, "upgrade": 2}}, random.Random(4), 1
    )
    picks = Counter((s["pick"], s["index"]) for s in sources["branches"])
    assert set(picks) == {("remove", 0), ("remove", 3), ("upgrade", 1)}
    assert sources["shortfall"] == {"pick:remove": 1, "pick:upgrade": 1}
    with pytest.raises(ValueError, match="Unknown card-pick pair"):
        select_sources([game], {"pick_pairs": {"transform": 1}}, random.Random(4), 1)


def test_rest_site_pairs_never_start_at_full_hp_and_mostly_start_high() -> None:
    hps = [80, 80, 80, 76, 70, 64, 56, 40, 24, 12]
    game = game_of([(outside("rest_site", 6), facts("rest_site", hp=hp)) for hp in hps])
    plan = {"branch_points": {"rest_site": 4}, "rest_site_hp": {"at_least": 0.7, "share": 0.75}}
    for seed in range(30):
        sources = select_sources([game], plan, random.Random(seed), 1)
        fractions = sorted(s["hp"] / s["max_hp"] for s in sources["branches"])
        assert len(fractions) == 4 and max(fractions) < 1.0
        assert sum(f >= 0.7 for f in fractions) == 3  # 76 and 70 and 64 of 80 are high
    # A high-HP tier that falls short is filled from the others, and back.
    short = {"branch_points": {"rest_site": 6}, "rest_site_hp": {"at_least": 0.7, "share": 1.0}}
    sources = select_sources([game], short, random.Random(1), 1)
    assert len(sources["branches"]) == 6 and "branch:rest_site" not in sources["shortfall"]
    plain = select_sources([game], {"branch_points": {"rest_site": 10}}, random.Random(1), 1)
    assert len(plain["branches"]) == 10  # without the declaration, full HP is allowed


def test_most_drink_pairs_start_in_elite_or_boss_fights() -> None:
    steps = []
    for encounter in ["monster"] * 6 + ["elite"] * 3 + ["boss"] * 3:
        steps.append((turn(encounter), facts("combat_turn", in_fight=True, encounter=encounter)))
    game = game_of(steps)
    plan = {"potion_pairs": {"drink": 4}, "drink_elite_boss_share": 0.75}
    for seed in range(20):
        sources = select_sources([game], plan, random.Random(seed), 1)
        kinds = [game["steps"][s["index"]]["facts"]["encounter"] for s in sources["branches"]]
        assert len(kinds) == 4 and sum(k in ("elite", "boss") for k in kinds) == 3


def boss_game(seed: str, boss: str, won: bool) -> dict[str, Any]:
    fight = turn("boss", floor=33)
    fight["context"]["persistent"]["run"]["act"] = 2
    game = game_of(
        [(fight, facts("combat_turn", in_fight=True, encounter="boss", act=2, floor=33))], seed
    )
    game["fights"] = [{"type": "boss", "act": 2, "floor": 33, "enemies": [boss], "won": won}]
    return game


def test_boss_practice_is_drawn_toward_the_bosses_it_loses_to() -> None:
    games = [boss_game(f"A{i}", "CRUSHER", i > 8) for i in range(10)]  # lost 9 of 10
    games += [boss_game(f"B{i}", "KNIGHT", i > 0) for i in range(10)]  # lost 1 of 10
    rates = boss_rates(games)
    assert rates[("2", "CRUSHER")] == {"reached": 10, "lost": 9, "weight": 10 / 12}
    assert rates[("2", "KNIGHT")] == {"reached": 10, "lost": 1, "weight": 2 / 12}
    plan = {"own_fight_starts": {"boss": {"2": 4}}, "boss_practice": "loss_rate"}
    tally: Counter[str] = Counter()
    for seed in range(200):
        sources = select_sources(games, plan, random.Random(seed), 1)
        assert len(sources["own_fights"]) == 4
        tally.update(s["seed"][0] for s in sources["own_fights"])
    assert tally["A"] > 2.5 * tally["B"]
    assert sources["boss_practice"]["act2:CRUSHER"]["lost"] == 9
    uniform_plan = {"own_fight_starts": {"boss": {"2": 4}}}
    assert "boss_practice" not in select_sources(games, uniform_plan, random.Random(1), 1)


def test_weighted_sample_draws_without_replacement() -> None:
    items = list(range(6))
    for seed in range(20):
        drawn = weighted_sample(items, [1, 1, 1, 1, 1, 50], 3, random.Random(seed))
        assert len(set(drawn)) == 3
    hits = sum(
        5 in weighted_sample(items, [1, 1, 1, 1, 1, 50], 1, random.Random(s)) for s in range(200)
    )
    assert hits > 180


# --- reports -------------------------------------------------------------------------------


def lost(fights: list[dict[str, Any]], floor: int = 20, status: str = "died") -> dict[str, Any]:
    return {"status": status, "fights": fights, "maximum_floor": floor}


def a_fight(
    kind: str, act: int, enemies: list[str], won: bool | None, hp: int = 40
) -> dict[str, Any]:
    return {
        "type": kind,
        "act": act,
        "floor": 20,
        "enemies": enemies,
        "hp_start": hp,
        "max_hp_start": 80,
        "won": won,
    }


def test_the_fight_that_ended_a_game_is_reported() -> None:
    died = lost([a_fight("monster", 1, ["A"], True), a_fight("boss", 2, ["CRUSHER"], False, 20)])
    assert ending_fight(died) == {
        "in_fight": True,
        "type": "boss",
        "act": 2,
        "floor": 20,
        "enemies": ["CRUSHER"],
        "hp_start": 20,
        "max_hp": 80,
    }
    outside_fights = lost([a_fight("monster", 1, ["A"], True)], floor=12)
    assert ending_fight(outside_fights) == {"in_fight": False, "floor": 12}
    assert ending_fight(lost([], status="victory")) is None
    summary = ending_summary(
        [died, died, outside_fights, lost([a_fight("elite", 2, ["X", "Y"], False, 60)])]
    )
    assert summary["deaths"] == 4
    assert summary["by_act_and_type"] == {"act2:boss": 2, "act2:elite": 1, "outside_fights": 1}
    assert summary["top_enemies"][0] == {
        "enemies": "act2 boss CRUSHER",
        "deaths": 2,
        "hp_fraction_at_start": 0.25,
    }
    assert summary["top_enemies"][1]["enemies"] == "act2 elite X+Y"


def test_a_test_is_paired_game_by_game_with_the_one_before() -> None:
    def test(floors: list[int | None]) -> dict[str, Any]:
        return {
            "round": 10,
            "games_detail": [{"seed": f"D{i}", "maximum_floor": f} for i, f in enumerate(floors)],
        }

    before, after = test([10, 20, 30, None, 15]), test([12, 20, 29, 40, 18])
    paired = paired_difference(before, after)
    assert paired is not None
    diffs = [2, 0, -1, 3]
    assert paired["games"] == 4 and paired["against"] == "round 10"
    assert paired["mean_floor_difference"] == round(sum(diffs) / 4, 2)
    sd = math.sqrt(sum((d - 1) ** 2 for d in diffs) / 3)
    assert paired["range_95"] == round(1.96 * sd / 2, 2)
    assert (paired["higher"], paired["lower"], paired["same"]) == (2, 1, 1)
    assert paired_difference(before, test([None] * 5)) is None
    named = paired_difference(before, after, "main-v13 round 30")
    assert named is not None and named["against"] == "main-v13 round 30"


def test_the_console_prints_one_short_line_per_round_and_test() -> None:
    entry = {
        "round": 3,
        "finished_at": 1_800_000_000.0,
        "round_interval_seconds": 1440.0,
        "runs": {
            "mean_floor": 27.1,
            "act1_clears": 300,
            "act2_clears": 40,
            "wins": 1,
            "games": 384,
            "failed": 2,
        },
        "own_fights": {
            "boss": {
                "act1": {"fights": 12, "failed": 0, "won": 6},
                "act2": {"fights": 24, "failed": 1, "won": 8},
            }
        },
        "branches": {"compared": 130},
        "learning_rate": 1.19e-4,
    }
    line = short_round(entry)
    assert "\n" not in line and len(line) < 200
    assert line.startswith("r3 ") and "24.0 min" in line and "floor 27.1" in line
    assert "boss 14/36" in line and "pairs 130" in line and "lr 0.000119" in line
    test = {
        "paired_vs_previous": {
            "against": "round 10",
            "games": 126,
            "mean_floor_difference": 0.8,
            "range_95": 1.9,
            "higher": 50,
            "lower": 45,
            "same": 31,
        },
        "endings": {"by_act_and_type": {"act1:boss": 20, "act2:boss": 40}},
    }
    text = short_test(test)
    assert text.splitlines() == [
        "paired vs round 10: +0.80 ± 1.90 floors (126 games; higher 50, lower 45, same 31)",
        "deaths: act1:boss 20, act2:boss 40",
    ]
    assert short_test({}).startswith("paired: no earlier test")


def test_the_first_test_is_paired_with_the_continued_runs_last_test(
    tmp_path: Path, monkeypatch: Any
) -> None:
    from spireshift import entity_training

    trainer = entity_training.Trainer.__new__(entity_training.Trainer)
    trainer.root = tmp_path
    earlier = tmp_path / "artifacts" / "main-v13"
    earlier.mkdir(parents=True)
    last = {"round": 30, "games_detail": []}
    (earlier / "progress.json").write_text(json.dumps({"development": [{"round": 20}, last]}))
    progress: dict[str, Any] = {"development": [], "continued_from": {"area": "artifacts/main-v13"}}
    assert trainer.previous_test(progress) == (last, "main-v13 round 30")
    progress["development"] = [{"round": 10}]
    assert trainer.previous_test(progress) == ({"round": 10}, None)
    assert trainer.previous_test({"development": [], "continued_from": None}) == (None, None)
    copy.deepcopy(progress)  # plain data only


# --- a round with card-pick pairs and held drink pairs ---------------------------------------


def v14_script(act: int = 1) -> list[tuple[dict[str, Any], bool]]:
    """main-v13's test run (shops and potions) with rooms, potion ids and an upgrade menu."""
    out: list[tuple[dict[str, Any], bool]] = []
    for public, fighting in shop_script(act):
        public = copy.deepcopy(public)
        public["context"]["persistent"]["run"]["act_definition_id"] = "UNDERDOCKS"
        for c in public["candidates"]:
            subject = c.get("subject") or {}
            if subject.get("role") == "potion":
                subject["properties"] = {"definition_id": "FIRE_POTION", "slot": 0}
        out.append((public, fighting))
        if not fighting and public["context"]["interaction"]["kind"] == "rest_site":
            upgrade = selection("Choose a card to Upgrade.", cards=2)
            upgrade["context"]["persistent"]["run"]["act"] = act
            out.append((upgrade, False))
    return out


def test_rounds_play_card_pick_pairs_and_held_drink_pairs(
    tmp_path: Path, monkeypatch: Any, capsys: Any
) -> None:
    import test_entity_v9
    from test_entity_learning import fake_trainer
    from test_entity_v9 import own_game

    from spireshift import entity_game
    from spireshift.entity_model import EntityPolicy, ModelConfig

    monkeypatch.setattr(test_entity_v9, "script", v14_script)
    trainer = fake_trainer(
        tmp_path,
        monkeypatch,
        rounds=3,
        overlap=True,
        potion_pairs={"drink": 1},
        pick_pairs={"upgrade": 1},
        potion_hold=True,
        drink_elite_boss_share=0.75,
        potion_score="elite_boss",
        potion_replays=2,
        branch_horizon="run",
        console="short",
        ppo={
            "minibatch_steps": 8,
            "decoupled": True,
            "credit": "two_level",
            "branch_share": 0.1,
            "branch_weight_cap": 16.0,
            "group_weight_cap": 32.0,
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
            result = {
                **result,
                "status": "died",
                "checkpoint": {"decisions": 1, "public": result["final_public"]},
            }
        return result

    monkeypatch.setattr(entity_game, "episode", game)
    progress = trainer.train()
    branches = [j for j in jobs if j["kind"] == "branch"]
    picks = [j for j in branches if j["branch"].get("pick")]
    drinks = [j for j in branches if j["branch"].get("potion") == "drink"]
    assert picks and {j["branch"]["menu"] for j in picks} == {"pick_upgrade"}
    assert all("group" not in j["branch"] and "hold" not in j["branch"] for j in picks)
    assert drinks and all(j["branch"]["hold"] is True for j in drinks)
    for r in progress["rounds"][1:]:
        assert set(r["branches"]["by_menu"]) == {"pick_upgrade", "potion_drink"}
        assert r["fit"]["branch"]["potion_steps"] == 4
    lines = [x for x in capsys.readouterr().out.splitlines() if x.startswith("r")]
    assert [x.split()[0] for x in lines] == ["r1", "r2", "r3"]
    assert all("floor" in x and "{" not in x for x in lines)


def test_the_control_check_needs_held_and_card_pick_pairs_and_no_code_failures() -> None:
    from spireshift.entity_training import control_verdict

    plan = {"rounds": 2}
    good_round: dict[str, Any] = {
        "failed": [{"error": "ValueError: Incomplete public state: native_x"}],
        "branches": {
            "by_menu": {"potion_drink": {"compared": 2}, "pick_upgrade": {"compared": 1}},
            "games": {"hold": {"kept": 2, "offered_again": 1, "withheld_menus": 3}},
        },
        "own_fights": {"boss": {"act1": {"fights": 2, "failed": 0, "won": 1}}},
        "sources_taken": {"shortfall": {"pick:remove": 1}},
    }
    passed = control_verdict(plan, {"rounds": [{"failed": []}, good_round]})
    assert passed["passed"] and passed["problems"] == []
    assert passed["compared"] == {"pick_upgrade": 1, "potion_drink": 2}
    bad = copy.deepcopy(good_round)
    bad["failed"].append({"error": "KeyError: 'kept'"})
    bad["branches"]["by_menu"].pop("pick_upgrade")
    bad["branches"]["games"].pop("hold")
    verdict = control_verdict(plan, {"rounds": [bad]})
    assert not verdict["passed"]
    assert verdict["problems"] == [
        "1 of 2 rounds finished",
        "1 games failed in the code: KeyError: 'kept'",
        "no side kept a potion",
        "no card-pick pair compared",
    ]
