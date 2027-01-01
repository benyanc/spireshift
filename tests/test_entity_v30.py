"""main-v30 (docs/entity-learning-v30.md): pairs compared directly, limits on certainty and
movement outside fights, Test Subject's later forms, skip sides that cannot reopen their
reward, pairs without stray potion answers, tests kept and rerun, game build v67, and a
critic rollback that restores the whole optimizer state."""

from __future__ import annotations

import copy
import math
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

torch = pytest.importorskip("torch")

import numpy as np  # noqa: E402

from spireshift import (  # noqa: E402
    entity_adapter,
    entity_direct,
    entity_game_build,
    entity_tuning,
)
from spireshift.entity_fight import ALL_FORMS, hp_rule, standing_hp  # noqa: E402
from spireshift.entity_game import branch_answer  # noqa: E402
from spireshift.entity_model import new_model  # noqa: E402
from spireshift.entity_policy import (  # noqa: E402
    PairChooser,
    PickPairChooser,
    Player,
    pack,
    pair_chooser,
)
from spireshift.entity_ppo import (  # noqa: E402
    Prepared,
    Settings,
    fit,
    fit_critic,
    prepare,
    value_function,
)
from spireshift.entity_sources import (  # noqa: E402
    plain_answers,
    plain_card_menu,
    plain_menu,
    select_sources,
)
from spireshift.entity_training import (  # noqa: E402
    ADAPTER_V6,
    GAME_BUILD_V66,
    GAME_BUILD_V67,
    PLANS,
    Trainer,
    v30_problems,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from test_entity_learning import SMALL  # noqa: E402
from test_entity_v9 import branch_episode, branch_job, drive, menu, recorded_run  # noqa: E402
from test_entity_v27 import reward_list  # noqa: E402
from test_entity_v28 import DISCARD, Fixed, new_guard, smith_menu  # noqa: E402

CPU = torch.device("cpu")
V30 = Settings(**PLANS["main-v30"]["ppo"])


# --- plans ----------------------------------------------------------------------------------


def test_main_v30_is_main_v29_with_the_eight_changes() -> None:
    v29, v30 = PLANS["main-v29"], PLANS["main-v30"]
    changed = {k for k in {*v29, *v30} if v29.get(k) != v30.get(k)}
    assert changed == {
        "area",
        "train_prefix",
        "continue_from",
        "replaces",
        "control_run",
        "enemy_hp_rule",
        "no_reclaim_all",
        "no_potion_pairs",
        "game_build",
        "adapter",
        "rerun_missing_tests",
        "live_pair_limits",
        "live_branch_share",
        "keep_ema_every",
        "ppo",
    }
    ppo = {k for k in {*v29["ppo"], *v30["ppo"]} if v29["ppo"].get(k) != v30["ppo"].get(k)}
    assert ppo == {
        "direct_pairs",
        "type_weights",
        "pair_weight",
        "pair_gap_clip",
        "certainty_weight",
        "certainty_cap",
        "move_weight",
        "move_limit",
        "ratio_cap",
    }
    assert (v30["game_build"], v30["adapter"]) == (GAME_BUILD_V67, ADAPTER_V6)
    assert v30["keep_ema_every"] == v30["development_every"] == 10
    assert v30["continue_from"] == {"area": v29["area"], "round": "latest"}
    assert v30["replaces"] == ["main-v28"] and v30["control_run"] == "control-v30"
    control = PLANS["control-v30"]
    assert Settings(**control["ppo"]).direct_pairs and "replaces" not in control
    prefixes = [p["train_prefix"] for p in PLANS.values()]
    assert prefixes.count(v30["train_prefix"]) == prefixes.count(control["train_prefix"]) == 1


def test_the_v30_settings_are_live_and_checked() -> None:
    plan = PLANS["main-v30"]
    values = entity_tuning.defaults(plan, V30, 7.5e-5, 1.5e-5)
    assert {*entity_tuning.V30_FIELDS} <= set(values) and "branch_share" not in values
    checked, problems = entity_tuning.check(
        {**values, "pair_weight": 2.0, "move_limit": 9.0}, values
    )
    assert checked["pair_weight"] == 2.0 and checked["move_limit"] == V30.move_limit
    assert len(problems) == 1
    assert entity_tuning.apply(V30, plan, checked)[0].pair_weight == 2.0
    v29 = PLANS["main-v29"]
    older = entity_tuning.defaults(v29, Settings(**v29["ppo"]), 7.5e-5, 1.5e-5)
    assert not {*entity_tuning.V30_FIELDS} & set(older)


# --- direct pairs ---------------------------------------------------------------------------


def slopes(margin: list[float], start: list[float], push: list[float]) -> list[float]:
    m = torch.tensor(margin, requires_grad=True)
    loss = entity_direct.pair_terms(m, torch.tensor(start), torch.tensor(push), 1.0).sum()
    loss.backward()  # type: ignore[no-untyped-call]
    assert m.grad is not None
    return [round(float(x), 4) + 0.0 for x in m.grad]


def test_a_pairs_push_does_not_depend_on_how_sure_the_player_was() -> None:
    # Even odds, and answers at 1 in 1,000 and at 1 in a billion: the same slope.
    for start in (0.0, -6.9, -20.7):
        assert slopes([start], [start], [2.0]) == [-2.0]
        assert slopes([-start], [-start], [-2.0]) == [2.0]


def test_a_pair_stops_once_it_moved_far_enough_or_its_answer_is_likely() -> None:
    assert slopes([1.1], [0.0], [2.0]) == [0.0]  # moved by more than the limit
    assert slopes([0.9], [0.0], [2.0]) == [-2.0]
    assert slopes([3.0], [2.9], [2.0]) == [0.0]  # already 95% against 5%
    assert slopes([8.0], [8.0], [-2.0]) == [2.0]  # but it may be pushed back down
    assert slopes([-3.5], [-20.0], [2.0]) == [0.0]  # a given-up answer: to a few percent
    assert slopes([-3.7], [-20.0], [2.0]) == [-2.0]
    assert slopes([0.3], [0.0], [0.0]) == [0.0]  # a tie teaches nothing


def test_gaps_share_one_scale_and_a_largest_push() -> None:
    def pair(gap: float, kind: str, replays: int = 1) -> Prepared:
        step = Prepared([], 0.0, 0.0, branch=True, pair_type=kind, gap=gap, replays=replays)
        step.versus = Prepared([], 0.0, 0.0, branch=True)
        return step

    tiny = [pair(1e-6, "campfire") for _ in range(20)]
    rows, scale = entity_direct.duels([*tiny, pair(-10.0, "map", 2)], V30)
    # The tiny type stays tiny (main-v29 divided each type by its own size).
    assert all(abs(d.push) < 1e-4 for d in rows[:-1]) and scale > 1.0
    assert rows[-1].push == -V30.pair_gap_clip and rows[-1].weight == V30.pair_weight / 2
    assert entity_direct.duels(tiny, V30)[1] == entity_direct.SCALE_FLOOR
    with pytest.raises(ValueError, match="both of its answers"):
        entity_direct.duels([Prepared([], 0.0, 0.0, branch=True)], V30)


def test_every_pair_lands_in_exactly_one_minibatch() -> None:
    import random

    rows = [SimpleNamespace(n=i) for i in range(10)]
    parts = entity_direct.split(rows, 4, random.Random(1))  # type: ignore[arg-type]
    assert sorted(d.n for part in parts for d in part) == list(range(10))  # type: ignore[attr-defined]
    assert len(parts) == 4 and {len(p) for p in parts} == {2, 3}


# --- certainty and movement -----------------------------------------------------------------


def limits(now: list[float], then: list[float], counted: list[bool] | None = None) -> Any:
    x = torch.log(torch.tensor([now])).requires_grad_()
    offered = torch.ones(1, len(now), dtype=torch.bool)
    mask = offered if counted is None else torch.tensor([counted])
    certain, moved = entity_direct.menu_terms(
        torch.log_softmax(x, -1), torch.log(torch.tensor([then])), offered, mask, V30
    )
    return x, certain, moved


def test_only_near_certain_answers_are_pushed_back() -> None:
    x, certain, moved = limits([0.98, 0.01, 0.01], [0.98, 0.01, 0.01])
    assert certain.item() == 0.0 and moved.item() == 0.0
    x, certain, _ = limits([0.9999, 0.00009, 0.00001], [0.9999, 0.00009, 0.00001])
    assert float(certain) == pytest.approx(math.log(9999) - math.log(99), abs=1e-2)
    certain.sum().backward()
    up = -x.grad[0]
    # What it gives up goes to the others by their own probability: the better one gains more.
    assert float(up[0]) < 0 and float(up[1]) == pytest.approx(9 * float(up[2]), rel=1e-3)


def test_being_sure_not_to_discard_is_left_alone() -> None:
    _, certain, _ = limits([0.9998, 0.0002], [0.9998, 0.0002], [True, False])
    assert float(certain) == 0.0  # the only other answer is a Discard
    _, certain, _ = limits([0.6, 0.3999, 0.0001], [0.6, 0.3999, 0.0001], [True, True, False])
    assert float(certain) == 0.0


def test_an_answer_may_move_by_a_factor_e_in_one_round() -> None:
    assert float(limits([0.5, 0.5], [0.25, 0.75])[2]) == 0.0
    assert float(limits([0.9, 0.1], [0.1, 0.9])[2]) > 2.0
    # Below 1% counts as 1%: from nothing to 2% is free, to 10% is not.
    assert float(limits([0.98, 0.02], [1 - 1e-7, 1e-7])[2]) == 0.0
    assert float(limits([0.9, 0.1], [1 - 1e-7, 1e-7])[2]) == pytest.approx(math.log(10) - 1.0)


def test_padding_and_discards_are_masked() -> None:
    rows = [np.log(np.array([0.5, 0.3, 0.2], dtype=np.float32)), np.zeros(1, dtype=np.float32)]
    start, offered, counted = entity_direct.padded_rows(rows, [(2,), ()], 4)
    assert offered.tolist() == [[True, True, True, False], [True, False, False, False]]
    assert counted.tolist()[0] == [True, True, False, False]
    assert start.shape == (2, 4) and bool(torch.isfinite(start).all())


# --- one whole update -----------------------------------------------------------------------


def test_an_update_moves_a_pair_toward_its_better_answer_and_reports_it() -> None:
    model = new_model(SMALL, 61)
    player = Player(model)
    runs = [recorded_run(player, f"W{i}") for i in range(3)]
    sides = [branch_episode(player, x, f"p{k}", "died") for k in range(3) for x in (0, 1)]
    for episode in sides:
        # Side 0 always ends far better.
        episode["steps"][-1]["facts"]["floor"] = 40 if episode["branch"]["side"] == 0 else 2
    settings = Settings(
        **{
            **PLANS["main-v30"]["ppo"],
            "minibatch_steps": 16,
            "death_credit": 0.0,
            "critic_epochs": 0,
            "pair_weight": 64.0,
        }
    )
    steps = prepare([*runs, *sides], value_function(model, CPU), settings)
    pairs = [s for s in steps if s.branch]
    assert len(pairs) == 3 and all(s.versus is not None and s.gap > 0 for s in pairs)
    ema, critic = copy.deepcopy(model), new_model(SMALL, 62)
    work = fit(
        model,
        ema,
        torch.optim.AdamW(model.parameters(), lr=1e-3),
        steps,
        settings,
        CPU,
        seed=1,
        critic=critic,
        critic_optimizer=torch.optim.AdamW(critic.parameters(), lr=1e-3),
    )
    direct = work["direct"]
    assert direct["pairs"]["pairs"] == 3 and direct["pairs"]["moved_toward_better"] == 1.0
    assert direct["pairs"]["largest_push"] <= settings.pair_gap_clip
    assert direct["certainty_before"]["menus"] > 0
    assert math.isfinite(direct["largest_gradient_norm"]) and "branch" not in work


def test_direct_pairs_refuse_the_old_scaling() -> None:
    model = new_model(SMALL, 63)
    steps = prepare([recorded_run(Player(model), "W1")], value_function(model, CPU), V30)
    bad = Settings(
        **{
            **PLANS["main-v30"]["ppo"],
            "type_weights": True,
            "separate_critic": False,
            "critic_epochs": 0,
        }
    )
    with pytest.raises(ValueError, match="type_weights"):
        fit(model, model, torch.optim.AdamW(model.parameters()), steps, bad, CPU, seed=1)


# --- Test Subject ---------------------------------------------------------------------------


def turn(*enemies: tuple[str, int, int]) -> dict[str, Any]:
    rows = [{"definition_id": n, "hp": hp, "max_hp": top} for n, hp, top in enemies]
    return {"context": {"interaction": {"content": {"context": {"enemies": rows}}}}}


def test_test_subjects_later_forms_are_hp_still_standing() -> None:
    assert standing_hp(turn(("TEST_SUBJECT", 111, 111))) == 636
    assert standing_hp(turn(("TEST_SUBJECT", 11, 111))) == 536
    assert standing_hp(turn(("TEST_SUBJECT", 0, 111))) == 525  # between two forms
    assert standing_hp(turn(("TEST_SUBJECT", 212, 212))) == 525
    assert standing_hp(turn(("TEST_SUBJECT", 13, 313))) == 13
    # An unknown maximum, and every other enemy: as shown.
    assert standing_hp(turn(("TEST_SUBJECT", 50, 120), ("QUEEN", 90, 400))) == 140
    assert hp_rule(ALL_FORMS) is standing_hp
    assert hp_rule(None)(turn(("TEST_SUBJECT", 111, 111))) == 111
    with pytest.raises(ValueError, match="Unknown enemy HP rule"):
        hp_rule("other")
    trainer = Trainer.__new__(Trainer)
    trainer.plan = PLANS["main-v30"]
    assert trainer.fight_rule()["enemy_hp_rule"] == ALL_FORMS


# --- skips ----------------------------------------------------------------------------------


def test_an_ordinary_pairs_skip_side_cannot_reopen_its_reward() -> None:
    frames = [(menu("card_reward_selection", 1), False), (reward_list(), False)]
    player = Player(new_model(SMALL, 7))
    checked = 0
    for pair in range(30):
        for side in (0, 1):
            job = branch_job(f"o{pair}", side)
            job["branch"]["no_reclaim"] = True
            answer = branch_answer(player, job, new_guard())
            drive(answer, copy.deepcopy(frames))
            skipped = answer.steps[0].factors[0][1] == 1  # the menu's Skip
            chooser = answer.core.chooser
            assert isinstance(chooser, PairChooser)
            assert chooser.withheld_claims == int(skipped)
            if skipped:
                checked += 1
                assert answer.steps[1].factors[0][1] != 0
    assert checked > 5


# --- potions --------------------------------------------------------------------------------


def test_pairs_about_something_else_draw_no_potion_answer() -> None:
    public = smith_menu()
    public["context"]["interaction"] = {"kind": "map_navigation", "content": {}}
    logs = [0.05, 0.05, 0.05, 0.05]
    logs[DISCARD] = 0.85
    plain = plain_answers(public)
    assert DISCARD not in plain and len(plain) == 3
    answers = set()
    for k in range(20):
        sides = [
            PairChooser(
                Fixed(logs),  # type: ignore[arg-type]
                f"{k}y{side}",
                pair=(f"{k}y0", f"{k}y1"),
                side=side,
                no_potions=True,
            )(public)["action_index"]
            for side in (0, 1)
        ]
        assert sides[0] != sides[1]
        answers |= set(sides)
    assert answers == set(plain)


def test_card_menu_pairs_draw_no_potion_answer() -> None:
    logs = [0.05, 0.05, 0.05, 0.05]
    logs[DISCARD] = 0.85
    for k in range(20):
        for side in (0, 1):
            chooser = PickPairChooser(
                Fixed(logs),  # type: ignore[arg-type]
                f"{k}y{side}",
                pair=(f"{k}y0", f"{k}y1"),
                side=side,
                no_cancel=True,
                no_potions=True,
            )
            public = smith_menu()
            taken = public["candidates"][chooser(public)["action_index"]]
            assert taken["verb"] != "cancel" and not taken["label"].startswith("Discard")


def test_the_flag_reaches_the_chooser_and_only_plain_menus_start_a_pair() -> None:
    job = branch_job("n", 0)
    job["branch"]["no_potions"] = True
    assert pair_chooser(Player(new_model(SMALL, 8)), job, new_guard()).no_potions
    public = smith_menu()

    def episode(shown: dict[str, Any]) -> dict[str, Any]:
        return {"steps": [{"facts": {}, "factors": [(pack(shown), 0)]}]}

    assert plain_menu(episode(public), 0) and plain_card_menu(episode(public), 0)
    few = copy.deepcopy(public)
    few["candidates"] = [public["candidates"][DISCARD], public["candidates"][1]]
    assert not plain_menu(episode(few), 0) and not plain_card_menu(episode(few), 0)


def test_sources_mark_the_pairs_they_start() -> None:
    import random

    runs = [recorded_run(Player(new_model(SMALL, 9)), f"W{i}") for i in range(4)]
    plan = {
        "branch_points": {"map_navigation": 2, "card_reward_selection": 2},
        "no_potion_pairs": True,
        "no_reclaim_all": True,
    }
    found = select_sources(runs, plan, random.Random(1), 1)["branches"]
    kinds = {s["kind"] for s in found}
    assert "card_reward_selection" in kinds
    for start in found:
        rewards = start["kind"] == "card_reward_selection"
        assert bool(start.get("no_reclaim")) == rewards
        assert bool(start.get("no_potions")) == (not rewards)


# --- tests kept and rerun -------------------------------------------------------------------


def trainer_with(plan: dict[str, Any], out: Path) -> Trainer:
    trainer = Trainer.__new__(Trainer)
    trainer.plan, trainer.out = plan, out
    return trainer


def test_a_cut_off_test_is_played_again() -> None:
    trainer = trainer_with(PLANS["main-v30"], Path("unused"))
    rounds = [{"round": i} for i in range(1, 21)]
    done = {"rounds": rounds, "development": [{"round": 10}, {"round": 20}]}
    assert trainer.missing_test(done) is None
    assert trainer.missing_test({**done, "development": [{"round": 10}]}) == 20
    assert trainer.missing_test({"rounds": rounds[:15], "development": []}) is None
    assert trainer.missing_test({"rounds": [], "development": []}) is None
    trainer.plan = PLANS["main-v29"]
    assert trainer.missing_test({"rounds": rounds, "development": []}) is None


def test_every_tests_weights_are_kept(tmp_path: Path) -> None:
    (tmp_path / "weights").mkdir()
    tests = [
        {"round": r, "wins": w, "act2_clears": 0, "act1_clears": 0, "mean_floor": 1.0}
        for r, w in ((10, 5), (20, 1), (30, 2))
    ]
    for row in tests:
        (tmp_path / "weights" / f"ema-r{row['round']:04d}.pt").touch()
    trainer_with(PLANS["main-v30"], tmp_path).prune_ema({"development": tests})
    assert len(list((tmp_path / "weights").iterdir())) == 3
    trainer_with(PLANS["main-v29"], tmp_path).prune_ema({"development": tests})
    assert len(list((tmp_path / "weights").iterdir())) == 2


# --- control check --------------------------------------------------------------------------


def test_the_control_check_reads_the_direct_pairs() -> None:
    plan = PLANS["control-v30"]
    entry: dict[str, Any] = {
        "round": 2,
        "fit": {
            "direct": {
                "pairs": {"pairs": 4, "largest_push": 2.5},
                "certainty_before": {"menus": 50},
            }
        },
        "tuning": {"values": {name: 1 for name in entity_tuning.V30_FIELDS}},
        "branches": {"compared_pairs": [{"menu": "map_navigation", "better": "A", "worse": "B"}]},
    }
    assert v30_problems(plan, [entry]) == []
    bad = copy.deepcopy(entry)
    bad["fit"]["direct"] = {"pairs": {"pairs": 1, "largest_push": 9.0}}
    bad["tuning"] = {}
    bad["branches"]["compared_pairs"][0]["worse"] = "Discard Fire Potion"
    text = " | ".join(v30_problems(plan, [bad]))
    assert "harder than its limit" in text and "not measured" in text
    assert "not live" in text and "1 pairs compared a potion" in text
    assert "no pair taught" in v30_problems(plan, [{"round": 1}])[0]


# --- game build v67 and the critic's optimizer ----------------------------------------------


def test_game_build_v67_declares_the_queue_lock_on_top_of_v66() -> None:
    spec = entity_game_build.SPECS[entity_game_build.QUEUE_PATCH]
    assert spec["patches"] == (
        *entity_game_build.SPECS[entity_game_build.PARASOL_PATCH]["patches"],
        entity_game_build.QUEUE_PATCH,
    )
    doc = entity_game_build.declaration(ROOT, GAME_BUILD_V67)  # checks the patch bytes
    earlier = entity_game_build.declaration(ROOT, GAME_BUILD_V66)
    assert doc["replaces"] == earlier["replaces"] and doc["build"]["report_id"]
    assert doc["build"]["report"] == spec["workspace"] + "/report.json"
    adapter = entity_adapter.declaration(ROOT, ADAPTER_V6)
    assert adapter["build"]["report"] == entity_adapter.WORKSPACE_V6 + "/report.json"
    assert adapter["build"]["report_id"]


def test_the_queue_lock_changes_only_the_queue_class() -> None:
    patch = (ROOT / entity_game_build.QUEUE_PATCH).read_text().splitlines()
    files = {line[6:] for line in patch if line.startswith(("--- a/", "+++ b/"))}
    assert files == {"src/Sts2Headless/RunSimulator.cs"}
    removed = [x for x in patch if x.startswith("-") and not x.startswith("---")]
    added = [x for x in patch if x.startswith("+") and not x.startswith("+++")]
    # Every step on the shared queue goes through the locked TryDequeue, Enqueue or Clear.
    assert any("_queue.Dequeue()" in x for x in removed)
    assert not any("_queue.Dequeue()" in x or "_queue.Count" in x for x in added)
    # Nothing outside the queue class is touched: its hunks end before line 160.
    starts = [int(x.split("+")[1].split(",")[0]) for x in patch if x.startswith("@@")]
    assert max(starts) < 160


def test_rejected_critic_updates_leave_no_trace_in_a_used_optimizer() -> None:
    """The optimizer comes from earlier rounds with its averages and step counts, and gets
    exactly those back when none of this round's updates helped."""
    model = new_model(SMALL, 51)
    runs = [recorded_run(Player(model), f"W{i}") for i in range(4)]
    settings = Settings(
        **{
            **PLANS["main-v17"]["ppo"],
            "minibatch_steps": 8,
            "decoupled": False,
            "critic_epochs": 3,
            "critic_patience": 1,
        }
    )
    critic, cpu = new_model(SMALL, 52), torch.device("cpu")
    steps = prepare(runs, value_function(critic, cpu), settings)
    held = [s for s in steps if s.episode == 3 and s.big_picture]
    train = [s for s in steps if s.episode != 3]
    optimizer = torch.optim.AdamW(critic.parameters(), lr=1e-4)
    for p in critic.parameters():
        p.grad = torch.ones_like(p)
    optimizer.step()
    for group in optimizer.param_groups:
        group["lr"] = 3.0  # every update now makes the held-back error worse
    weights = copy.deepcopy(critic.state_dict())
    state = copy.deepcopy(optimizer.state_dict()["state"])
    work = fit_critic(critic, optimizer, train, held, settings, cpu, seed=1)
    assert work["updates"] > 0 and work["holdout_mse_best"] == work["holdout_mse_before"]
    assert all(torch.equal(weights[k], v) for k, v in critic.state_dict().items())
    after = optimizer.state_dict()["state"]
    assert after.keys() == state.keys() and state
    for key, held_state in state.items():
        assert set(held_state) == {"step", "exp_avg", "exp_avg_sq"} == set(after[key])
        assert all(torch.equal(held_state[name], after[key][name]) for name in held_state)


def test_an_answer_that_comes_back_from_nowhere_pushes_no_harder_than_the_cap() -> None:
    change = torch.tensor([-3.0, 0.0, 1.0, 2.3, 5.0, 120.0], requires_grad=True)
    ratio = entity_direct.bounded_ratio(change, 10.0)
    ratio.sum().backward()  # type: ignore[no-untyped-call]
    assert change.grad is not None and bool(torch.isfinite(ratio).all())
    # Up to 10 times it is the plain ratio; past it the push stays at 10.
    assert torch.allclose(ratio[:4], torch.exp(change[:4]))
    assert torch.allclose(change.grad, torch.exp(change.detach().clamp(max=math.log(10))))
    assert not bool(torch.isfinite(entity_direct.bounded_ratio(change, None)).all())
    assert PLANS["main-v30"]["ppo"]["ratio_cap"] == 10.0
    assert Settings(**PLANS["main-v29"]["ppo"]).ratio_cap is None


def test_the_pair_report_counts_only_pairs_with_something_to_teach() -> None:
    def duel(push: float, start: float) -> entity_direct.Duel:
        step = object()
        return entity_direct.Duel(step, step, push, 8.0, "x", start)  # type: ignore[arg-type]

    # Won by the second answer; a tie; the better answer already far ahead; from nowhere.
    rows = [duel(-1.0, 0.0), duel(0.0, 0.0), duel(1.0, 9.0), duel(3.0, -80.0)]
    report = entity_direct.duel_report(rows, [-0.4, 1.0, 5.0, -40.0], 0.25)
    assert report["pairs"] == 4 and report["ties"] == 1 and report["teaching"] == 2
    # -80 to -40 is still under one percent: it gained nothing.
    assert report["mean_gain"] == pytest.approx(0.1)
    assert report["moved_toward_better"] == 0.5
