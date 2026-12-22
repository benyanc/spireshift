"""main-v28: cancel-or-upgrade pairs at the Smith's card menu, behaviour alarms, the
favourites report, no shadow critic and a start from saved weights files
(docs/entity-learning-v28.md)."""

from __future__ import annotations

import copy
import math
import random
import sys
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("torch")

import torch  # noqa: E402

from spireshift import entity_tuning  # noqa: E402
from spireshift.entity_game import branch_answer  # noqa: E402
from spireshift.entity_model import new_model  # noqa: E402
from spireshift.entity_policy import (  # noqa: E402
    CONTRACT,
    PairChooser,
    Player,
    cancel_answers,
    pack,
    pair_chooser,
)
from spireshift.entity_ppo import (  # noqa: E402
    Prepared,
    Settings,
    branch_credit,
    episode_rewards,
    grouped_step,
    pair_scale,
)
from spireshift.entity_sources import cancel_menu, select_sources  # noqa: E402
from spireshift.entity_training import (  # noqa: E402
    PLANS,
    behaviour_alarms,
    behaviour_rates,
    behaviour_report,
    save_weights,
    v28_problems,
    weights_start,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from test_entity_learning import SMALL, episode_from  # noqa: E402
from test_entity_v9 import branch_job, drive, menu, script  # noqa: E402
from test_entity_v19 import rest_site, step  # noqa: E402

CANCEL, INFLAME, STRIKE, DISCARD = 0, 1, 2, 3


def smith_menu(potion: bool = True) -> dict[str, Any]:
    public = menu("card_selection", 5)
    public["context"]["interaction"] = {
        "kind": "card_selection",
        "content": {},
        "prompt": "Choose a card to Upgrade.",
    }
    answers: list[tuple[str, str, dict[str, Any] | None]] = [
        ("cancel", "Cancel selection", None),
        ("confirm", "Confirm Inflame", None),
        ("confirm", "Confirm Strike", None),
    ]
    if potion:
        answers.append(
            (
                "activate",
                "Discard Fire Potion",
                {"public_slot": 50, "role": "potion", "label": None},
            )
        )
    public["candidates"] = [
        {"verb": verb, "label": label, "arguments": [], "subject": subject}
        for verb, label, subject in answers
    ]
    return public


def new_guard() -> Any:
    from spireshift.native_cycle_guard_v3 import new_guard as made

    return made("v3")


# --- plans ----------------------------------------------------------------------------------


def test_main_v28_is_main_v27_with_cancel_pairs_alarms_and_a_v24_start() -> None:
    v27, v28 = PLANS["main-v27"], PLANS["main-v28"]
    changed = {k for k in {*v27, *v28} if v27.get(k) != v28.get(k)}
    assert changed == {
        "area",
        "train_prefix",
        "continue_from",
        "cancel_pairs",
        "behaviour_alarms",
        "shadow_critic",
        "shadow_start",
        "live_kl_levels",
        "two_point_pairs",
    }
    assert v28["ppo"] == v27["ppo"] and not v28["shadow_critic"]
    assert set(v28["two_point_pairs"]) == {*v27["two_point_pairs"], "upgrade_or_cancel"}
    start = v28["continue_from"]
    assert start["area"] == "artifacts/entity-learning/main-v24" and start["round"] == 40
    assert start["state_from"] == {"area": "artifacts/entity-learning/main-v27", "round": 16}
    prefixes = [p["train_prefix"] for p in PLANS.values()]
    for name in ("main-v28", "control-v28"):
        assert prefixes.count(PLANS[name]["train_prefix"]) == 1
    control = PLANS["control-v28"]
    assert control["continue_from"] == start and control["cancel_pairs"] == 4
    assert not control["shadow_critic"] and control["behaviour_alarms"]


def test_the_v28_settings_are_live_and_checked() -> None:
    plan = PLANS["main-v28"]
    settings = Settings(**plan["ppo"])
    values = entity_tuning.defaults(plan, settings, 7.5e-5, 1.5e-5)
    assert values["cancel_pairs"] == 16
    assert values["kl_measure"] == "levels" and values["big_picture_target_kl"] == 0.1
    # Without a shadow critic, its own fields are not live (nothing to switch to).
    assert "credit_critic" not in values and "shadow_epochs" not in values
    raw = {**values, "cancel_pairs": 24}
    checked, problems = entity_tuning.check(raw, values)
    assert checked["cancel_pairs"] == 24 and not problems
    _, problems = entity_tuning.check({**values, "cancel_pairs": -1}, values)
    assert any("cancel_pairs" in p for p in problems)
    _, tuned = entity_tuning.apply(settings, plan, checked)
    assert tuned["cancel_pairs"] == 24
    assert entity_tuning.check_field("two_point_pairs", ["upgrade_or_cancel"]) is None


# --- cancel-or-upgrade pairs ---------------------------------------------------------------


def test_cancel_answers_are_a_card_menus_cancels() -> None:
    assert cancel_answers(smith_menu()) == (CANCEL,)
    only = smith_menu(potion=False)
    only["candidates"] = only["candidates"][:1]
    assert cancel_answers(only) == ()  # nothing else to do
    assert cancel_answers(rest_site()) == ()


def test_cancel_pairs_start_at_the_card_menu_after_a_smith() -> None:
    other = smith_menu()
    other["context"]["interaction"]["prompt"] = "Choose a card to Remove."
    steps = [
        step(rest_site(), kind="rest_site"),
        step(smith_menu(), kind="card_selection"),  # after a campfire, Upgrade: yes
        step(smith_menu(), kind="card_selection"),  # not after a campfire
        step(rest_site(), kind="rest_site"),
        step(other, kind="card_selection"),  # a removal prompt
    ]
    game = {"kind": "run", "status": "died", "seed": "S", "tag": "t", "steps": steps}
    assert [cancel_menu(game, t) for t in range(5)] == [False, True, False, False, False]
    sources = select_sources([game], {"cancel_pairs": 2}, random.Random(1), 1)
    assert [(s["index"], s["group"]) for s in sources["branches"]] == [(1, "cancel")]
    assert sources["shortfall"] == {"cancel": 1}


class Fixed:
    """A sampled player with fixed probabilities on the Smith's card menu."""

    greedy = False
    model_id = "m"

    def __init__(self, probs: list[float]) -> None:
        self.logs = [math.log(p) for p in probs]

    def encode(self, public: dict[str, Any]) -> Any:
        return public["context"]["interaction"]["kind"]

    def score(self, encoded: Any) -> tuple[list[float], list[float]]:
        return list(self.logs), [0.1]


def test_a_cancel_pair_cancels_on_side_0_and_upgrades_on_side_1() -> None:
    probs = [0.9, 0.04, 0.02, 0.04]  # Cancel, Inflame, Strike, Discard potion
    for n in range(20):
        answers = []
        for side in (0, 1):
            chooser = PairChooser(
                Fixed(probs),  # type: ignore[arg-type]
                f"x{side}-{n}",
                pair=(f"x0-{n}", f"x1-{n}"),
                side=side,
                group="cancel",
            )
            answer = chooser(smith_menu())
            answers.append(answer["effective_action_index"])
            # w = P(cancel) / (P(cancel) + P(cards)); the potion is in neither group.
            assert chooser.weight == pytest.approx(0.9 / 0.96)
            assert chooser.pair_probs == pytest.approx((0.9, 0.06))
            # The recorded probability is the policy's own, as in every grouped pair.
            assert answer["log_probability"] == pytest.approx(
                math.log(probs[answer["effective_action_index"]])
            )
            if side == 1:
                assert chooser.finished is True and not chooser.upgrading
        assert answers[0] == CANCEL and answers[1] in (INFLAME, STRIKE)


def test_a_card_side_that_selects_before_confirming_finishes_the_upgrade() -> None:
    selecting = smith_menu(potion=False)
    for c in selecting["candidates"][1:]:
        c["verb"], c["label"] = "select", c["label"].replace("Confirm", "Select")
    confirm = smith_menu(potion=False)
    chooser = PairChooser(
        Fixed([0.98, 0.01, 0.01]),  # type: ignore[arg-type]
        "y1",
        pair=("y0", "y1"),
        side=1,
        group="cancel",
    )
    assert chooser(selecting)["effective_action_index"] in (INFLAME, STRIKE)
    assert chooser.upgrading and chooser.finished is False
    # The confirm menu still offers the cancel the policy prefers; the side cannot take it.
    for _ in range(5):
        follower = copy.deepcopy(chooser)
        assert follower(confirm)["effective_action_index"] != CANCEL
    chooser(confirm)
    assert chooser.finished is True and not chooser.upgrading


def test_cancel_pairs_reach_the_chooser_through_the_job() -> None:
    job = branch_job("z", 1)
    job["branch"].update(group="cancel", menu="upgrade_or_cancel")
    chooser = pair_chooser(Player(new_model(SMALL, 3)), job, new_guard())
    assert chooser.group == "cancel" and type(chooser) is PairChooser


def cancel_side(side: int, weight: float, hp_end: int) -> dict[str, Any]:
    facts = {"floor": 5, "hp": hp_end, "max_hp": 80, "in_fight": False}
    return {
        "kind": "branch",
        "status": "died",
        "steps": [{"factors": [(pack(smith_menu()), (CANCEL, INFLAME)[side])], "facts": facts}],
        "branch": {
            "pair": "k",
            "side": side,
            "group": "cancel",
            "menu": "upgrade_or_cancel",
            "weight": weight,
        },
        "pair_probs": [0.9, 0.06],
    }


def test_cancel_credit_is_the_two_answer_pair_gradient() -> None:
    w = 0.9 / 0.96
    episodes = [cancel_side(0, w, 40), cancel_side(1, w, 70)]
    report: dict[str, Any] = {}
    settings = Settings(credit="two_level", branch_share=0.3)
    a, b = branch_credit(
        [([Prepared([], 0.0, 0.3)], e, None, i) for i, e in enumerate(episodes)],
        {},
        settings,
        report,
    )
    results = [math.fsum(episode_rewards(e, None)) for e in episodes]
    assert a.advantage == pytest.approx(w * (1 - w) * (results[0] - results[1]))
    assert b.advantage == pytest.approx(-a.advantage)  # the critic's 0.3 plays no part
    assert a.cancel and b.cancel and not a.rest and grouped_step(a)
    assert pair_scale(a) == "cancel"
    # The policy preferred cancelling (side 0): the report says whether it won.
    won = results[0] > results[1]
    assert report["favourites"]["upgrade_or_cancel"] == {
        "won": int(won),
        "lost": int(not won),
        "tied": 0,
        "won_share": float(won),
    }


def test_favourites_split_card_rewards_into_cards_and_skips() -> None:
    take = menu("card_reward_selection", 3)
    take["candidates"].insert(
        1, {"verb": "activate", "label": "Take Inflame", "arguments": [], "subject": None}
    )
    report: dict[str, Any] = {}
    entries: list[tuple[list[Prepared], dict[str, Any], None, int]] = []
    for pair, (answers, ends, probs) in enumerate(
        [((0, 1), (60, 40), [0.5, 0.3]), ((0, 2), (40, 60), [0.5, 0.2])]
    ):
        for side in (0, 1):
            facts = {"floor": 3, "hp": ends[side], "max_hp": 80, "in_fight": False}
            episode = {
                "kind": "branch",
                "status": "died",
                "steps": [{"factors": [(pack(take), answers[side])], "facts": facts}],
                "branch": {
                    "pair": f"p{pair}",
                    "side": side,
                    "menu": "card_reward_selection",
                    "weight": 0.4,
                },
                "pair_probs": probs,
            }
            entries.append(([Prepared([], 0.0, 0.2)], episode, None, len(entries)))
    branch_credit(entries, {}, Settings(credit="two_level", drop_tied_pairs=True), report)
    results = [math.fsum(episode_rewards(e, None)) for _, e, _, _ in entries]
    assert results[0] != results[1] and results[2] != results[3]
    # Side 0 is the policy's favourite in both pairs.
    expected = {}
    for name, (r0, r1) in (
        ("card_reward_selection:cards", results[0:2]),
        ("card_reward_selection:take_or_skip", results[2:4]),
    ):
        won = r0 > r1
        expected[name] = {"won": int(won), "lost": int(not won), "tied": 0, "won_share": float(won)}
    assert report["favourites"] == expected


def test_branch_games_report_the_pairs_first_probabilities() -> None:
    player = Player(new_model(SMALL, 41))
    probs = []
    for side in (0, 1):
        answer = branch_answer(player, branch_job("q", side), new_guard())
        drive(answer, script()[:2])
        episode = episode_from(answer, "horizon", kind="branch")
        from spireshift.entity_game import pair_report

        report = pair_report(answer, answer.steps)
        assert set(report) >= {"pair_probs"} and len(report["pair_probs"]) == 2
        probs.append(report["pair_probs"])
        assert episode["steps"]
    assert probs[0] == probs[1]


def test_the_cancel_draw_must_be_the_streams_first() -> None:
    chooser = PairChooser(
        Fixed([0.5, 0.25, 0.25]),  # type: ignore[arg-type]
        "w1",
        pair=("w0", "w1"),
        side=1,
        group="cancel",
    )
    with pytest.raises(ValueError, match="first draw"):
        chooser.cancel_or_card(
            smith_menu(potion=False), [math.log(x) for x in (0.5, 0.25, 0.25)], "k"
        )
    key = f"{CONTRACT}|w1|0"
    no_card = smith_menu(potion=False)
    no_card["candidates"] = no_card["candidates"][:1] + [
        {
            "verb": "activate",
            "label": "Discard Fire Potion",
            "arguments": [],
            "subject": {"public_slot": 50, "role": "potion", "label": None},
        }
    ]
    chooser.potions = ((), (1,))
    with pytest.raises(ValueError, match="a cancel and a card"):
        chooser.cancel_or_card(no_card, [math.log(0.5)] * 2, key)


# --- behaviour alarms ----------------------------------------------------------------------


def deck(upgraded: int, chosen: int = 100, skip: float = 0.08, opened: int = 20) -> dict[str, Any]:
    return {
        "smith_offered": 200,
        "smith_chosen": chosen,
        "smith_upgraded": upgraded,
        "card_rewards_offered": 500,
        "card_reward_real_skip_rate": skip,
        "removal_offered": 200,
        "removal_opened": opened,
        "fight_potions": {
            "act1:boss": {"fights": 40, "mean_used": 1.0},
            "act2:boss": {"fights": 20, "mean_used": 0.4},
            "act1:normal": {"fights": 400, "mean_used": 0.1},
        },
    }


def test_behaviour_rates_read_the_deck_summary() -> None:
    rates = behaviour_rates(deck(90))
    assert rates["smith_upgraded"] == {"rate": 0.9, "menus": 100}
    assert rates["smith_chosen"] == {"rate": 0.5, "menus": 200}
    assert rates["card_skipped"] == {"rate": 0.08, "menus": 500}
    assert rates["removal_opened"] == {"rate": 0.1, "menus": 200}
    assert rates["boss_potions_used"] == {"rate": 0.8, "menus": 60}


def test_alarms_fire_on_cancelled_upgrades_and_halved_rates() -> None:
    first = behaviour_report(deck(90), None)
    assert first["alarms"] == []
    same = behaviour_report(deck(85), first)
    assert same["alarms"] == []
    bad = behaviour_report(deck(0, skip=0.2, opened=5), first)
    text = " | ".join(bad["alarms"])
    assert "only 0% of 100 Smiths upgraded" in text
    assert "smith_upgraded fell to 0.0" in text
    assert "removal_opened fell to 0.025" in text
    assert "card_skipped rose to 0.2" in text
    # Too few menus: no alarm.
    few = behaviour_rates({"smith_chosen": 10, "smith_upgraded": 0, "smith_offered": 20})
    assert behaviour_alarms(few, None) == []


# --- start from saved weights --------------------------------------------------------------


def test_a_weights_start_takes_the_files_and_another_runs_critic(tmp_path: Path) -> None:
    earlier = tmp_path / "artifacts/entity-learning/main-v24"
    critic_run = tmp_path / "artifacts/entity-learning/main-v27"
    (earlier / "weights").mkdir(parents=True)
    critic_run.mkdir(parents=True)
    model, ema, other = new_model(SMALL, 1), new_model(SMALL, 2), new_model(SMALL, 3)
    model_id = save_weights(earlier / "weights/play-r0041.pt", model)
    ema_id = save_weights(earlier / "weights/ema-r0040.pt", ema)
    optimizer = torch.optim.AdamW(other.parameters(), lr=1e-3)
    loss = sum(p.sum() for p in other.parameters())
    loss.backward()  # type: ignore[union-attr]
    optimizer.step()
    torch.save(
        {
            "config": other.config.__dict__,
            "model": other.state_dict(),
            "ema": other.state_dict(),
            "optimizer": optimizer.state_dict(),
            "critic": {k: v + 1 for k, v in other.state_dict().items()},
            "critic_optimizer": optimizer.state_dict(),
            "round": 16,
        },
        critic_run / "trainer-state.pt",
    )
    origin: dict[str, Any] = {
        "area": "artifacts/entity-learning/main-v24",
        "round": 40,
        "weights": {
            "model": "weights/play-r0041.pt",
            "model_id": model_id,
            "ema": "weights/ema-r0040.pt",
            "ema_id": ema_id,
        },
        "state_from": {"area": "artifacts/entity-learning/main-v27", "round": 16},
    }
    saved = weights_start(tmp_path, origin)
    assert saved["round"] == 40
    for key, value in model.state_dict().items():
        assert torch.equal(saved["model"][key], value)
    for key, value in ema.state_dict().items():
        assert torch.equal(saved["ema"][key], value)
    first = next(iter(saved["critic"]))
    assert torch.equal(saved["critic"][first], other.state_dict()[first] + 1)
    moments = saved["optimizer"]["state"]
    assert moments and all(float(m["exp_avg"].abs().sum()) == 0.0 for m in moments.values())
    assert all(float(m["exp_avg_sq"].abs().sum()) > 0.0 for m in moments.values())
    assert all(
        float(m["exp_avg"].abs().sum()) > 0.0 for m in saved["critic_optimizer"]["state"].values()
    )  # the critic's own optimizer is its own: kept whole
    wrong = copy.deepcopy(origin)
    wrong["weights"]["ema_id"] = model_id
    with pytest.raises(ValueError, match="ema weights file"):
        weights_start(tmp_path, wrong)
    late = copy.deepcopy(origin)
    late["state_from"]["round"] = 17
    with pytest.raises(ValueError, match="declared round"):
        weights_start(tmp_path, late)


# --- control check -------------------------------------------------------------------------


def test_the_control_check_asks_for_every_v28_report() -> None:
    plan = PLANS["control-v28"]
    problems = v28_problems(plan, {}, [{"round": 1}, {"round": 2, "branches": {"compared": 3}}])
    text = " | ".join(problems)
    for part in (
        "no cancel-or-upgrade pair compared",
        "no behaviour rates",
        "no favourites report",
        "the v28 settings are not live",
        "not measured per level",
        "did not start from the declared weights",
    ):
        assert part in text
    good: dict[str, Any] = {
        "round": 2,
        "behaviour": {"rates": {}, "alarms": []},
        "fit": {"level_kls_by_pass": [[0.01, 0.02]]},
        "tuning": {"values": dict.fromkeys([*entity_tuning.V28_PLAN, *entity_tuning.V28_KL], 0)},
        "branches": {
            "compared": 2,
            "by_menu": {"upgrade_or_cancel": {"compared": 2}},
            "favourites": {"upgrade_or_cancel": {"won": 1}},
            "follow_through": {"upgrade_or_cancel": {"finished": 2}},
        },
    }
    weights = plan["continue_from"]["weights"]
    progress = {"continued_from": {"model_id": weights["model_id"], "ema_id": weights["ema_id"]}}
    assert v28_problems(plan, progress, [good, good]) == []
    unfinished = copy.deepcopy(good)
    unfinished["branches"]["follow_through"]["upgrade_or_cancel"]["unfinished"] = 1
    assert "did not finish the upgrade" in " | ".join(
        v28_problems(plan, progress, [good, unfinished])
    )
