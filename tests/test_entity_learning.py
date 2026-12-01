"""Offline checks of the entity learner: encoding, play bookkeeping, credit and PPO."""

from __future__ import annotations

import math
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from spireshift.engine_neural import INPUT_SCHEMA  # noqa: E402
from spireshift.entity_encoder import encode  # noqa: E402
from spireshift.entity_model import (  # noqa: E402
    ModelConfig,
    collate,
    forward_all,
    model_identity,
    new_model,
)
from spireshift.entity_policy import Core, EntityAnswer, Player, pack, unpack  # noqa: E402
from spireshift.entity_ppo import (  # noqa: E402
    Settings,
    auxiliary_targets,
    episode_rewards,
    fit,
    prepare,
    value_function,
)

SMALL = ModelConfig(width=32, layers=2, heads=4, feedforward=64)


def card(
    slot: int, name: str, damage: int | None = None, block: int | None = None
) -> dict[str, Any]:
    stats = {k: v for k, v in (("damage", damage), ("block", block)) if v is not None}
    return {
        "cost": "1",
        "definition_id": name.upper(),
        "entity_id": {"public_slot": slot},
        "name": name,
        "public_card_views": {"interaction:/context/player/hand/*": {"stats": stats}},
    }


def combat(hp: int, enemy_hp: int, attack: int, floor: int = 3) -> dict[str, Any]:
    hand = [card(10, "Strike", damage=6), card(11, "Defend", block=5)]
    enemy = {
        "definition_id": "CULTIST",
        "entity_id": {"public_slot": 20},
        "hp": enemy_hp,
        "max_hp": 50,
        "intents": [{"type": "Attack", "damage": attack}],
        "statuses": [{"definition_id": "RITUAL", "amount": 3}],
    }
    return {
        "schema_version": INPUT_SCHEMA,
        "context": {
            "interaction": {
                "kind": "combat_turn",
                "content": {
                    "context": {
                        "kind": "combat",
                        "encounter_type": "elite",
                        "round": 1,
                        "enemies": [enemy],
                        "player": {
                            "player_entity_id": {"public_slot": 0},
                            "energy": 3,
                            "hand": hand,
                        },
                    }
                },
            },
            "persistent": {
                "player": {"entity_id": {"public_slot": 0}, "hp": hp, "max_hp": 80},
                "run": {"act": 1, "floor": floor},
            },
            "reads": [
                {
                    "kind": "combat_piles",
                    "content": {
                        "kind": "combat_piles",
                        "zones": [{"zone": "draw", "cards": [card(12, "Bash", damage=8)]}],
                    },
                }
            ],
            "referents": [{"public_slot": 0, "role": "player"}],
        },
        "candidates": [
            {"verb": "end_turn", "label": "End turn", "arguments": [], "subject": None},
            {
                "verb": "play",
                "label": "Play Strike",
                "subject": {"public_slot": 10, "properties": hand[0]},
                "arguments": [{"role": "target", "entity": {"role": "enemy", "properties": enemy}}],
            },
            {
                "verb": "play",
                "label": "Play Defend",
                "subject": {"public_slot": 11, "properties": hand[1]},
                "arguments": [],
            },
        ],
    }


def frame(public: dict[str, Any], n: int) -> dict[str, Any]:
    return {
        "schema_version": "shared-public-decision-v1",
        "contract": "official_cli_shared_public_graph_v1",
        "terminal": False,
        "binding_id": f"binding-{n}",
        "observation": {"runtime_instance_id": "runtime", "snapshot_id": f"snap-{n}"},
        "public_input": public,
        "actions": [
            {"key": f"k{i}", "raw_index": i, "bound_action_id": f"b{n}-{i}"}
            for i in range(len(public["candidates"]))
        ],
    }


def receipt(f: dict[str, Any], choice: dict[str, Any], n: int) -> dict[str, Any]:
    return {
        "binding_id": f["binding_id"],
        "delivery": "delivered",
        "delivery_domain": "native",
        "bound_action_id": choice["bound_action_id"],
        "runtime_instance_id": "runtime",
        "before_snapshot_id": f"snap-{n}",
        "successor_snapshot_id": f"snap-{n + 1}",
    }


def test_encoder_reads_items_not_list_positions() -> None:
    public = combat(60, 40, 12)
    encoded = encode(public)
    assert encoded.action_tokens == 3
    # player sections, enemy, enemy power, hand cards, draw card, run summary...
    assert encoded.state_tokens >= 10
    assert encode(public).same(encoded)
    # Moving a card to another hand position changes nothing but order.
    swapped = combat(60, 40, 12)
    hand = swapped["context"]["interaction"]["content"]["context"]["player"]["hand"]
    hand.reverse()
    again = encode(swapped)
    assert sorted(again.table_row.tolist()) == sorted(encoded.table_row.tolist())
    # Changing incoming damage changes the representation.
    assert not encode(combat(60, 40, 13)).same(encoded)
    # Referents are skipped: they repeat facts already present elsewhere.
    without = combat(60, 40, 12)
    without["context"]["referents"] = []
    assert encode(without).same(encoded)


def test_batched_scores_match_single_decisions() -> None:
    model = new_model(SMALL, 1)
    model.eval()
    items = [encode(combat(60 - i, 40, 10 + i)) for i in range(4)]
    with torch.no_grad():
        logits, values = model(collate(items))
        for i, item in enumerate(items):
            alone, value = model(collate([item]))
            assert torch.allclose(alone[0, :3], logits[i, :3], atol=1e-5)
            assert torch.allclose(value[0], values[i], atol=1e-5)


def test_chunked_forward_matches_single_decisions_with_a_huge_menu() -> None:
    model = new_model(SMALL, 6)
    model.eval()
    huge = combat(50, 30, 9)
    extra = huge["candidates"][2]
    huge["candidates"] += [{**extra, "label": f"Choice {i}"} for i in range(330)]
    items = [encode(combat(60 - i, 40, 10 + i)) for i in range(5)] + [encode(huge)]
    items.insert(2, items.pop())  # mixed order: the huge menu sits in the middle
    with torch.no_grad():
        logits, values = forward_all(model, items, torch.device("cpu"))
        for i, item in enumerate(items):
            alone, value = model(collate([item]))
            n = item.action_tokens
            assert torch.allclose(alone[0, :n], logits[i, :n], atol=1e-5)
            assert torch.isinf(logits[i, n:]).all()
            assert torch.allclose(value[0], values[i], atol=1e-5)


def play(player: Player, count: int, seed: str = "S") -> EntityAnswer:
    answer = EntityAnswer(Core(player, seed))
    for n in range(count):
        f = frame(combat(70 - 5 * n, 40 - 5 * n, 8 + n, floor=3), n)
        choice = answer.choose(f)
        answer.facts.setdefault("in_fight", True)
        answer.acknowledge(receipt(f, choice, n))
    return answer


def test_play_is_reproducible_and_records_one_step_per_delivery() -> None:
    player = Player(new_model(SMALL, 2))
    first, second = play(player, 5), play(player, 5)
    assert len(first.steps) == 5
    assert [s.factors[0][1] for s in first.steps] == [s.factors[0][1] for s in second.steps]
    assert all(s.log_probability < 0 for s in first.steps)
    public = unpack(first.steps[0].factors[0][0])
    assert public == combat(70, 40, 8, floor=3)
    assert unpack(pack(public)) == public


def test_unacknowledged_or_wrong_receipt_is_refused() -> None:
    answer = EntityAnswer(Core(Player(new_model(SMALL, 3)), "S"))
    f = frame(combat(60, 40, 12), 0)
    choice = answer.choose(f)
    bad = {**receipt(f, choice, 0), "bound_action_id": "other"}
    with pytest.raises(ValueError):
        answer.acknowledge(bad)


def episode_from(answer: EntityAnswer, status: str, kind: str = "fight") -> dict[str, Any]:
    final = combat(50, 0, 0, floor=4)
    final["context"]["interaction"]["kind"] = "reward_claim"
    return {
        "kind": kind,
        "status": status,
        "steps": [
            {
                "factors": s.factors,
                "log_probability": s.log_probability,
                "value": s.value,
                "facts": s.facts,
            }
            for s in answer.steps
        ],
        "final_public": pack(final),
        "final_in_fight": False,
        "maximum_floor": 4,
    }


def test_rewards_credit_a_won_fight_and_shape_hp() -> None:
    answer = play(Player(new_model(SMALL, 4)), 3)
    won = episode_from(answer, "fight_won")
    rewards = episode_rewards(won, {"floor": 4, "hp": 50, "max_hp": 80, "in_fight": False})
    # Last step: floor +1 (0.01), elite won (0.03), HP potential change.
    hp_before = answer.steps[-1].facts["hp"] / 80
    assert math.isclose(rewards[-1], 0.01 + 0.03 + 0.1 * (50 / 80 - hp_before), abs_tol=1e-9)
    died = episode_from(answer, "died")
    assert episode_rewards(died, None)[-1] < 0  # losing the HP potential, no fight bonus
    targets = auxiliary_targets(died, None)
    assert targets[0] == ([0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0])
    targets = auxiliary_targets(won, {"floor": 4, "hp": 50, "max_hp": 80})
    assert targets[0][0][:2] == [1.0, 50 / 80]


def test_ppo_reproduces_behavior_probabilities_then_learns() -> None:
    model = new_model(SMALL, 5)
    player = Player(model)
    episodes = [
        episode_from(play(player, 4, seed=str(i)), "fight_won" if i % 2 else "died")
        for i in range(6)
    ]
    device = torch.device("cpu")
    settings = Settings(minibatch_steps=8, epochs=2)
    steps = prepare(episodes, value_function(model, device), settings)
    assert len(steps) == 24
    from spireshift.entity_ppo import evaluate

    with torch.no_grad():
        joint, _, values = evaluate(model, steps, device)
    old = torch.tensor([s.old_log_probability for s in steps])
    assert torch.allclose(joint, old, atol=1e-5)
    assert torch.allclose(values[:, 0], torch.tensor([s.behavior_value for s in steps]), atol=1e-5)
    before = model_identity(model)
    ema = new_model(SMALL, 5)
    ema.load_state_dict(model.state_dict())
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    work = fit(model, ema, optimizer, steps, settings, device, seed=1)
    assert work["updates"] > 0 and math.isfinite(work["mean_policy_loss"])
    assert model_identity(model) != before


def test_practice_filter_keeps_winnable_and_unmeasured_boss_starts() -> None:
    from spireshift.entity_training import filter_starts

    def start(seed: str, kind: str = "boss") -> dict[str, Any]:
        return {"seed": seed, "index": 7, "type": kind}

    found = [start("A"), start("B"), start("C"), start("D"), start("A", "elite")]
    rounds = [
        {"starts": [{"start": "A#7", "won": 0, "attempts": 64, "failed": 0}]},
        {
            "starts": [
                {"start": "B#7", "won": 20, "attempts": 64, "failed": 0},
                {"start": "C#7", "won": 63, "attempts": 64, "failed": 0},
            ]
        },
    ]
    measured = {"report_id": "r", "players": {"3": {"rounds": rounds}}}
    rule = {"player": "3", "minimum_win_rate": 0.05, "maximum_win_rate": 0.9}
    kept, record = filter_starts(found, measured, rule)
    assert [(s["seed"], s["type"]) for s in kept] == [("B", "boss"), ("D", "boss"), ("A", "elite")]
    assert record["boss_starts_dropped"] == {"hopeless": 1, "trivial": 1}
    assert record["boss_starts_kept"] == 2 and record["boss_starts_measured_kept"] == 1


def test_deck_numbers_read_public_state_only() -> None:
    from spireshift.entity_game import count_rest, deck_facts
    from spireshift.entity_training import deck_summary

    public = combat(55, 40, 9)
    deck = [{"rarity": "Basic", "is_upgraded": False, "type": "Attack"}] * 9
    deck += [{"rarity": "Rare", "is_upgraded": True, "type": "Power"}]
    public["context"]["reads"].append({"kind": "run_deck", "content": {"cards": deck}})
    facts = deck_facts(public)
    assert (facts["deck_size"], facts["upgraded"], facts["basic"]) == (10, 1, 9)
    tally: dict[str, int] = {}
    rest = {"candidates": [{"label": "Rest"}, {"label": "Smith"}]}
    count_rest(tally, rest, 0)
    count_rest(tally, rest, 1)
    count_rest(tally, {"candidates": [{"label": "Proceed to map"}]}, 0)
    assert tally == {"smith_offered": 2, "rest_over_smith": 1, "smith": 1}
    fight = {"type": "boss", "hp_start": 55, **facts}
    run = {"fights": [fight], "rest_sites": tally}
    summary = deck_summary([run])
    assert summary["smith_rate"] == 0.5 and summary["boss_deck_upgraded"] == 1


def test_fight_end_hp_reward_pays_hp_only_when_fights_end() -> None:
    def fact(hp: int, fight: bool, floor: int = 5) -> dict[str, Any]:
        return {"hp": hp, "max_hp": 100, "floor": floor, "in_fight": fight, "encounter": "elite"}

    # Rest at a campfire (+30 HP), then a won elite (60 -> 40), then the next room.
    facts = [fact(30, False), fact(60, True), fact(50, True), fact(40, False, 6)]
    episode = {"status": "capped", "steps": [{"facts": f} for f in facts]}
    after = {**fact(40, False, 6)}
    old = episode_rewards(episode, after)
    new = episode_rewards(episode, after, "fight_end")
    assert math.isclose(old[0], 0.1 * 0.3)  # v1 pays the rest at once
    assert new[0] == 0.0 and new[1] == 0.0  # v2 does not
    assert math.isclose(new[2], 0.01 + 0.03 + 0.1 * (0.4 - 0.6))
    # A death inside a fight loses the HP the fight started with.
    died = {"status": "died", "steps": [{"facts": f} for f in facts[:3]]}
    assert math.isclose(episode_rewards(died, None, "fight_end")[-1], -0.1 * 0.6)


def test_startup_gate_limits_simultaneous_starts(tmp_path: Any) -> None:
    import threading

    from spireshift import entity_game

    inside, peak, lock = [0], [0], threading.Lock()

    def start() -> None:
        with entity_game.startup_slot(tmp_path):
            with lock:
                inside[0] += 1
                peak[0] = max(peak[0], inside[0])
            import time

            time.sleep(0.05)
            with lock:
                inside[0] -= 1

    threads = [threading.Thread(target=start) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert 1 <= peak[0] <= entity_game.STARTUP_SLOTS


def test_two_level_credit_skips_card_plays_between_big_picture_choices() -> None:
    from spireshift.entity_ppo import two_level_advantages

    settings = Settings(credit="two_level", gamma=0.999, lam=0.98, run_lam=0.99)

    def credit(card_plays: int) -> tuple[list[float], list[bool]]:
        # Rest site, then a boss fight of ``card_plays`` decisions, then the reward screen.
        fighting = [False] + [True] * card_plays + [False]
        rewards = [0.0] + [0.0] * (card_plays - 1) + [0.15] + [0.0]
        values = [0.2] + [0.3] * card_plays + [0.25]
        return two_level_advantages(rewards, values, 0.1, fighting, settings), fighting

    short, _ = credit(3)
    long, fighting = credit(120)
    # The rest site's credit is the same however many card plays the fight took.
    assert math.isclose(short[0], long[0], abs_tol=1e-12)
    after = 0.0 + 0.999 * 0.1 - 0.25  # reward screen: nothing until the end, then 0.1
    expected = 0.15 + 0.999 * 0.25 - 0.2 + 0.999 * 0.99 * after
    assert math.isclose(long[0], expected, abs_tol=1e-12)
    assert math.isclose(long[-1], after, abs_tol=1e-12)
    # The fight's last card play is judged by the value after the fight, then fades inside.
    assert math.isclose(long[-2], 0.15 + 0.25 - 0.3, abs_tol=1e-12)
    assert math.isclose(long[-3], 0.0 + 0.3 - 0.3 + 0.98 * long[-2], abs_tol=1e-12)
    # A fight's chain stops at its first card play: nothing leaks into the rest site.
    no_fight_credit = credit(3)[0]
    assert math.isclose(no_fight_credit[0], short[0])
    assert fighting.count(False) == 2


def test_two_level_credit_ends_fight_chains_at_death_and_practice_bootstrap() -> None:
    from spireshift.entity_ppo import two_level_advantages

    settings = Settings(credit="two_level", lam=0.5, run_lam=0.5)
    # Map, a fight lost (death ends the run), nothing after it.
    adv = two_level_advantages(
        [0.0, 0.0, -0.05], [0.1, 0.1, 0.1], 0.0, [False, True, True], settings
    )
    assert math.isclose(adv[2], -0.05 - 0.1)
    assert math.isclose(adv[1], 0.0 + 0.1 - 0.1 + 0.5 * adv[2])
    assert math.isclose(adv[0], -0.05 + 0.999 * 0.0 - 0.1)
    # A practice fight that was won bootstraps from the value after it.
    adv = two_level_advantages([0.0, 0.04], [0.2, 0.2], 0.3, [True, True], settings)
    assert math.isclose(adv[1], 0.04 + 0.3 - 0.2)


def run_episode(player: Player, seed: str) -> dict[str, Any]:
    """A short full run: a map choice, a fight of three card plays, then a rest site."""
    answer = EntityAnswer(Core(player, seed))
    menus = [
        (False, combat(70, 40, 8)),
        (True, combat(70, 40, 8)),
        (True, combat(64, 20, 6)),
        (True, combat(60, 5, 4)),
        (False, combat(60, 0, 0, floor=4)),
    ]
    for n, (inside, public) in enumerate(menus):
        if not inside:
            public["context"]["interaction"]["kind"] = "map"
        f = frame(public, n)
        choice = answer.choose(f)
        answer.facts.setdefault("in_fight", inside)
        answer.acknowledge(receipt(f, choice, n))
    episode = episode_from(answer, "capped", kind="run")
    episode["final_in_fight"] = False
    return episode


def test_flat_credit_is_unchanged_and_two_level_balances_the_levels() -> None:
    from spireshift.entity_ppo import level_weights

    model = new_model(SMALL, 6)
    player = Player(model)
    episodes = [run_episode(player, str(i)) for i in range(6)]
    device = torch.device("cpu")
    flat = Settings(minibatch_steps=8)
    steps = prepare(episodes, value_function(model, device), flat)
    # Flat credit is the single GAE chain it always was.
    per = steps[:5]
    from spireshift.entity_policy import public_facts

    final = unpack(episodes[0]["final_public"])
    rewards = episode_rewards(episodes[0], {**public_facts(final), "in_fight": False})
    last = value_function(model, device)([encode(unpack(episodes[0]["final_public"]))])[0]
    following, advantage = last, 0.0
    for t in reversed(range(5)):
        delta = rewards[t] + 0.999 * following - per[t].behavior_value
        advantage = delta + 0.999 * 0.95 * advantage
        assert math.isclose(per[t].advantage, advantage, abs_tol=1e-6)
        following = per[t].behavior_value
    assert not any(s.big_picture for s in steps)

    two = Settings(minibatch_steps=8, credit="two_level", run_share=0.5)
    split = prepare(episodes, value_function(model, device), two)
    assert [s.big_picture for s in split[:5]] == [True, False, False, False, True]
    weights = level_weights(split[:5], two)
    assert weights is not None and math.isclose(sum(weights), 1.0)
    assert math.isclose(
        sum(w for w, s in zip(weights, split[:5], strict=True) if s.big_picture), 0.5
    )
    assert level_weights(split[1:4], two) == [1 / 3] * 3
    ema = new_model(SMALL, 6)
    ema.load_state_dict(model.state_dict())
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    work = fit(model, ema, optimizer, split, two, device, seed=1)
    assert work["credit"] == "two_level" and work["big_picture_steps"] == 12
    assert work["fight_steps"] == 18 and math.isfinite(work["mean_policy_loss"])
    assert work["big_picture_approximate_kl"] is not None


def test_main_v5_is_main_v4_with_two_level_credit() -> None:
    from spireshift.entity_training import PLANS

    v4, v5 = PLANS["main-v4"], PLANS["main-v5"]
    assert v5["continue_from"] == v4["continue_from"]
    assert v5["development_worlds"] == v4["development_worlds"]
    assert v5["final_worlds"] == v4["final_worlds"]
    prefixes = [p["train_prefix"] for p in PLANS.values()]
    assert len(set(prefixes)) == len(prefixes)
    differs = {k for k in {**v4["ppo"], **v5["ppo"]} if v4["ppo"].get(k) != v5["ppo"].get(k)}
    assert differs == {"credit", "run_lam", "run_share"}
    Settings(**v5["ppo"])


def test_campfire_choices_are_split_by_hp_band() -> None:
    from spireshift.entity_game import count_rest, hp_bucket
    from spireshift.entity_training import deck_summary

    assert [hp_bucket(h, 100) for h in (39, 40, 69, 70, 100)] == [
        "hp_under_40",
        "hp_40_to_69",
        "hp_40_to_69",
        "hp_70_up",
        "hp_70_up",
    ]

    def rest_site(hp: int) -> dict[str, Any]:
        return {
            "context": {"persistent": {"player": {"hp": hp, "max_hp": 80}}},
            "candidates": [{"label": "Rest"}, {"label": "Smith"}],
        }

    tally: dict[str, int] = {}
    count_rest(tally, rest_site(20), 1)  # 25%: Smith
    count_rest(tally, rest_site(20), 0)  # 25%: Rest
    count_rest(tally, rest_site(70), 1)  # 87%: Smith
    summary = deck_summary([{"fights": [], "rest_sites": tally}])
    assert summary["smith_offered"] == 3 and summary["smith_chosen"] == 2
    assert summary["campfire_by_hp"] == {
        "hp_under_40": {"offered": 2, "smith": 1, "rest": 1},
        "hp_40_to_69": {"offered": 0, "smith": 0, "rest": 0},
        "hp_70_up": {"offered": 1, "smith": 1, "rest": 0},
    }
