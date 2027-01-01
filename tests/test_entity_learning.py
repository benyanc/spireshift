"""Offline checks of the entity learner: encoding, play bookkeeping, credit and PPO."""

from __future__ import annotations

import dataclasses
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
    # main-v21: a fifth column, the enemy HP left (unknown here: no fight record); main-v27's
    # next elite/boss columns follow (unknown in a fight).
    assert targets[0] == ([0.0] * 7, [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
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


def shipped(answer: EntityAnswer, status: str) -> dict[str, Any]:
    episode = episode_from(answer, status)
    for record, step in zip(episode["steps"], answer.steps, strict=True):
        record["encoded"] = step.encoded
    return episode


def test_shipped_encodings_match_reencoding_and_a_wrong_one_is_caught() -> None:
    from spireshift.entity_ppo import ENCODING_CHECK_EVERY

    model = new_model(SMALL, 7)
    player = Player(model)
    answers = [play(player, 5, seed=str(i)) for i in range(4)]
    assert all(len(s.encoded) == len(s.factors) for a in answers for s in a.steps)
    settings = Settings(minibatch_steps=8)
    value_of = value_function(model, cpu())
    plain = prepare([episode_from(a, "died") for a in answers], value_of, settings)
    fast = prepare([shipped(a, "died") for a in answers], value_of, settings)
    for a, b in zip(plain, fast, strict=True):
        assert all(
            x.same(y) and i == j for (x, i), (y, j) in zip(a.factors, b.factors, strict=True)
        )
        assert (a.advantage, a.target) == (b.advantage, b.target)
    # Every shipped encoding equals re-encoding its recorded menu, not only the sampled ones.
    for answer in answers:
        for s in answer.steps:
            pairs = zip(s.factors, s.encoded, strict=True)
            assert all(encode(unpack(blob)).same(e) for (blob, _), e in pairs)
    wrong = shipped(answers[0], "died")
    wrong["steps"][0]["encoded"] = [answers[1].steps[-1].encoded[0]]  # a different menu
    with pytest.raises(ValueError, match="differs"):
        prepare([wrong], value_function(model, cpu()), settings)
    assert ENCODING_CHECK_EVERY >= 1


def cpu() -> Any:
    return torch.device("cpu")


def fitted(settings: Settings, stale: float = 0.0) -> tuple[Any, dict[str, Any]]:
    model = new_model(SMALL, 8)
    player = Player(model)
    episodes = [
        shipped(play(player, 4, seed=str(i)), "fight_won" if i % 2 else "died") for i in range(6)
    ]
    steps = prepare(episodes, value_function(model, cpu()), settings)
    for s in steps:
        s.old_log_probability -= stale  # as if an older player had chosen these answers
    ema = new_model(SMALL, 8)
    ema.load_state_dict(model.state_dict())
    # Plain SGD: Adam would magnify float rounding in near-zero gradients.
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    return model, fit(model, ema, optimizer, steps, settings, cpu(), seed=3)


def test_decoupled_ppo_equals_ppo_without_lag_and_caps_stale_weights() -> None:
    plain_model, plain = fitted(Settings(minibatch_steps=8))
    same_model, same = fitted(Settings(minibatch_steps=8, decoupled=True))
    assert plain["updates"] == same["updates"]
    for a, b in zip(plain_model.parameters(), same_model.parameters(), strict=True):
        assert torch.allclose(a, b, atol=1e-5)
    assert abs(same["staleness"]["behavior_to_proximal_kl"]) < 1e-5
    assert same["staleness"]["weight_capped_fraction"] == 0.0
    # Answers made much likelier since they were played get the capped weight.
    _, lagged = fitted(Settings(minibatch_steps=8, decoupled=True, stale_weight_cap=2.0), stale=1.0)
    assert lagged["staleness"]["weight_capped_fraction"] == 1.0
    assert math.isclose(lagged["staleness"]["weight_mean"], 2.0)
    assert lagged["updates"] > 0 and math.isfinite(lagged["mean_policy_loss"])


def test_main_v6_is_main_v5_with_overlapped_rounds() -> None:
    from spireshift.entity_training import PLANS

    v5, v6 = PLANS["main-v5"], PLANS["main-v6"]
    assert {k for k in {**v5, **v6} if v5.get(k) != v6.get(k)} == {
        "area",
        "train_prefix",
        "overlap",
        "ppo",
        "cycle_guard",
        "continue_from",
    }
    assert {k: v for k, v in v6["ppo"].items() if v5["ppo"].get(k) != v} == {
        "decoupled": True,
        "stale_weight_cap": 2.0,
    }
    assert v6["continue_from"] == {
        "area": v5["area"],
        "round": "latest",
        "inherit_schedule": True,
    }
    prefixes = [p["train_prefix"] for p in PLANS.values()]
    assert len(set(prefixes)) == len(prefixes)
    from spireshift.entity_training import TRACE_PREFIX

    assert TRACE_PREFIX not in prefixes
    Settings(**v6["ppo"])


def fake_trainer(tmp_path: Any, monkeypatch: Any, rounds: int, overlap: bool, **extra: Any) -> Any:
    """A Trainer whose games are played by the offline test player in threads."""
    from concurrent.futures import ThreadPoolExecutor

    from spireshift import entity_game, entity_training
    from spireshift.entity_model import EntityPolicy

    plan = {
        **entity_training.PLANS["control"],
        "area": "area",
        "rounds": rounds,
        "runs_per_round": 3,
        "fight_starts": {},
        "fight_attempts": {},
        "development_every": 1000,
        "model": {"width": 32, "layers": 2, "heads": 4, "feedforward": 64},
        "ppo": {"minibatch_steps": 8, "decoupled": overlap},
        "overlap": overlap,
        **extra,
    }
    monkeypatch.setitem(entity_training.PLANS, "fake", plan)

    def game(job: dict[str, Any]) -> dict[str, Any]:
        saved = torch.load(job["model_path"], weights_only=False)
        module = EntityPolicy(ModelConfig(**saved["config"]))
        module.load_state_dict(saved["weights"])
        answer = play(Player(module), 3, seed=job["stream"])
        played = shipped(answer, "died")
        return {
            **played,
            "tag": job["tag"],
            "seed": job["seed"],
            "model_id": saved["model_id"],
            "fights": [],
            "rest_sites": {},
            "decisions": len(answer.steps),
            "completed_acts": 0,
            "seconds": 0.1,
            "timing": {},
            "prefix_decisions": 0,
        }

    monkeypatch.setattr(entity_game, "episode", game)
    trainer = entity_training.Trainer(tmp_path, "fake")
    monkeypatch.setattr(trainer, "guards", lambda: (None, None, None))
    monkeypatch.setattr(trainer, "check_guards", lambda *a: None)
    monkeypatch.setattr(trainer, "starts", lambda: [])
    monkeypatch.setattr(trainer, "pool", lambda: ThreadPoolExecutor(2))
    trainer.source_path = tmp_path / "unused"
    return trainer


def test_overlapped_rounds_play_exactly_one_update_behind(tmp_path: Any, monkeypatch: Any) -> None:
    import json

    trainer = fake_trainer(tmp_path, monkeypatch, rounds=4, overlap=True)
    starts: list[str] = []
    from spireshift.entity_ppo import fit as real_fit

    def recording_fit(model: Any, *args: Any, **kwargs: Any) -> dict[str, Any]:
        starts.append(model_identity(model))
        return real_fit(model, *args, **kwargs)

    monkeypatch.setattr("spireshift.entity_training.fit", recording_fit)
    progress = trainer.train()
    played = [r["play_model_id"] for r in progress["rounds"]]
    assert len(played) == 4 and len(starts) == 4
    assert played[0] == played[1] == starts[0]  # round 2 starts before round 1's update
    for r in range(2, 4):  # round r+1 plays the weights round r-1's update started from
        assert played[r] == starts[r - 1]
    assert all(r["overlapped"] and "staleness" in r["fit"] for r in progress["rounds"])
    saved = json.loads((tmp_path / "area/progress.json").read_text())
    assert "round_in_progress" not in saved and "round_ahead" not in saved
    assert saved["next_world"] == 1 + 4 * 3


def test_interrupted_overlap_retires_both_rounds(tmp_path: Any, monkeypatch: Any) -> None:
    import json

    trainer = fake_trainer(tmp_path, monkeypatch, rounds=3, overlap=True)
    from spireshift.entity_ppo import fit as real_fit

    calls = [0]

    def failing_fit(*args: Any, **kwargs: Any) -> dict[str, Any]:
        calls[0] += 1
        if calls[0] == 2:
            raise KeyboardInterrupt
        return real_fit(*args, **kwargs)

    monkeypatch.setattr("spireshift.entity_training.fit", failing_fit)
    with pytest.raises(KeyboardInterrupt):
        trainer.train()
    saved = json.loads((tmp_path / "area/progress.json").read_text())
    assert saved["round_in_progress"]["round"] == 2 and saved["round_ahead"]["round"] == 3
    monkeypatch.setattr("spireshift.entity_training.fit", real_fit)
    trainer = fake_trainer(tmp_path, monkeypatch, rounds=3, overlap=True)
    progress = trainer.train()
    assert [x["round"] for x in progress["interrupted_rounds"]] == [2, 3]
    assert [r["round"] for r in progress["rounds"]] == [1, 2, 3]
    assert progress["next_world"] == 1 + 5 * 3  # interrupted worlds are never played again
    tags = sorted(p.name for p in (tmp_path / "area/weights").iterdir())
    assert "play-r0003.pt" in tags


def test_rounds_without_overlap_still_play_the_latest_weights(
    tmp_path: Any, monkeypatch: Any
) -> None:
    trainer = fake_trainer(tmp_path, monkeypatch, rounds=3, overlap=False)
    starts: list[str] = []
    from spireshift.entity_ppo import fit as real_fit

    def recording_fit(model: Any, *args: Any, **kwargs: Any) -> dict[str, Any]:
        starts.append(model_identity(model))
        return real_fit(model, *args, **kwargs)

    monkeypatch.setattr("spireshift.entity_training.fit", recording_fit)
    progress = trainer.train()
    assert [r["play_model_id"] for r in progress["rounds"]] == starts
    assert not any(r["overlapped"] or "staleness" in r["fit"] for r in progress["rounds"])


def test_trace_explains_menus_that_come_back_changed() -> None:
    import base64

    from spireshift.core.manifest import manifest_identifier
    from spireshift.entity_game import Tracer, changed_paths
    from spireshift.entity_training import trace_summary

    def rest_site(flag: bool) -> dict[str, Any]:
        return {
            "context": {
                "interaction": {"kind": "rest_site", "content": {"surface": {"opened": flag}}},
                "persistent": {"run": {"floor": 6}, "player": {"hp": 50, "max_hp": 80}},
            },
            "candidates": [
                {"verb": "choose", "label": "Rest"},
                {"verb": "choose", "label": "Smith"},
            ],
        }

    tracer = Tracer()
    for public, index in ((rest_site(False), 1), (rest_site(True), 1), (rest_site(True), 0)):
        choice = {
            "public_input_id": manifest_identifier(public),
            "effective_input_id": manifest_identifier(public),
            "withheld_effect_free_actions": 0,
            "action_index": index,
        }
        tracer.add(public, choice, False)
        tracer.delivered("native")
    rows = tracer.rows
    assert "changed_since_last_visit" not in rows[0]
    assert rows[1]["changed_since_last_visit"] == ["/context/interaction/content/surface/opened"]
    assert "changed_since_last_visit" not in rows[2]  # identical input: provable round trip
    assert unpack(base64.b64decode(rows[0]["public"])) == rest_site(False)
    summary = trace_summary([{"seed": "S", "status": "died", "trace": rows}])
    game = summary["per_game"][0]
    assert game["rest_site_menus"] == 3 and game["distinct_rest_site_inputs"] == 2
    assert game["rest_site_choices"] == {"Smith": 2, "Rest": 1}
    assert summary["changed_paths_on_return"] == {
        "rest_site: /context/interaction/content/surface/opened": 1
    }
    assert changed_paths({"a": [1, 2]}, {"a": [1, 2, 3]}) == ["/a"]


def test_only_main_v6_to_v9_declare_cycle_guard_v3() -> None:
    from spireshift.entity_training import PLANS

    later = {
        "main-v6",
        "main-v7",
        "main-v8",
        "main-v9",
        "control-v9",
        "control-v9b",
        "main-v10",
        "control-v10",
        "main-v11",
        "control-v11",
        "main-v12",
        "control-v12",
        "main-v13",
        "control-v13",
        "main-v14",
        "control-v14",
        "main-v15",
        "control-v15",
        "main-v16",
        "control-v16",
        "main-v17",
        "control-v17",
        "main-v18",
        "control-v18",
        "main-v19",
        "control-v19",
        "main-v20",
        "control-v20",
        "main-v21",
        "control-v21",
        "control-journal-v1",
        "main-v22",
        "control-v22",
        "main-v23",
        "control-v23",
        "control-v23s",
        "main-v24",
        "control-v24",
        "main-v25",
        "control-v25",
        "main-v26",
        "control-v26",
        "main-v27",
        "control-v27",
        "main-v28",
        "control-v28",
        "main-v29",
        "control-v29",
        "main-v30",
        "control-v30",
        "main-v31",
        "control-v31",
        "main-v32",
        "control-v32",
        "main-v33",
        "main-v34",
        "main-v35",
        "control-v33",
        "control-v34",
        "control-v35",
        "main-v36",
        "control-v36",
        "main-v37",
        "control-v37",
        "main-v38",
        "control-v38",
        "main-v39",
        "control-v39",
        "main-v40",
        "control-v40",
    }
    assert all(PLANS[n]["cycle_guard"] == "v3" for n in later)
    assert all(p.get("cycle_guard", "v2") == "v2" for n, p in PLANS.items() if n not in later)


def test_main_v7_is_main_v6_with_projection_v4_host_v61_and_game_build_v62() -> None:
    from spireshift.entity_training import GAME_BUILD_V62, HOST_V61, PLANS, PROJECTION_V4

    v6, v7 = PLANS["main-v6"], PLANS["main-v7"]
    assert v7["projection"] == PROJECTION_V4
    assert v7["host"] == HOST_V61
    assert v7["game_build"] == GAME_BUILD_V62
    for key in ("projection", "host", "game_build"):
        assert all(
            key not in p
            for n, p in PLANS.items()
            if n
            not in (
                "main-v7",
                "main-v8",
                "main-v9",
                "control-v9",
                "control-v9b",
                "main-v10",
                "control-v10",
                "main-v11",
                "control-v11",
                "main-v12",
                "control-v12",
                "main-v13",
                "control-v13",
                "main-v14",
                "control-v14",
                "main-v15",
                "control-v15",
                "main-v16",
                "control-v16",
                "main-v17",
                "control-v17",
                "main-v18",
                "control-v18",
                "main-v19",
                "control-v19",
                "main-v20",
                "control-v20",
                "main-v21",
                "control-v21",
                "control-journal-v1",
                "main-v22",
                "control-v22",
                "main-v23",
                "control-v23",
                "control-v23s",
                "main-v24",
                "control-v24",
                "main-v25",
                "control-v25",
                "main-v26",
                "control-v26",
                "main-v27",
                "control-v27",
                "main-v28",
                "control-v28",
                "main-v29",
                "control-v29",
                "main-v30",
                "control-v30",
                "main-v31",
                "control-v31",
                "main-v32",
                "control-v32",
                "main-v33",
                "main-v34",
                "main-v35",
                "control-v33",
                "control-v34",
                "control-v35",
                "main-v36",
                "control-v36",
                "main-v37",
                "control-v37",
                "main-v38",
                "control-v38",
                "main-v39",
                "control-v39",
                "main-v40",
                "control-v40",
            )
        )
    assert v7["continue_from"] == {**v6["continue_from"], "area": v6["area"]}
    different = {k for k in set(v6) | set(v7) if v6.get(k) != v7.get(k)}
    assert different == {
        "area",
        "train_prefix",
        "continue_from",
        "projection",
        "host",
        "game_build",
    }
    prefixes = [p["train_prefix"] for p in PLANS.values()]
    assert len(prefixes) == len(set(prefixes))


def test_smith_outcome_counts_upgrades_and_cancels() -> None:
    from spireshift.entity_game import count_upgrade
    from spireshift.entity_training import deck_summary

    grid = {"candidates": [{"verb": "cancel"}, {"verb": "select"}, {"verb": "confirm"}]}
    tally: dict[str, int] = {}
    assert count_upgrade(tally, grid, 1) is True  # still choosing
    assert count_upgrade(tally, grid, 2) is False
    assert count_upgrade(tally, grid, 0) is False
    assert count_upgrade(tally, grid, 0) is False
    summary = deck_summary([{"fights": [], "rest_sites": tally}])
    assert (summary["smith_upgraded"], summary["smith_cancelled"]) == (1, 2)


def test_a_continued_run_inherits_the_schedule_where_the_copy_was_taken(
    tmp_path: Any, monkeypatch: Any
) -> None:
    import json

    trainer = fake_trainer(tmp_path, monkeypatch, rounds=2, overlap=False)
    trainer.train()
    source = tmp_path / "area/progress.json"
    earlier = json.loads(source.read_text())
    earlier["schedule"].update(learning_rate=5e-5, runs_per_round=4, best_floor=3.5)
    earlier["rounds"][-1]["learning_rate"] = 5e-5
    source.write_text(json.dumps(earlier))
    origin = {"area": "area", "round": 2, "inherit_schedule": True}
    trainer = fake_trainer(
        tmp_path, monkeypatch, rounds=1, overlap=True, area="copy", continue_from=origin
    )
    progress = trainer.train()
    assert progress["schedule"]["learning_rate"] == 5e-5
    assert progress["schedule"]["changes"][0]["inherited_from"] == "area"
    assert progress["rounds"][0]["worlds"] == [1, 4]  # the inherited games per round
    assert progress["rounds"][0]["learning_rate"] == 5e-5
    assert progress["continued_from"]["round"] == 2
    # "latest" takes the round the earlier run stopped after, and records it.
    latest = {**origin, "round": "latest"}
    trainer = fake_trainer(
        tmp_path, monkeypatch, rounds=1, overlap=True, area="copy3", continue_from=latest
    )
    assert trainer.train()["continued_from"]["round"] == 2
    # A copy declared at a round the earlier run has moved past is refused.
    later = {**origin, "round": 1}
    trainer = fake_trainer(
        tmp_path, monkeypatch, rounds=1, overlap=True, area="copy2", continue_from=later
    )
    with pytest.raises(ValueError, match="not at the declared round"):
        trainer.train()


def test_memory_logging_records_each_round_and_leaves_training_unchanged(
    tmp_path: Any, monkeypatch: Any
) -> None:
    from spireshift import entity_training, memory_watch

    # Two runs are compared bit for bit, which the Mac GPU does not promise: learn on the CPU.
    monkeypatch.setattr(entity_training, "pick_device", lambda: torch.device("cpu"))
    trainer = fake_trainer(tmp_path / "watched", monkeypatch, rounds=3, overlap=True)
    watched = trainer.train()
    for entry in watched["rounds"]:
        detail = entry["memory_detail"]
        assert set(detail["learner_at"]) == {"results_received", "prepared", "fitted"}
        assert detail["samples"] >= 1 and detail["failed_samples"] == 0
        assert detail["learner_peak"] > 0
        assert detail["learner_footprint_peak_phase"] in {
            "waiting_for_games",
            "preparing",
            "learning",
            "recording",
        }
        holds = detail["learner_holds"]
        assert holds["episodes"] == 3 and holds["prepared_steps"] > 0
        assert {"model", "ema", "optimizer", "allocator", "python_containers"} <= set(holds)

    class Silent:
        def start(self) -> Any:
            return self

        def mark(self, point: str, released: float | None = None) -> None:
            pass

        def report(self, holdings: Any = None) -> dict[str, Any]:
            return {}

        def stop(self) -> None:
            pass

    monkeypatch.setattr(entity_training, "MemoryWatch", Silent)
    trainer = fake_trainer(tmp_path / "silent", monkeypatch, rounds=3, overlap=True)
    silent = trainer.train()
    assert [r["play_model_id"] for r in silent["rounds"]] == [
        r["play_model_id"] for r in watched["rounds"]
    ]
    a = torch.load(tmp_path / "watched/area/trainer-state.pt", weights_only=False)["model"]
    b = torch.load(tmp_path / "silent/area/trainer-state.pt", weights_only=False)["model"]
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert memory_watch.tensor_bytes([torch.zeros(3, 4), "not a tensor"]) == 48
    import os

    import psutil

    resident = psutil.Process().memory_info().rss
    assert memory_watch.footprint(os.getpid(), resident) > 0
    assert memory_watch.footprint(-1, 123) == 123  # unreadable: falls back to resident


def test_memory_watch_groups_started_processes_by_name() -> None:
    import subprocess
    import sys

    from spireshift.memory_watch import MemoryWatch

    watch = MemoryWatch(every=0.05)
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        watch.start()
        watch.mark("started")
        import time

        time.sleep(0.3)
        watch.stop()  # no background samples between the two reports below
        report = watch.report()
        again = watch.report()  # a new window starts after each report
    finally:
        watch.stop()
        child.kill()
        child.wait()
    assert report["samples"] >= 2
    assert report["learner_at"] == {"started": report["learner_at"]["started"]}
    groups = report["at_together_peak"]["processes"]
    assert sum(g["count"] for g in groups.values()) >= 1
    # Footprint leaves out shared pages that resident memory counts, so on macOS it can be
    # smaller than resident: compare footprints with footprints only.
    assert report["together_peak"] >= report["learner_footprint_peak"] > 0
    assert report["learner_peak"] > 0
    assert report["swap_peak"] >= 0 and report["system_available_least"] > 0
    assert report["learner_footprint_peak"] > 0 and report["system_total"] > 0
    assert all(g["footprint"] > 0 and g["resident"] > 0 for g in groups.values())
    assert again["learner_at"] == {} and again["samples"] == 1


def test_a_round_stopped_by_failed_games_keeps_their_errors_and_memory(
    tmp_path: Any, monkeypatch: Any
) -> None:
    import json

    from spireshift import entity_game

    trainer = fake_trainer(tmp_path, monkeypatch, rounds=2, overlap=True)

    def broken(job: dict[str, Any]) -> dict[str, Any]:
        return {"status": "failed", "tag": job["tag"], "stream": job["stream"], "error": "boom"}

    monkeypatch.setattr(entity_game, "episode", broken)
    with pytest.raises(ValueError, match="episodes failed; preserved, stop"):
        trainer.train()
    saved = json.loads((tmp_path / "area/progress.json").read_text())
    stopped = saved["round_in_progress"]
    assert stopped["round"] == 1 and stopped["failure_errors"] == {"boom": 3}
    assert stopped["memory_detail"]["samples"] >= 1


def test_the_learner_waits_for_the_gpu_every_few_updates(monkeypatch: Any) -> None:
    from spireshift import entity_ppo

    calls: list[int] = []
    monkeypatch.setattr(entity_ppo, "drain", lambda device, peak: calls.append(1))
    _, work = fitted(Settings(minibatch_steps=8, drain_every=2))
    assert work["updates"] >= 2 and len(calls) == work["updates"] // 2
    assert "gpu_memory_peak" not in work  # recorded only on the Mac GPU
    seen: dict[str, float] = {}
    entity_ppo.drain(torch.device("cpu"), seen)  # nothing to wait for on the CPU
    assert seen == {}


def test_printed_lines_lead_with_floor_and_clears() -> None:
    from spireshift.entity_training import round_line, test_banner, test_line

    runs: dict[str, Any] = {"games": 384, "failed": 1, "capped": 0, "wins": 2}
    runs |= {"act1_clears": 200, "act2_clears": 20, "mean_floor": 21.5, "deck": {}}
    entry: dict[str, Any] = {"round": 7, "runs": runs, "round_interval_seconds": 900.0}
    entry |= {"fit": {}, "failed": [{"tag": "x"}], "memory_detail": {"samples": 3}}
    line = round_line(entry)
    assert list(line)[:11] == [
        "round",
        "finished",
        "next_round_about",
        "mean_floor",
        "act1_clears",
        "act2_clears",
        "wins",
        "failed",
        "games",
        "minutes",
        "runs",
    ]
    assert line["mean_floor"] == 21.5 and line["minutes"] == 15.0
    assert "memory_detail" not in line and line["failed"] == 1
    test = test_line({**runs, "round": 10, "games_detail": [1, 2], "model_id": "m"})
    assert list(test)[:3] == ["test_round", "finished", "mean_floor"]
    assert "games_detail" not in test["development"]
    banner = test_banner({**runs, "round": 10})
    assert banner.startswith("=== TEST round 10 (384 fixed games): mean floor 21.5 |")


def test_packed_encodings_rebuild_byte_for_byte_in_a_third_of_the_space() -> None:
    import dataclasses
    import pickle

    from spireshift.entity_encoder import ENCODED_ARRAYS, Packed, pack_encoded

    answers = [play(Player(new_model(SMALL, 7)), 5, seed=str(i)) for i in range(3)]
    encodings = [e for a in answers for s in a.steps for e in s.encoded]
    raw = packed = 0
    for e in encodings:
        p = pack_encoded(e)
        assert p.raw is None and pack_encoded(p) is p and p.same(e)
        back = p.encoded()
        for name in ENCODED_ARRAYS:
            mine, theirs = getattr(back, name), getattr(e, name)
            assert mine.dtype == theirs.dtype and mine.tobytes() == theirs.tobytes()
        raw, packed = raw + len(pickle.dumps(e)), packed + len(pickle.dumps(p))
    assert packed < 0.6 * raw
    # An encoding outside the compact layout is kept whole, never altered.
    e = encodings[0]
    shuffled = dataclasses.replace(e, token_index=e.token_index[::-1].copy())
    kept = pack_encoded(shuffled)
    assert isinstance(kept, Packed) and kept.raw is shuffled


def test_learning_from_packed_encodings_gives_identical_weights() -> None:
    import copy

    from spireshift.entity_encoder import Packed

    settings = Settings(minibatch_steps=8)
    model = new_model(SMALL, 8)
    episodes = [
        shipped(play(Player(model), 4, seed=str(i)), "fight_won" if i % 2 else "died")
        for i in range(6)
    ]
    packed = prepare(episodes, value_function(model, cpu()), settings)
    assert all(p.raw is None for s in packed for p, _ in s.factors)
    whole = copy.deepcopy(packed)
    for s in whole:
        s.factors = [(Packed(p.encoded()), a) for p, a in s.factors]
    results = []
    for steps in (packed, whole):
        learner = new_model(SMALL, 8)
        ema = new_model(SMALL, 8)
        optimizer = torch.optim.AdamW(learner.parameters(), lr=1e-3)
        work = fit(learner, ema, optimizer, steps, settings, cpu(), seed=3)
        results.append((learner, work))
    (a, wa), (b, wb) = results
    assert wa["updates"] == wb["updates"] > 0
    assert all(torch.equal(x, y) for x, y in zip(a.parameters(), b.parameters(), strict=True))


@pytest.mark.parametrize(
    "settings",
    [
        Settings(minibatch_steps=16),
        Settings(minibatch_steps=16, credit="two_level", decoupled=True),
    ],
)
def test_learning_in_pieces_gives_the_same_weights(settings: Settings) -> None:
    from spireshift.entity_model import PASS_BUDGET
    from spireshift.entity_ppo import minibatch, pieces, step_length

    model = new_model(SMALL, 8)
    episodes = [
        shipped(play(Player(model), 5, seed=str(i)), "fight_won" if i % 2 else "died")
        for i in range(6)
    ]
    steps = prepare(episodes, value_function(model, cpu()), settings)
    for budget in (1, PASS_BUDGET // 64, 10**12):
        cut = pieces(steps, budget)
        assert sorted(i for piece in cut for i in piece) == list(range(len(steps)))
    assert len(pieces(steps, budget=1)) == len(steps)  # one step per piece
    assert pieces(steps, budget=10**12) == [
        sorted(range(len(steps)), key=lambda i: step_length(steps[i]))
    ]
    scale = {True: (0.0, 1.0), False: (0.0, 1.0)}
    split = minibatch(steps[:16], Settings(minibatch_steps=16), scale, False, budget=1)
    assert sorted(int(p[0]) for p, _ in split.pieces) == list(range(16))
    # One update over every step with a frozen optimizer: the summed gradient of the
    # pieces must equal the whole minibatch's gradient. (Adam then turns rounding-sized
    # differences in near-zero gradients into small weight differences, as any change
    # of float order would.)
    whole = dataclasses.replace(settings, minibatch_steps=len(steps), epochs=1)
    results = []
    for budget in (10**12, 1):
        learner = new_model(SMALL, 8)
        ema = new_model(SMALL, 8)
        optimizer = torch.optim.SGD(learner.parameters(), lr=0.0)
        work = fit(learner, ema, optimizer, steps, whole, cpu(), seed=3, piece_budget=budget)
        grads = [p.grad.clone() for p in learner.parameters() if p.grad is not None]
        results.append((grads, work))
    (ga, wa), (gb, wb) = results
    assert wa["updates"] == wb["updates"] == 1 and len(ga) == len(gb) > 0
    for x, y in zip(ga, gb, strict=True):
        assert torch.allclose(x, y, rtol=1e-4, atol=1e-7)
    for key in ("mean_policy_loss", "mean_value_loss", "mean_auxiliary_loss", "approximate_kl"):
        assert wa[key] == pytest.approx(wb[key], rel=1e-5, abs=1e-6)


def test_a_continued_run_stopped_in_its_first_round_resumes_from_its_start(
    tmp_path: Any, monkeypatch: Any
) -> None:
    import json

    trainer = fake_trainer(tmp_path, monkeypatch, rounds=1, overlap=False)
    trainer.train()
    origin = {"area": "area", "round": 1}
    from spireshift.entity_ppo import fit as real_fit

    def stopped(*args: Any, **kwargs: Any) -> dict[str, Any]:
        raise KeyboardInterrupt  # Ctrl+C before round 1's update: no trainer state yet

    monkeypatch.setattr("spireshift.entity_training.fit", stopped)
    trainer = fake_trainer(
        tmp_path, monkeypatch, rounds=1, overlap=False, area="copy", continue_from=origin
    )
    with pytest.raises(KeyboardInterrupt):
        trainer.train()
    assert not (tmp_path / "copy/trainer-state.pt").exists()
    monkeypatch.setattr("spireshift.entity_training.fit", real_fit)
    trainer = fake_trainer(
        tmp_path, monkeypatch, rounds=1, overlap=False, area="copy", continue_from=origin
    )
    progress = trainer.train()
    assert [x["round"] for x in progress["interrupted_rounds"]] == [1]
    assert progress["rounds"][0]["worlds"] == [4, 6]  # the stopped round's worlds stay used
    assert progress["rounds"][0]["play_model_id"] == progress["continued_from"]["model_id"]
    # A start state that is not the recorded one is refused.
    record = tmp_path / "copy/progress.json"
    saved = json.loads(record.read_text())
    saved["rounds"], saved["continued_from"]["model_id"] = [], "other"
    record.write_text(json.dumps(saved))
    (tmp_path / "copy/trainer-state.pt").unlink()
    with pytest.raises(ValueError, match="not the one this run started from"):
        fake_trainer(
            tmp_path, monkeypatch, rounds=1, overlap=False, area="copy", continue_from=origin
        ).train()
