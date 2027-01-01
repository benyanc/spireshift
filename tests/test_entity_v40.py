"""main-v40 (docs/entity-learning-v40.md): the same lessons in less time."""

from __future__ import annotations

import copy
import pickle
import random
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from spireshift import entity_sources, entity_tuning  # noqa: E402
from spireshift.engine_neural import INPUT_SCHEMA, validate_public_input  # noqa: E402
from spireshift.entity_choice_fast import SPEEDUPS_V3, SPEEDUPS_V4  # noqa: E402
from spireshift.entity_encoder import FACT_ROWS, Packed, pack_encoded, side_by_side  # noqa: E402
from spireshift.entity_encoder_v2 import encode_v3  # noqa: E402
from spireshift.entity_model import EntityPolicy, ModelConfig, collate  # noqa: E402
from spireshift.entity_policy import Player  # noqa: E402
from spireshift.entity_ppo import Settings  # noqa: E402
from spireshift.entity_reading_fast import (  # noqa: E402
    QuickPlayer,
    collate_one,
    encode_v3_fast,
    plainly_valid,
    same_reading,
    validate_fast,
)
from spireshift.entity_sources import PAIR_COUNTS, pairs_due, select_sources  # noqa: E402
from spireshift.entity_speed_check import compare, paired  # noqa: E402
from spireshift.entity_training import PLANS, tidy, v40_problems  # noqa: E402


def card(slot: int, name: str, damage: float) -> Any:
    return {
        "entity_id": {"public_slot": slot},
        "definition_id": name,
        "title": name.title(),
        "description": f"Deal {damage} damage. Lose 150 HP.",
        "cost": "X" if slot == 3 else 1,
        "upgraded": slot % 2 == 0,
        "enchantment": None,
        "properties": {
            "public_card_views": {
                "interaction:/surface/cards/*": {"stats": {"damage": damage, "on_0_hit": 6}},
                "read:surface_card:": {"stats": {"damage": damage, "on_0_hit": 6}},
                "read:deck": {"stats": {"damage": damage + 1}},
            }
        },
    }


def screen(seed: int = 0) -> dict[str, Any]:
    """A made-up screen with every shape the encoder treats in its own way."""
    rng = random.Random(seed)
    hand = [
        card(i, rng.choice(["strike", "bash"]), rng.choice([6, 9.5, 0.0, -0.0])) for i in range(5)
    ]
    enemy: dict[str, Any] = {
        "entity_id": {"public_slot": 20},
        "hp": rng.randrange(400),
        "statuses": [{"kind": "buff", "name": "Strength", "amount": rng.randrange(9)}],
        "intents": [{"kind": "attack", "damage": 7, "hits": 2}, {"kind": "buff", "damage": None}],
    }
    nodes = [
        {
            "entity_id": {"public_slot": 30 + i},
            "row": 1,
            "col": i,
            "children": [{"row": 1, "col": 0}],
        }
        for i in range(2)
    ]
    many = {f"fact_{i}": i for i in range(120)}  # more than one token holds
    return {
        "schema_version": INPUT_SCHEMA,
        "context": {
            "interaction": {
                "kind": "combat_turn",
                "referents": ["left out"],
                "position": {"row": 1, "col": 1},
                "content": {"context": {"kind": "combat", "hand": hand, "enemies": [enemy]}},
                "map": {"nodes": nodes, "next": [{"row": 1, "col": 0}, {"row": 9, "col": 9}]},
                "many": many,
            },
            "persistent": {
                "player": {"player_entity_id": {"public_slot": 9}, "hp": 50, "gold": "123"},
                "deck": hand,
                "empty": [],
                "tags": ["a", "Gain 5 Block", 4, True, None],
            },
            "reads": [{"content": {"kind": "pile", "cards": hand[:2]}}, {"kind": "empty"}],
        },
        "candidates": [
            {
                "verb": "play",
                "label": f"Play {c['title']}",
                "subject": {"role": "card", "public_slot": i, **c},
                "arguments": [{"role": "target", "entity": {**enemy, "powers": hand[:1]}}],
                "history": [1, 2],
                "preview": {"hit": 6, "kills": False},
            }
            for i, c in enumerate(hand)
        ]
        + [{"verb": "end_turn", "label": "End turn", "subject": None}],
    }


def test_main_v40_is_main_v39_without_what_buys_nothing() -> None:
    lent = {"lent_starts", "lent_decks", "lent_tries", "lent_pool"}
    for name in ("main", "control"):
        old, new = PLANS[f"{name}-v39"], PLANS[f"{name}-v40"]
        changed = {k for k in {*old, *new} if old.get(k) != new.get(k)}
        assert changed - {"control_run", "lent_from", "rounds"} == lent | {
            "area",
            "train_prefix",
            "continue_from",
            "speedups",
            "pairs_every",
            "ppo",
        }
        assert not any(k.startswith("lent_") for k in new)
        taught = {k for k in new["ppo"] if old["ppo"].get(k) != new["ppo"][k]}
        assert taught == {"critic_patience", "drain_every"}
    assert PLANS["main-v40"]["pairs_every"] == 5
    assert not PLANS["main-v40"]["ppo"]["pairs_teach"]  # a run that learns from pairs needs them
    prefixes = [p["train_prefix"] for p in PLANS.values()]
    assert len(prefixes) == len(set(prefixes))


def test_pairs_are_picked_only_for_the_rounds_due() -> None:
    plan = PLANS["main-v40"]
    assert [r for r in range(1, 12) if pairs_due(plan, r)] == [5, 10]
    assert all(pairs_due(PLANS["main-v39"], r) for r in range(1, 12))
    off = select_sources([], plan, random.Random(1), 1)
    due = select_sources([], plan, random.Random(1), 4)
    assert off["branches"] == [] and not any(
        k[:5] != "boss:" for k in off["shortfall"] if ":" not in k
    )
    assert len(due["shortfall"]) > len(off["shortfall"])


def test_every_kind_of_pair_is_set_aside() -> None:
    named = {k for k in PLANS["main-v39"] if k.endswith("_pairs") or k == "branch_points"}
    counts = {k for k in named if isinstance(PLANS["main-v39"][k], dict | int)}
    counts -= {k for k in counts if isinstance(PLANS["main-v39"][k], bool)}
    assert counts <= PAIR_COUNTS


def test_the_pairs_rounds_are_live() -> None:
    plan = PLANS["main-v40"]
    values = entity_tuning.defaults(plan, Settings(**plan["ppo"]), 1e-4, 1e-4)
    assert values["pairs_every"] == 5 and values["critic_patience"] == 1
    assert "lent_starts" not in values
    _, live = entity_tuning.apply(Settings(**plan["ppo"]), plan, {**values, "pairs_every": 1})
    assert live["pairs_every"] == 1
    for bad in (0, 2.5, "5", 51):
        assert entity_tuning.check_field("pairs_every", bad) is not None


def test_the_faster_reading_gives_the_same_bytes() -> None:
    for seed in range(40):
        public = screen(seed)
        before = copy.deepcopy(public)
        assert same_reading(public)
        assert same_reading(public)  # and again, from what it remembers
        assert public == before


def test_the_faster_check_refuses_what_the_original_refuses() -> None:
    good = screen()
    assert plainly_valid(good)
    validate_fast(good)

    def broken(change: Any) -> dict[str, Any]:
        out = copy.deepcopy(good)
        change(out)
        return out

    for change in (
        lambda p: p.update(extra=1),
        lambda p: p.update(schema_version="other"),
        lambda p: p.update(candidates={}),
        lambda p: p["context"]["persistent"].update(snapshot_id="x"),
        lambda p: p["context"]["persistent"]["player"].update(entity_id="raw"),
        lambda p: p["context"]["persistent"]["player"].update(entity_id={"public_slot": -1}),
        lambda p: p["context"]["persistent"]["player"].update(referent_ids=[{"public_slot": True}]),
        lambda p: p["context"]["persistent"]["player"].update(hp=float("nan")),
        lambda p: p["context"]["persistent"]["tags"].append(float("inf")),
        lambda p: p["context"]["persistent"]["tags"].append((1, 2)),
    ):
        bad = broken(change)
        with pytest.raises(ValueError):
            validate_public_input(bad)
        with pytest.raises(ValueError):
            validate_fast(bad)


def test_the_quick_player_scores_a_menu_exactly_as_the_player_does() -> None:
    torch.manual_seed(3)
    config = ModelConfig(
        width=32,
        layers=2,
        heads=2,
        feedforward=64,
        encoder="entity-public-items-v3",
        fact_rows=FACT_ROWS,
    )
    player = Player(EntityPolicy(config))
    quick = QuickPlayer(player)
    assert quick.module is player.module and quick.model_id == player.model_id
    for seed in range(5):
        public = screen(seed)
        assert quick.score(quick.encode(public)) == player.score(player.encode(public))


def test_one_decision_is_laid_out_without_spare_rows() -> None:
    encoded = encode_v3_fast(screen())
    whole, short = collate([encoded]), collate_one(encoded)
    rows = len(encoded.table_row)
    assert len(short.rows) == rows and len(whole.rows) == 4096 * -(-rows // 4096)
    assert torch.equal(whole.rows[:rows], short.rows)
    assert torch.equal(whole.kind, short.kind)


def test_encodings_kept_side_by_side_are_the_same() -> None:
    packed = [pack_encoded(encode_v3(screen(s))) for s in range(6)]
    packed.insert(2, Packed(encode_v3(screen(9))))  # one kept whole
    moved = side_by_side(packed)
    assert all(a.same(b) for a, b in zip(packed, moved, strict=True))
    assert all(a.encoded().weight.dtype == np.float32 for a in moved)
    assert len({id(m.table_row.base) for m in moved if m.table_row is not None}) == 1
    again = pickle.loads(pickle.dumps(moved))
    assert all(a.same(b) for a, b in zip(packed, again, strict=True))
    assert side_by_side([]) == []
    game = {"steps": [{"encoded": packed[:2]}, {"facts": {}}, {"encoded": packed[2:]}]}
    kept = [e for s in tidy(copy.copy(game))["steps"] for e in s.get("encoded", [])]
    assert all(a.same(b) for a, b in zip(packed, kept, strict=True))


def test_the_replay_check_compares_v4_with_v3() -> None:
    job = {"kind": "run", "seed": "S", "tag": "t", "speedups": SPEEDUPS_V4, "stream": "x"}
    fast, old = paired(job)
    assert (fast["speedups"], old["speedups"]) == (SPEEDUPS_V4, SPEEDUPS_V3)
    a = {"tag": "a", "status": "died", "steps": [{"value": 0.5}], "speedups": SPEEDUPS_V4}
    b = {**a, "tag": "b", "speedups": SPEEDUPS_V3}
    assert compare(a, b, v3=True)["identical"]
    assert not compare(a, {**b, "steps": [{"value": 0.0}]}, v3=True)["identical"]
    assert not compare(a, {**b, "speedups": SPEEDUPS_V4}, v3=True)["identical"]


def test_the_control_check_wants_pairs_in_their_rounds_only() -> None:
    plan = PLANS["control-v40"]
    values = {"values": {"pairs_every": 3}}
    critic = {"checks": [[0, 0.5], [2, 0.4], [4, 0.45]]}
    rounds: list[dict[str, Any]] = [
        {"round": 1, "tuning": values, "critic_phase": critic},
        {"round": 2, "tuning": values, "critic_phase": critic, "branches": {"compared": 0}},
        {"round": 3, "tuning": values, "critic_phase": critic, "branches": {"compared": 7}},
    ]
    assert v40_problems(plan, rounds) == []
    assert v40_problems(plan, [{**rounds[1], "branches": {"compared": 2}}])
    assert v40_problems(plan, [{**rounds[2], "branches": {}}])
    assert v40_problems(plan, [{**rounds[0], "own_fights": {"lent": {"act3": {}}}}])
    late = {"checks": [[0, 0.5], [2, 0.6], [4, 0.4]]}
    assert v40_problems(plan, [{**rounds[0], "critic_phase": late}])


def test_the_plan_reads_its_sources_module() -> None:
    assert entity_sources.pairs_due is pairs_due
