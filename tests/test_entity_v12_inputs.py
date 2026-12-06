"""main-v12 additions: encoder v3 (no copied target items; history read early), the act
map memory, potion pairs with their credit, the Discard entropy weight and kept records."""

from __future__ import annotations

import copy
import itertools
import math
import sys
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from spireshift.engine_neural import validate_public_input  # noqa: E402
from spireshift.entity_encoder import (  # noqa: E402
    ENCODER_V3,
    MAX_ATTRIBUTES_PER_TOKEN,
    encoder_for,
)
from spireshift.entity_encoder_v2 import action_tokens, state_tokens  # noqa: E402
from spireshift.entity_map import (  # noqa: E402
    MAP_READ,
    SUMMARY_READ,
    MapMemory,
    reachable,
    without_memory,
)
from spireshift.entity_model import ModelConfig, new_model  # noqa: E402
from spireshift.entity_policy import (  # noqa: E402
    CONTRACT,
    PairChooser,
    Player,
    pack,
    potion_answers,
    sample_within,
    uniform,
)
from spireshift.entity_ppo import (  # noqa: E402
    Prepared,
    Settings,
    branch_credit,
    evaluate_split,
    minibatch,
    plan,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
import test_entity_v9  # noqa: E402
from test_entity_learning import SMALL, combat, fake_trainer, frame  # noqa: E402
from test_entity_v9 import own_game, script  # noqa: E402

# --- encoder v3 -------------------------------------------------------------------------


def self_potion(statuses: int, relics: int) -> dict[str, Any]:
    """A combat menu whose potion targets the player, who holds many items."""
    public = combat(60, 40, 12)
    player = {
        "entity_id": {"public_slot": 0},
        "hp": 60,
        "max_hp": 80,
        "hand": [{"entity_id": {"public_slot": 10}}, {"entity_id": {"public_slot": 11}}],
        "relics": [
            {"definition_id": f"RELIC_{i}", "entity_id": {"public_slot": 100 + i}}
            for i in range(relics)
        ],
        "statuses": [
            {"definition_id": f"POWER_{i}", "amount": i + 1, "description": f"Gain {i + 1}."}
            for i in range(statuses)
        ],
    }
    public["context"]["persistent"]["player"] = player
    public["candidates"].append(
        {
            "verb": "use",
            "label": "Use Fire Potion",
            "subject": {"public_slot": 30, "role": "potion", "label": "Fire Potion"},
            "arguments": [
                {
                    "role": "target",
                    "name": None,
                    "entity": {"public_slot": 0, "role": "player", "properties": player},
                }
            ],
            "history": {"card_reward_declined": False, "shop_inspected": True},
        }
    )
    return public


def test_v3_links_a_targets_items_and_reads_history_before_a_long_subject() -> None:
    public = self_potion(statuses=12, relics=30)
    v2, v3 = action_tokens(public, 2)[-1], action_tokens(public, 3)[-1]
    names2 = [a for a, _ in v2.attributes]
    names3 = [a for a, _ in v3.attributes]
    # v2 copies every status and links every relic: it hits the cap and loses its tail.
    assert len(names2) == MAX_ATTRIBUTES_PER_TOKEN
    assert "history/shop_inspected=True" not in names2
    # v3 keeps the counts, the target's own link and every action fact.
    assert len(names3) < 60
    assert "history/shop_inspected=True" in names3
    assert "arguments/entity/properties/relics#n" in names3
    assert "arguments/entity/public_slot@ref" in names3
    assert not any("POWER_" in a or "relics@ref" in a for a in names3)
    assert names3[:5] == [
        "@candidate",
        "verb=use",
        "label=Use Fire Potion",
        "history/card_reward_declined=False",
        "history/shop_inspected=True",
    ]
    # The state tokens (where the statuses and relics are) are the same as v2's.
    assert [t.attributes for t in state_tokens(public, 2)] == [
        t.attributes for t in state_tokens(public, 3)
    ]
    assert encoder_for(ENCODER_V3)(public).action_tokens == len(public["candidates"])


def test_a_v3_model_config_is_known_and_has_its_own_identity() -> None:
    v2 = new_model(SMALL, 3)
    v3 = new_model(ModelConfig(**{**SMALL.__dict__, "encoder": ENCODER_V3}), 3)
    v3.load_state_dict(v2.state_dict())  # same weights load unchanged
    assert v3.config.as_dict()["encoder_id"] == ENCODER_V3
    assert Player(v3).model_id != Player(v2).model_id


# --- the act map -------------------------------------------------------------------------


def node(col: int, row: int, kind: str, children: list[tuple[int, int, str]]) -> dict[str, Any]:
    return {
        "col": col,
        "row": row,
        "point_type": kind,
        "entity_id": {"public_slot": 200 + 10 * row + col},
        "state": "travelable",
        "children": [{"col": c, "row": r, "point_type": k} for c, r, k in children],
    }


# Two lanes from (0,1): the left lane reaches an elite and a rest site, the right a shop.
NODES = [
    node(0, 0, "ancient", [(0, 1, "monster"), (2, 1, "monster")]),
    node(0, 1, "monster", [(0, 2, "elite")]),
    node(2, 1, "monster", [(2, 2, "shop")]),
    node(0, 2, "elite", [(0, 3, "restsite")]),
    node(2, 2, "shop", [(2, 3, "treasure")]),
    node(0, 3, "restsite", [(1, 4, "boss")]),
    node(2, 3, "treasure", [(1, 4, "boss")]),
    node(1, 4, "boss", []),
]


def map_screen(position: tuple[int, int] | None, act: int = 1) -> dict[str, Any]:
    public = combat(60, 40, 12)
    public["context"]["persistent"]["run"]["act"] = act
    current = None if position is None else {"col": position[0], "row": position[1]}
    public["context"]["interaction"] = {
        "kind": "map_navigation",
        "content": {
            "context": {"kind": "map", "nodes": copy.deepcopy(NODES), "current_position": current}
        },
    }
    public["candidates"] = [
        {
            "verb": "activate",
            "label": f"Choose {n['point_type']} at ({n['col']},{n['row']})",
            "arguments": [],
            "subject": {"public_slot": 210 + n["col"], "role": "option", "properties": n},
        }
        for n in NODES
        if n["row"] == 1
    ]
    return public


def boots(public: dict[str, Any], charges: int | None) -> dict[str, Any]:
    relic: dict[str, Any] = {"definition_id": "WINGED_BOOTS", "entity_id": {"public_slot": 90}}
    if charges is not None:
        relic["counter"] = charges
    public["context"]["persistent"]["player"]["relics"] = [relic]
    return public


def outside(act: int = 1) -> dict[str, Any]:
    public = combat(60, 40, 12)
    public["context"]["persistent"]["run"]["act"] = act
    public["context"]["interaction"] = {"kind": "reward_claim", "content": {}}
    return public


def test_map_memory_shows_reachable_rooms_outside_fights_and_a_summary_in_fights() -> None:
    memory = MapMemory()
    screen = map_screen((0, 0))
    shown = memory.frame(frame(screen, 0), in_fight=False)
    assert shown["public_input"] is screen  # the map screen is shown as the game sends it
    memory.chosen(screen, 0)  # travel to (0,1): the left lane
    reward = memory.frame(frame(outside(), 1), in_fight=False)["public_input"]
    validate_public_input(reward)
    read = reward["context"]["reads"][-1]
    assert read["kind"] == MAP_READ
    content = read["content"]
    assert content["current_position"] == {"col": 0, "row": 1, "point_type": "monster"}
    assert content["floors_to_boss"] == 3
    assert [(n["col"], n["row"], n["point_type"]) for n in content["nodes"]] == [
        (0, 2, "elite"),
        (0, 3, "restsite"),
        (1, 4, "boss"),
    ]
    assert all(n["entity_id"] is None for n in content["nodes"])  # no stale screen handles
    tokens = state_tokens(reward, 3)
    rooms = [t for t in tokens if t.kind == "read/map_memory/nodes[]"]
    assert len(rooms) == 3 and all(t.own_slot is None for t in rooms)
    # In a fight: one item.
    fight = memory.frame(frame(combat(60, 40, 12), 2), in_fight=True)["public_input"]
    summary = fight["context"]["reads"][-1]
    assert summary["kind"] == SUMMARY_READ
    assert summary["content"] == {
        "kind": SUMMARY_READ,
        "floors_to_boss": 3,
        "elite_reachable": True,
        "elite_nearest": 1,
        "restsite_reachable": True,
        "restsite_nearest": 2,
        "shop_reachable": False,
        "shop_nearest": None,
        "treasure_reachable": False,
        "treasure_nearest": None,
        "unknown_reachable": False,
        "unknown_nearest": None,
    }
    added = [t for t in state_tokens(fight, 3) if t.kind == "read/map_summary"]
    assert len(added) == 1 and len(added[0].attributes) < 40
    # The frame the game sent is unchanged; an older player gets it back exactly.
    plain = frame(combat(60, 40, 12), 3)
    sent = copy.deepcopy(plain)
    assert without_memory(memory.frame(plain, True)) == plain == sent


def test_winged_boots_reach_every_later_room_only_while_charges_remain() -> None:
    memory = MapMemory()
    screen = map_screen((0, 0))
    memory.frame(frame(screen, 0), in_fight=False)
    memory.chosen(screen, 0)
    with_charges = memory.read(boots(outside(), 2), in_fight=True)
    assert with_charges is not None and with_charges["content"]["shop_reachable"] is True
    for spent in (None, 0):  # the game removes the counter at 0
        without = memory.read(boots(outside(), spent), in_fight=True)
        assert without is not None and without["content"]["shop_reachable"] is False
    assert len(reachable(memory.nodes or [], (0, 1), 1)) == 5
    assert len(reachable(memory.nodes or [], (0, 1), 0)) == 3


def test_a_new_act_forgets_the_old_map_and_the_next_map_screen_corrects_the_position() -> None:
    memory = MapMemory()
    memory.frame(frame(map_screen((0, 0)), 0), in_fight=False)
    assert memory.read(outside(), in_fight=False) is not None
    act2 = outside(act=2)
    assert memory.frame(frame(act2, 1), in_fight=False)["public_input"] is act2
    memory.frame(frame(map_screen((2, 1), act=2), 2), in_fight=False)
    assert memory.position == (2, 1)
    read = memory.read(outside(act=2), in_fight=True)
    assert read is not None and read["content"]["shop_nearest"] == 1


# --- potion pairs -------------------------------------------------------------------------


def potion_menu(public: dict[str, Any]) -> dict[str, Any]:
    public = copy.deepcopy(public)
    potion = {"public_slot": 30, "role": "potion", "label": "Fire Potion"}
    if public["context"]["interaction"]["kind"] == "combat_turn":
        public["candidates"].append(
            {"verb": "use", "label": "Use Fire Potion", "arguments": [], "subject": potion}
        )
    public["candidates"].append(
        {"verb": "activate", "label": "Discard Fire Potion", "arguments": [], "subject": potion}
    )
    public["candidates"].append(
        {"verb": "activate", "label": "Buy Fire Potion", "arguments": [], "subject": potion}
    )
    return public


def test_potion_answers_name_drinks_and_discards_but_not_purchases() -> None:
    public = potion_menu(combat(60, 40, 12))
    assert potion_answers(public) == ((3,), (4,))


class Greedless:
    greedy = False


def test_a_potion_pair_draws_each_side_from_its_own_group_and_records_the_group_share() -> None:
    logs = [math.log(p) for p in (0.5, 0.2, 0.2, 0.1)]
    drawn = []
    for side in (0, 1):
        chooser = PairChooser(
            Greedless(),  # type: ignore[arg-type]
            "s",
            pair=("x0", "x1"),
            side=side,
            potion="discard",
        )
        chooser.potions = ((1,), (3,))
        drawn.append(chooser.select(logs, f"{CONTRACT}|x{side}|0"))
        assert chooser.weight == pytest.approx(0.1)
    assert drawn[0] == 3 and drawn[1] != 3
    assert drawn[1] == sample_within(logs, (0, 1, 2), uniform(f"{CONTRACT}|x1|0"))
    one_group = PairChooser(
        Greedless(),  # type: ignore[arg-type]
        "s",
        pair=("x0", "x1"),
        potion="drink",
    )
    one_group.potions = ((), (3,))
    with pytest.raises(ValueError, match="two groups"):
        one_group.select(logs, f"{CONTRACT}|x0|0")


def exact_gradient(estimate: str) -> tuple[Any, Any]:
    """The exact expectation of a potion pair's estimate, and the true policy gradient."""
    theta = torch.tensor([0.3, -0.2, 0.9, 0.1, -0.5], requires_grad=True)
    q = torch.tensor([1.0, 0.4, -0.3, 2.0, 0.7])
    group, rest = [1, 3], [0, 2, 4]
    pi = torch.softmax(theta, 0)
    true = torch.autograd.grad((pi * q).sum(), theta)[0]
    p_group = float(pi[group].sum().detach())
    baseline = 0.6
    total = torch.zeros(5)
    for a, b in itertools.product(group, rest):
        chance = float(pi[a].detach()) / p_group * float(pi[b].detach()) / (1 - p_group)
        log_pi = torch.log_softmax(theta, 0)
        grad_a = torch.autograd.grad(log_pi[a], theta, retain_graph=True)[0]
        grad_b = torch.autograd.grad(log_pi[b], theta)[0]
        if estimate == "critic":
            g = p_group * (q[a] - baseline) * grad_a + (1 - p_group) * (q[b] - baseline) * grad_b
        else:  # the other side's result as baseline
            g = p_group * (q[a] - q[b]) * grad_a + (1 - p_group) * (q[b] - q[a]) * grad_b
        total += chance * g
    return total, true


def test_the_potion_pair_credit_is_unbiased_and_the_other_side_baseline_is_not() -> None:
    expected, true = exact_gradient("critic")
    assert torch.allclose(expected, true, atol=1e-6)
    biased, _ = exact_gradient("other_side")
    assert not torch.allclose(biased, true, atol=1e-3)


def test_branch_credit_scores_potion_pairs_against_the_critic() -> None:
    def side(result_hp: int, potion_side: int) -> tuple[list[Prepared], dict[str, Any], None, int]:
        step = Prepared([], 0.0, 0.3)
        blob = pack(potion_menu(combat(60, 40, 12)))
        facts = {"floor": 3, "hp": result_hp, "max_hp": 80, "in_fight": True}
        episode = {
            "kind": "branch",
            "status": "died",
            "steps": [{"factors": [(blob, 3 + potion_side)], "facts": facts}],
            "branch": {"pair": "p", "side": potion_side, "potion": "drink", "weight": 0.8},
        }
        return [step], episode, None, potion_side

    report: dict[str, Any] = {}
    a, b = branch_credit([side(60, 0), side(40, 1)], {}, Settings(), report)
    # Each side dies at once and loses its HP potential: R_a = -0.075, R_b = -0.05. Credit
    # is P(G) (R_a - V) and (1 - P(G)) (R_b - V), with V = 0.3 the critic's value.
    assert a.advantage == pytest.approx(0.8 * (-0.1 * 60 / 80 - 0.3))
    assert b.advantage == pytest.approx(0.2 * (-0.1 * 40 / 80 - 0.3))
    assert a.potion and b.potion and a.in_fight and a.branch and a.value_mask == 0.0
    assert report["compared_pairs"][0]["better"] in {"Use Fire Potion", "Discard Fire Potion"}


# --- the Discard part of the entropy --------------------------------------------------------


def test_the_discard_entropy_part_is_exact_and_weighted_only_outside_fights() -> None:
    from spireshift.entity_encoder import encode, pack_encoded

    model = new_model(SMALL, 5)
    public = potion_menu(combat(60, 40, 12))
    public["context"]["interaction"]["kind"] = "reward_claim"
    packed = pack_encoded(encode(public))
    step = Prepared([(packed, 0)], 0.0, 0.0, big_picture=True, discard=(4,))
    plain = Prepared([(packed, 0)], 0.0, 0.0, big_picture=True)
    joint, spread, _, part = evaluate_split(model, plan([step, plain]), torch.device("cpu"))
    with torch.no_grad():
        logits, _ = model(next(iter(plan([plain]).batches)))
        p = torch.softmax(logits[0][: len(public["candidates"])], 0)
    d = float(p[4])
    by_hand = -d * math.log(d) - (1 - d) * math.log(1 - d)
    assert float(part[0].detach()) == pytest.approx(by_hand, rel=1e-4)
    assert float(part[1]) == 0.0
    assert float(spread[0]) == pytest.approx(float(spread[1]))
    assert float(part[0]) < float(spread[0])
    settings = Settings(entropy=0.02, fight_entropy=0.003, discard_entropy=0.01, credit="two_level")
    fighting = Prepared([(packed, 0)], 0.0, 0.0, big_picture=False, discard=(4,))
    batch = minibatch([step, plain, fighting], settings, {True: (0, 1), False: (0, 1)}, True)
    assert batch.entropy_weight is not None and batch.discard_weight is not None
    assert batch.entropy_weight.tolist() == pytest.approx([0.02, 0.02, 0.003])
    assert batch.discard_weight.tolist() == pytest.approx([-0.01, 0.0, 0.0])


# --- a round with potion pairs and kept records -------------------------------------------


def potion_script(act: int = 1) -> list[tuple[dict[str, Any], bool]]:
    return [(potion_menu(public), fighting) for public, fighting in script(act)]


def test_rounds_play_potion_pairs_and_keep_records(tmp_path: Path, monkeypatch: Any) -> None:
    from spireshift import entity_game
    from spireshift.entity_model import EntityPolicy

    monkeypatch.setattr(test_entity_v9, "script", potion_script)
    trainer = fake_trainer(
        tmp_path,
        monkeypatch,
        rounds=3,
        overlap=True,
        branch_points={"card_reward_selection": 1},
        potion_pairs={"drink": 1, "discard": 1},
        branch_horizon="run",
        kept_records=2,
        ppo={
            "minibatch_steps": 8,
            "decoupled": True,
            "credit": "two_level",
            "branch_share": 0.1,
            "fight_entropy": 0.003,
            "discard_entropy": 0.01,
        },
    )
    jobs: list[dict[str, Any]] = []

    def game(job: dict[str, Any]) -> dict[str, Any]:
        saved = torch.load(job["model_path"], weights_only=False)
        module = EntityPolicy(ModelConfig(**saved["config"]))
        module.load_state_dict(saved["weights"])
        jobs.append(job)
        return own_game(job, module, saved["model_id"])

    monkeypatch.setattr(entity_game, "episode", game)
    progress = trainer.train()
    runs = [j for j in jobs if j["kind"] == "run"]
    assert [j["keep_record"] for j in runs[:3]] == [True, True, False]
    potions = [j for j in jobs if j["kind"] == "branch" and "potion" in j["branch"]]
    assert {j["branch"]["potion"] for j in potions} == {"drink", "discard"}
    assert {j["branch"]["menu"] for j in potions} == {"potion_drink", "potion_discard"}
    fits = [r["fit"] for r in progress["rounds"][1:]]
    assert all(f["branch"]["potion_steps"] == 4 for f in fits)
    assert all(math.isfinite(f["mean_entropy_loss"]) for f in fits)
