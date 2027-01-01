"""main-v8: encoder v2, projection v5, game build v63, add-on v2 and the plan."""

from __future__ import annotations

import copy
import dataclasses
import json
import sys
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from spireshift.entity_encoder import ENCODER_ID, ENCODER_V2, encoder_for  # noqa: E402
from spireshift.entity_encoder import encode as encode_v1  # noqa: E402
from spireshift.entity_encoder_v2 import (  # noqa: E402
    action_tokens,
    bucket,
    card_views,
    encode,
    state_tokens,
)
from spireshift.entity_frozen_view import frozen_view  # noqa: E402
from spireshift.entity_model import ModelConfig, model_identity, new_model  # noqa: E402
from spireshift.entity_policy import Player  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from test_entity_learning import SMALL, combat  # noqa: E402

V5 = "configs/entity-learning/sts2-headless-public-card-projection-v5.json"
V63 = "configs/entity-learning/sts2-cli-event-facts-game-build-v63.json"
ADAPTER_V2 = "configs/entity-learning/headless-adapter-repinned-v2.json"


def names(public: dict[str, Any]) -> list[list[str]]:
    return [[a for a, _ in t.attributes] for t in state_tokens(public) + action_tokens(public)]


def flat(public: dict[str, Any]) -> set[str]:
    return {a for token in names(public) for a in token}


# Encoder v2 and the model's identity


def test_v1_model_identity_is_unchanged_and_v2_is_its_own() -> None:
    v1 = ModelConfig()
    assert "encoder" not in v1.as_dict() and v1.as_dict()["encoder_id"] == ENCODER_ID
    v2 = dataclasses.replace(SMALL, encoder=ENCODER_V2)
    assert v2.as_dict()["encoder_id"] == ENCODER_V2
    a, b = new_model(SMALL, 1), new_model(v2, 1)
    b.load_state_dict(a.state_dict())  # same shape: v7 weights load into v8
    assert model_identity(a) != model_identity(b)
    with pytest.raises(ValueError, match="Unknown entity encoder"):
        dataclasses.replace(SMALL, encoder="nope").as_dict()
    assert encoder_for(ENCODER_ID) is encode_v1 and encoder_for(ENCODER_V2) is encode
    assert Player(b).encode is encode and Player(a).encode is encode_v1


def test_numbers_are_exact_when_small_and_size_bands_when_large() -> None:
    assert bucket(6) == ["6"] and bucket(-3) == ["-3"] and bucket(120) == ["120"]
    assert bucket(250) == ["e7", "d25"]
    assert bucket(-500) == ["-e8", "-d50"]
    assert bucket(1.5) == ["e1"]
    public = combat(60, 40, 12)
    seen = flat(public)
    assert {"hp#60", "hp#40", "intents/damage#12", "max_hp#80"} <= seen
    # Slot numbers are links, never numbers.
    assert not any("public_slot#" in a for a in seen)
    assert not encode(combat(60, 40, 13)).same(encode(public))
    assert encode(public).same(encode(copy.deepcopy(public)))


def test_hand_order_changes_nothing_but_order() -> None:
    public, swapped = combat(60, 40, 12), combat(60, 40, 12)
    swapped["context"]["interaction"]["content"]["context"]["player"]["hand"].reverse()
    a, b = encode(public), encode(swapped)
    assert sorted(a.table_row.tolist()) == sorted(b.table_row.tolist())


def test_numbers_inside_texts_are_read() -> None:
    public = combat(60, 40, 12)
    option = {"entity_id": {"public_slot": 40}, "description": "Lose 7 HP. Gain 175 Gold."}
    public["context"]["interaction"]["content"]["context"]["options"] = [option]
    tokens = [t for t in names(public) if "@interaction/content/context/options[]" in t]
    assert len(tokens) == 1
    assert "description~=Lose # HP. Gain # Gold." in tokens[0]
    assert {"description/n0#7", "description/n1#e7", "description/n1#d17"} <= set(tokens[0])
    # Ids keep their digits.
    assert "definition_id=CULTIST" in flat(public)


def test_a_card_shown_twice_the_same_way_is_read_once() -> None:
    same = {"stats": {"damage": 6}}
    views = {"read:surface_card:": same, "interaction:/surface/cards/*": dict(same)}
    assert card_views(views) == {"view": same}
    other = {"stats": {"damage": 9}}
    assert card_views({"read:x": other, "interaction:/y": same}) == {"view": same, "view2": other}


def test_an_action_always_keeps_what_it_is() -> None:
    public = combat(60, 40, 12)
    big = {f"fact{i:03d}": i for i in range(300)}
    public["candidates"][0] = {"verb": "choose", "label": "Take it", "subject": None, **big}
    first = names(public)[len(state_tokens(public))]
    assert first[1:3] == ["verb=choose", "label=Take it"]
    assert all(len(t) <= 96 for t in names(public))


# Projection v5, game build v63, add-on v2


def test_projection_v5_declaration_and_swap() -> None:
    from spireshift.entity_projection import apply, declaration

    doc = declaration(ROOT, V5)
    v4 = json.loads(
        (ROOT / "configs/entity-learning/sts2-headless-public-card-projection-v4.json").read_text()
    )
    assert doc["replaces"] == v4["replaces"]  # both replace the frozen v3
    from test_entity_projection import frozen_ctx

    swapped = apply(ROOT, frozen_ctx(ROOT), V5)
    assert swapped["native"]["projection"]["patch_sha256"] == doc["projection"]["patch_sha256"]


def test_projection_v5_is_v4_plus_only_the_new_facts() -> None:
    v4 = (ROOT / "patches/engine/sts2-headless-public-card-projection-v4.patch").read_text()
    v5 = (ROOT / "patches/engine/sts2-headless-public-card-projection-v5.patch").read_text()
    assert v5.startswith("diff --git a/src/managed-player-environment.mjs")
    old = set(v4.splitlines())
    added = [line for line in v5.splitlines() if line.startswith("+") and line not in old]
    removed = [
        line
        for line in v4.splitlines()
        if line.startswith("+") and line not in set(v5.splitlines())
    ]
    code = [line[1:].strip() for line in added if not line[1:].strip().startswith("//")]
    assert removed == []
    text = "\n".join(code)
    for fact in ("visibleVariables", "amount", "definitionId(reward.value)", "relic_definition_id"):
        assert fact in text
    assert not any(line.endswith((" ", "\t")) for line in added)


def test_game_build_v63_declares_both_patches_and_awaits_its_build() -> None:
    from spireshift.entity_game_build import EVENT_PATCH, PATCH, SPECS, declaration, identity

    doc = declaration(ROOT, V63)
    v62 = declaration(ROOT, "configs/entity-learning/sts2-cli-card-numbers-game-build-v62.json")
    assert doc["replaces"] == v62["replaces"]  # made from host v61, like v62
    assert doc["build"]["patch"] == EVENT_PATCH
    assert SPECS[EVENT_PATCH]["patches"] == (PATCH, EVENT_PATCH)
    assert SPECS[PATCH]["patches"] == (PATCH,)
    assert identity(ROOT, V63)["label"] == "event-facts-game-build-v63"  # type: ignore[index]


def test_event_patch_adds_only_event_numbers_and_the_relic_id() -> None:
    from spireshift.entity_game_build import EVENT_PATCH

    text = (ROOT / EVENT_PATCH).read_text()
    lines = text.splitlines()
    assert lines[:2] == [
        "--- a/src/Sts2Headless/RunSimulator.cs",
        "+++ b/src/Sts2Headless/RunSimulator.cs",
    ]
    added = [x[1:].strip() for x in lines[2:] if x.startswith("+")]
    removed = [x[1:].strip() for x in lines[2:] if x.startswith("-")]
    assert removed == ["Dictionary<string, object?>? optVars = null;"]
    assert [x for x in added if not x.startswith("//")] == [
        "Dictionary<string, object?>? optVars = new Dictionary<string, object?>();",
        "try { foreach (var dv in localEvent.DynamicVars.Values)"
        " optVars[dv.Name] = (int)dv.BaseValue; }",
        "catch { optVars = null; }",
        '["relic_id"] = opt.Relic?.Id.Entry,',
    ]
    assert not any(x.endswith((" ", "\t")) for x in lines if x[:1] == "+")


def test_unbuilt_v63_is_refused_with_the_right_report_kind(tmp_path: Path) -> None:
    from spireshift.entity_game_build import apply, declaration

    doc = declaration(ROOT, V63)
    if doc["build"]["report_id"] is None:
        from test_entity_game_build import frozen_ctx

        with pytest.raises(ValueError, match="not been built"):
            apply(ROOT, frozen_ctx(ROOT, doc), V63)


def test_adapter_v2_declaration_and_identity() -> None:
    from spireshift.entity_adapter import DECLARATION, FROZEN_HOST, declaration, identity

    doc = declaration(ROOT, ADAPTER_V2)
    assert doc["frozen_host_sha256"] == FROZEN_HOST
    assert doc["build"]["report"] == "artifacts/entity-learning/adapter-repinned-v2/report.json"
    host = "configs/x.json"
    assert identity(ROOT, host)["declaration"] == DECLARATION  # type: ignore[index]
    assert identity(ROOT, host, ADAPTER_V2)["label"] == "headless-adapter-repinned-v2"  # type: ignore[index]
    assert identity(ROOT, None, ADAPTER_V2) is None


# Practice fights: the frozen view hides every new fact


def v8_screen(new: bool) -> dict[str, Any]:
    relic = {
        "definition_id": "BURNING_BLOOD",
        "entity_id": {"public_slot": 3},
        "name": "Burning Blood",
    }
    gold = {
        "kind": "gold",
        "label": "75 Gold",
        "enabled": True,
        "entity_id": {"public_slot": 5},
        "description": None,
    }
    potion = {
        "kind": "potion",
        "label": "Fire Potion",
        "enabled": True,
        "entity_id": {"public_slot": 6},
        "description": "x",
    }
    card = {
        "kind": "card",
        "label": "Add a card",
        "enabled": True,
        "entity_id": {"public_slot": 7},
        "description": None,
    }
    option = {"index": 0, "title": "Take", "relic_name": "Lantern"}
    if new:
        relic["variables"] = {"heal": 6}
        gold["amount"] = 75
        potion["definition_id"] = "FIRE_POTION"
        option["variables"] = {"gold": 50}
        option["relic_definition_id"] = "LANTERN"
    return {
        "candidates": [{"verb": "claim", "subject": {"properties": copy.deepcopy(gold)}}],
        "context": {
            "interaction": {
                "kind": "rewards",
                "content": {"surface": {"rewards": [gold, potion, card], "options": [option]}},
            },
            "persistent": {"relics": [relic]},
        },
    }


def test_frozen_view_removes_the_v8_facts_and_nothing_else() -> None:
    new, old = v8_screen(True), v8_screen(False)
    assert frozen_view(new) == old
    assert frozen_view(old) == old
    assert new == v8_screen(True)  # input not edited
    # A shop item or a card is not a reward: its id stays.
    shop = {"kind": "relic", "definition_id": "LANTERN", "price": 150}
    assert frozen_view({**old, "extra": shop})["extra"] == shop


# The plan


def test_main_v8_is_main_v7_with_the_adapter_fixes() -> None:
    from spireshift.entity_training import (
        ADAPTER_V2 as PLAN_ADAPTER,
    )
    from spireshift.entity_training import (
        GAME_BUILD_V63,
        PLANS,
        PROJECTION_V5,
    )

    v7, v8 = PLANS["main-v7"], PLANS["main-v8"]
    different = {k for k in set(v7) | set(v8) if v7.get(k) != v8.get(k)}
    assert different == {
        "area",
        "train_prefix",
        "continue_from",
        "model",
        "projection",
        "game_build",
        "adapter",
    }
    assert v8["model"] == {"encoder": ENCODER_V2}
    assert (v8["projection"], v8["game_build"], v8["adapter"]) == (
        PROJECTION_V5,
        GAME_BUILD_V63,
        PLAN_ADAPTER,
    )
    assert v8["continue_from"] == {**v7["continue_from"], "area": v7["area"]}
    assert v8["host"] == v7["host"]
    assert all(
        "adapter" not in p
        for n, p in PLANS.items()
        if n
        not in (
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
    prefixes = [p["train_prefix"] for p in PLANS.values()]
    assert len(prefixes) == len(set(prefixes))


def test_screen_check_counts_the_new_facts() -> None:
    import base64

    from spireshift.entity_policy import pack
    from spireshift.entity_training import new_facts

    def row(public: dict[str, Any]) -> dict[str, Any]:
        return {"public": base64.b64encode(pack(public)).decode()}

    screen = v8_screen(True)
    screen["context"]["interaction"]["content"]["surface"]["options"][0]["title"] = "Take"
    out = new_facts([{"trace": [row(screen), row(v8_screen(False)), {"floor": 1}]}])
    assert out["screens"] == 2
    assert out["counts"] == {
        "event option numbers": 1,
        "event relic id": 1,
        "gold reward amount": 1,
        "potion reward definition_id": 1,
        "relic or potion numbers": 1,
    }
