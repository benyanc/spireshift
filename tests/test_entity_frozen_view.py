"""Practice fights replay the frozen source model on the input as the frozen setup showed it."""

from __future__ import annotations

import copy
from types import SimpleNamespace
from typing import Any

import pytest

from spireshift.core.manifest import manifest_identifier
from spireshift.entity_frozen_view import frozen_frame, frozen_view

NUMBERS = {"damage": 6}
PREVIEW = {"cost": 1, "description": "Deal 9 damage.", "stats": {"damage": 9}}
PACK = "interaction:/surface/bundles/*/cards/*"


def card(view: str, stats: Any, after: Any = None) -> dict[str, Any]:
    return {
        "definition_id": "STRIKE_IRONCLAD",
        "public_card_views": {view: {"stats": stats, "after_upgrade": after, "can_play": None}},
    }


def screen(kind: str, numbers: bool) -> dict[str, Any]:
    """A model input with deck, pile, pack and reward cards; ``numbers`` as main-v7 shows."""
    n, p = (NUMBERS, PREVIEW) if numbers else (None, None)
    return {
        "candidates": [
            {
                "subject": {
                    "properties": {"cards": [card("interaction:/surface/bundles/*/cards/*", n, p)]}
                }
            }
        ],
        "context": {
            "interaction": {
                "kind": kind,
                "content": {
                    "surface": {"cards": [card("interaction:/surface/cards/*", NUMBERS, PREVIEW)]}
                },
            },
            "reads": [
                {"content": {"kind": "run_deck", "cards": [card("read:run_deck:/cards/*", n, p)]}},
                {
                    "content": {
                        "kind": "combat_piles",
                        "zones": [{"cards": [card("read:combat_piles:/zones/*/cards/*", n)]}],
                    }
                },
                {"content": {"public_card_views": {"read:surface_card:": {"stats": n}}}},
            ],
        },
    }


def test_frozen_view_blanks_only_the_added_numbers() -> None:
    new = screen("card_bundle_selection", numbers=True)
    old = screen("card_bundle_selection", numbers=False)
    # Reward-style offered cards always carried numbers: they stay.
    assert frozen_view(new) == old
    assert new == screen("card_bundle_selection", numbers=True)  # input not edited


def test_frozen_view_is_a_no_op_on_frozen_input() -> None:
    for kind in ("card_bundle_selection", "combat_turn", "card_reward_selection"):
        old = screen(kind, numbers=False)
        assert frozen_view(old) == old


def test_surface_card_numbers_stay_outside_the_pack_screen() -> None:
    reward = screen("card_reward_selection", numbers=True)
    viewed = frozen_view(reward)
    assert viewed["context"]["reads"][2] == reward["context"]["reads"][2]
    assert viewed["context"]["reads"][0] != reward["context"]["reads"][0]


class Source:
    planning = False

    def __init__(self) -> None:
        self.core = SimpleNamespace(pending=None, chooser=SimpleNamespace(navigation=None))
        self.seen: list[dict[str, Any]] = []

    def choose(self, frame: dict[str, Any]) -> dict[str, Any]:
        self.seen.append(frame)
        return {"action_index": 0}


def test_switch_replays_and_checks_the_start_on_the_frozen_view() -> None:
    pytest.importorskip("torch")  # entity_game imports torch
    from spireshift.entity_game import Switch

    kind = "card_bundle_selection"
    frames = [{"public_input": screen(kind, numbers=True), "binding_id": i} for i in range(3)]
    start = {"index": 2, "public_input_id": manifest_identifier(screen(kind, False))}
    players: list[Any] = []

    def entity(guard: Any) -> Any:
        players.append(Source())
        return players[-1]

    source = Source()
    switch = Switch(source, start, entity, frozen_frame)  # type: ignore[arg-type]
    for frame in frames:
        switch.choose(copy.deepcopy(frame))
    assert [f["public_input"] for f in source.seen] == [screen(kind, False)] * 2
    assert [f["binding_id"] for f in source.seen] == [0, 1]
    assert players[0].seen == [frames[2]]  # the entity player sees the numbers

    unviewed = Switch(Source(), start, entity)  # type: ignore[arg-type]
    unviewed.choose(frames[0])
    unviewed.choose(frames[1])
    with pytest.raises(ValueError, match="replayed prefix differs"):
        unviewed.choose(frames[2])
