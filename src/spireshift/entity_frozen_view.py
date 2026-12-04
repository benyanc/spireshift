"""The model input as the frozen game build and projection showed it.

main-v7 shows card numbers in three places where the frozen setup left them out: the
run deck (projection v4), the draw, discard and exhaust piles, and pick-a-pack cards
(game build v62). A practice fight replays the frozen source model up to its verified
start, and both that model and the start check must see the input exactly as it was
when the start was recorded. ``frozen_view`` blanks those added numbers (``stats`` and
``after_upgrade`` back to null, as the converter filled them before) and changes
nothing else. Under the frozen setup those fields are always null there, so the view
is a no-op on frozen input. The practice-fight start check compares the whole input by
identity, so any difference this view missed stops the fight instead of passing.

main-v8 (projection v5, game build v63) adds more facts the frozen setup never showed,
and the view removes them the same way: ``variables`` (relic, potion and event-option
number tables) and ``relic_definition_id`` (the relic an event option offers) wherever
they appear, and on gold, potion and relic rewards the gold ``amount`` and the item's
``definition_id``. None of these keys appears there under the frozen setup, so the
view stays a no-op on frozen input.
"""

from __future__ import annotations

import copy
from typing import Any

ADDED_FACTS = ("stats", "after_upgrade")
# Card views (keys of public_card_views) that never carried numbers before.
ALWAYS = ("read:run_deck:", "read:combat_piles:")
# On the pick-a-pack screen, the pack cards and the read that inspects them.
PACK_SCREEN = "card_bundle_selection"
PACK_VIEWS = ("interaction:/surface/bundles/", "read:surface_card:")
# main-v8 additions: removed wherever they appear, and on rewards of these kinds
# (a reward is a dict with exactly REWARD_KEYS besides the added facts).
ADDED_KEYS = ("variables", "relic_definition_id")
REWARD_KINDS = ("gold", "potion", "relic")
REWARD_KEYS = frozenset({"kind", "label", "enabled", "entity_id", "description"})
REWARD_FACTS = ("amount", "definition_id")


def frozen_view(public: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(public)
    pack = out["context"]["interaction"]["kind"] == PACK_SCREEN
    prefixes: tuple[str, ...] = ALWAYS + PACK_VIEWS if pack else ALWAYS

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            for key in ADDED_KEYS:
                node.pop(key, None)
            if node.get("kind") in REWARD_KINDS and node.keys() - set(REWARD_FACTS) == REWARD_KEYS:
                for key in REWARD_FACTS:
                    node.pop(key, None)
            views = node.get("public_card_views")
            if isinstance(views, dict):
                for key, view in views.items():
                    if key.startswith(prefixes) and isinstance(view, dict):
                        for fact in ADDED_FACTS:
                            if fact in view:
                                view[fact] = None
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(out)
    return out


def frozen_frame(frame: dict[str, Any]) -> dict[str, Any]:
    return {**frame, "public_input": frozen_view(frame["public_input"])}
