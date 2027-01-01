"""What an attack would do, and what the enemies are about to do, as plain facts (main-v31).

Game build v68 puts the game's own damage number against each enemy on every attack in hand
(the number the game shows while the card is held over that enemy). This view moves those
numbers to the choice they belong to: "Play Bash on Nibbit" says what one hit does, how
often it hits, the HP Nibbit would lose behind its block, the HP left and whether it dies.
"End turn" and the player's own facts say how much damage the enemies' shown intents add up
to, how much of it passes the block the player has now and the HP that would leave.

Information only. Nothing is ranked, added to or removed from the menu, and every number is
one the game shows or a sum of numbers it shows. A number the game does not fix before the
card is played is left out (random targets, enemies that cap or cancel single hits), and
effects at the end of the turn (more block, burns, poison) are not predicted.
"""

from __future__ import annotations

import re
from typing import Any

KEY = re.compile(r"on_(\d+)_(hit|hits|loss|left)")


def stripped(value: Any) -> Any:
    """``value`` without the per-enemy numbers (the same object when it holds none)."""
    if isinstance(value, dict):
        out = None
        for key, item in value.items():
            if key == "stats" and isinstance(item, dict):
                made: Any = {
                    k: v for k, v in item.items() if k[:3] != "on_" or not KEY.fullmatch(k)
                }
                if len(made) == len(item):
                    continue
            elif isinstance(item, dict | list):
                made = stripped(item)
                if made is item:
                    continue
            else:
                continue
            if out is None:
                out = dict(value)
            out[key] = made
        return value if out is None else out
    if isinstance(value, list):
        made = [stripped(item) if isinstance(item, dict | list) else item for item in value]
        return made if any(a is not b for a, b in zip(made, value, strict=True)) else value
    return value


def numbers(subject: dict[str, Any]) -> dict[int, dict[str, int]]:
    """The per-enemy numbers on a card in hand, by the enemy's place in the fight."""
    found: dict[int, dict[str, int]] = {}
    views = (subject.get("properties") or {}).get("public_card_views") or {}
    for view in views.values():
        for key, amount in (view.get("stats") or {}).items():
            match = KEY.fullmatch(key)
            if match:
                found.setdefault(int(match[1]), {})[match[2]] = amount
    return found


def slot(entity: Any) -> int | None:
    return entity.get("public_slot") if isinstance(entity, dict) else None


def attack_preview(
    candidate: dict[str, Any], enemies: list[dict[str, Any]]
) -> dict[str, Any] | None:
    """What playing this card would do to the enemy it is aimed at, or to all of them."""
    if candidate.get("verb") != "play":
        return None
    found = numbers(candidate.get("subject") or {})
    if not found:
        return None
    for place, one in found.items():
        # The game's order of enemies must be the screen's, or a number is another enemy's.
        if place >= len(enemies) or (
            "left" in one and one["left"] + one["loss"] != enemies[place]["hp"]
        ):
            raise ValueError("A damage number does not belong to the enemy it names")
    aims = [a.get("entity") for a in candidate.get("arguments") or [] if a.get("role") == "target"]
    if aims:
        places = [i for i, e in enumerate(enemies) if slot(e.get("entity_id")) == slot(aims[0])]
        if len(places) != 1 or places[0] not in found:
            return None
        one = found[places[0]]
        shown: dict[str, Any] = {"hit": one["hit"]}
        if "hits" in one:
            shown["hits"] = one["hits"]
        if "left" in one:
            shown |= {"hp_loss": one["loss"], "kills": one["left"] == 0, "hp_left": one["left"]}
        return shown
    every = list(found.values())
    shown = {}
    for name in ("hit", "hits"):
        amounts = {one.get(name) for one in every}
        if len(amounts) == 1 and None not in amounts:
            shown[name] = every[0][name]
    if all("left" in one for one in every):
        shown["all_hp_loss"] = sum(one["loss"] for one in every)
        shown["all_kills"] = sum(one["left"] == 0 for one in every)
    return shown or None


def incoming(public: dict[str, Any], enemies: list[dict[str, Any]], block: int) -> dict[str, Any]:
    """The damage in the enemies' shown intents, and what the block held now leaves of it."""
    damage = sum(
        intent.get("total_damage", intent.get("damage")) or 0
        for enemy in enemies
        for intent in enemy.get("intents") or []
    )
    hp = public["context"]["persistent"]["player"]["hp"]
    passes = max(damage - block, 0)
    return {
        "incoming_damage": damage,
        "after_block": passes,
        "hp_after": max(hp - passes, 0),
        "would_die": passes >= hp,
    }


def damage_view(frame: dict[str, Any]) -> dict[str, Any]:
    """The frame with these facts added (the frame itself is unchanged)."""
    public = frame["public_input"]
    interaction = public["context"]["interaction"]
    fight = (interaction.get("content") or {}).get("context") or {}
    shown = stripped(public)
    if fight.get("kind") != "combat" or not isinstance(fight.get("enemies"), list):
        return frame if shown is public else {**frame, "public_input": shown}
    enemies = fight["enemies"]
    ahead = incoming(public, enemies, (fight.get("player") or {}).get("block") or 0)
    candidates = []
    for before, after in zip(public["candidates"], shown["candidates"], strict=True):
        preview = ahead if before.get("verb") == "end_turn" else attack_preview(before, enemies)
        candidates.append(after if preview is None else {**after, "preview": preview})
    # The same facts beside the player's own block, for every other choice to weigh.
    context = shown["context"]
    content = context["interaction"]["content"]
    here = {**content["context"], "player": {**content["context"]["player"], "ahead": ahead}}
    seen = {**context["interaction"], "content": {**content, "context": here}}
    return {
        **frame,
        "public_input": {
            **shown,
            "context": {**context, "interaction": seen},
            "candidates": candidates,
        },
    }
