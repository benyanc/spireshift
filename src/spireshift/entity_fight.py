"""Whether a decision belongs to a fight, as each plan declares it (``fight_rule``).

The first rule (``native_lookahead_diagnostic_v1.fight_step``, every plan up to main-v28)
starts a fight at its first turn. A choice the fight itself asks for before that turn (the
Toolbox's free card, Gambling Chip's redraw, an innate card's pick) was therefore counted as
outside the fight: main-v28's round 11 had 126 such choices in 17 of its 384 games (0.2% of
its choices outside fights). Their credit reached across the whole game instead of the fight,
their HP change was not the fight's, and practice of a boss that opens with one began after it.

``combat_owner_v1`` (main-v29) also counts a choice as inside the fight when the game says the
fight owns it (the public context's ``owner_kind`` "combat"). In those 384 games it moves
exactly those 126 choices and no other. It changes which menus carry the remembered act map
(entity_map shows it outside fights only), so it needs its own version.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

Where = tuple[int, int, str]
Step = Callable[[dict[str, Any], bool, Where | None], tuple[bool, Where]]
COMBAT_OWNER = "combat_owner_v1"

# main-v30: a boss that comes back with more HP after its HP runs out: its public id, and
# each form's max HP at Ascension 8, in order. In about 900 of main-v29's games no other
# elite or boss changed its max HP during a fight.
FORMS: dict[str, tuple[int, ...]] = {"TEST_SUBJECT": (111, 212, 313)}
ALL_FORMS = "all_forms_v1"


def standing_hp(public: dict[str, Any]) -> int:
    """main-v30: the enemies' HP still to remove at a combat turn: what they show, plus the
    whole HP of every form a boss still has to come (``FORMS``). Until main-v29 a loss to
    Test Subject counted only the form on the screen, so its second form (212 HP) made a
    fight that had removed 111 HP look worse than no damage at all. A form whose max HP is
    not a listed one counts as shown."""
    from spireshift.native_fight_curriculum_v1 import enemy_hp

    total = enemy_hp(public)
    enemies = public["context"]["interaction"]["content"]["context"].get("enemies", [])
    for enemy in enemies:
        forms = FORMS.get(str(enemy.get("definition_id")), ())
        if enemy.get("max_hp") in forms:
            total += sum(forms[forms.index(enemy["max_hp"]) + 1 :])
    return total


def hp_rule(name: str | None) -> Callable[[dict[str, Any]], int]:
    """How a fight's enemy HP is counted, as a plan declares it (``enemy_hp_rule``)."""
    if name is None:
        from spireshift.native_fight_curriculum_v1 import enemy_hp

        return enemy_hp
    if name == ALL_FORMS:
        return standing_hp
    raise ValueError(f"Unknown enemy HP rule: {name}")


def owned_fight_step(
    public: dict[str, Any], in_fight: bool, current: Where | None
) -> tuple[bool, Where]:
    """``fight_step``, or a choice the fight owns before its first turn."""
    from spireshift.native_lookahead_diagnostic_v1 import fight_step

    inside, here = fight_step(public, in_fight, current)
    content = public["context"]["interaction"].get("content") or {}
    context = content.get("context") or {}
    return inside or context.get("owner_kind") == "combat", here


def fight_rule(name: str | None) -> Step:
    """The declared rule: None is the first one."""
    if name is None:
        from spireshift.native_lookahead_diagnostic_v1 import fight_step

        return fight_step
    if name == COMBAT_OWNER:
        return owned_fight_step
    raise ValueError(f"Unknown fight rule: {name}")
