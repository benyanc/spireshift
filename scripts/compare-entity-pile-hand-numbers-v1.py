"""Why pile card numbers and hand card numbers differ on the same fight screen.

Usage: compare-entity-pile-hand-numbers-v1.py SCREENS_DIR [EXAMPLES]
(SCREENS_DIR is a ``screens-<weights>`` folder written by ``entity_training screens``.)

For every combat screen, a draw, discard or exhaust pile card is compared with a hand
card of the same kind (definition, upgraded, cost, enchantment), as the screens
summary's ``pile_numbers_against_hand`` does. Read-only. Prints, for disagreements:
counts by card and by which number differs, and examples with both descriptions, so
one can see whether the pile numbers match what the pile description itself says.
"""

from __future__ import annotations

import base64
import collections
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from spireshift.entity_policy import unpack  # noqa: E402


def numbers(card: dict[str, Any]) -> Any:
    views = [card, *(card.get("public_card_views") or {}).values()]
    return next((v["stats"] for v in views if isinstance(v, dict) and v.get("stats")), None)


def description(card: dict[str, Any]) -> Any:
    views = [card, *(card.get("public_card_views") or {}).values()]
    return next(
        (v["description"] for v in views if isinstance(v, dict) and v.get("description")), None
    )


def key(card: dict[str, Any]) -> str:
    return json.dumps(
        [card.get(k) for k in ("definition_id", "is_upgraded", "cost", "existing_enchantment")]
    )


def main() -> None:
    folder = Path(sys.argv[1])
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else 25
    tally: collections.Counter[str] = collections.Counter()
    by_card: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
    by_var: collections.Counter[str] = collections.Counter()
    examples: list[dict[str, Any]] = []
    for path in sorted(folder.glob("game-*.json")):
        game = json.loads(path.read_text())
        for step, row in enumerate(game.get("trace", [])):
            if "public" not in row:
                continue
            public = unpack(base64.b64decode(row["public"]))
            interaction = public["context"]["interaction"]
            if interaction["kind"] != "combat_turn":
                continue
            player = interaction.get("content", {}).get("context", {}).get("player", {})
            hand: dict[str, dict[str, Any]] = {}
            for card in player.get("hand", []):
                if isinstance(card, dict) and numbers(card) is not None:
                    hand.setdefault(key(card), card)
            for read in public["context"].get("reads", []):
                body = read.get("content", {})
                if body.get("kind") != "combat_piles":
                    continue
                for zone in body.get("zones", []):
                    for card in zone.get("cards", []):
                        if not isinstance(card, dict) or numbers(card) is None:
                            continue
                        twin = hand.get(key(card))
                        if twin is None:
                            continue
                        name = str(card.get("name"))
                        pile, held = numbers(card), numbers(twin)
                        tally["compared"] += 1
                        by_card[name]["compared"] += 1
                        if pile == held:
                            tally["agree"] += 1
                            by_card[name]["agree"] += 1
                            continue
                        diff = sorted(
                            k for k in set(pile) | set(held) if pile.get(k) != held.get(k)
                        )
                        for k in diff:
                            by_var[f"{name}: {k}"] += 1
                        tally[f"zone {zone.get('zone')} disagree"] += 1
                        if len(examples) < limit:
                            examples.append(
                                {
                                    "game": path.name,
                                    "step": step,
                                    "card": name,
                                    "zone": zone.get("zone"),
                                    "pile_numbers": pile,
                                    "hand_numbers": held,
                                    "pile_description": description(card),
                                    "hand_description": description(twin),
                                    "player_powers": player.get("powers"),
                                }
                            )
    print(json.dumps({"tally": dict(tally)}, indent=1))
    print(json.dumps({"by_card": {k: dict(v) for k, v in sorted(by_card.items())}}, indent=1))
    print(json.dumps({"differing_numbers": dict(by_var.most_common(40))}, indent=1))
    print(json.dumps({"examples": examples}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
