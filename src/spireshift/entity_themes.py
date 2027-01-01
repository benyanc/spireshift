"""main-v35 (docs/entity-learning-v35.md): training games built around one card theme.

A share of a round's training games has one theme each for the whole game. When a card
reward outside fights shows cards of that theme, a coin decides (``entity_policy.Chooser``):
heads, the game takes one of them, picked evenly; tails, the player answers as always. The
recorded probability is that of the whole mixture. Tests never have a theme.

A theme's makers set it up and its payoffs get better with them. The lists are measured from
saved games (the thread "Improve deck building"); nothing here reaches the player's input."""

from __future__ import annotations

import random
import re
import statistics
from collections import Counter
from collections.abc import Iterable, Sequence
from typing import Any

# theme: (makers, payoffs), by card name without the upgrade mark. A card may be both, and may
# belong to two themes.
THEMES: dict[str, tuple[frozenset[str], frozenset[str]]] = {
    "self-damage": (
        frozenset(
            {
                "Bloodletting",
                "Blood Wall",
                "Breakthrough",
                "Hemokinesis",
                "Offering",
                "Brand",
                "Crimson Mantle",
                "Inferno",
            }
        ),
        frozenset({"Rupture", "Inferno", "Spite", "Tear Asunder"}),
    ),
    "block": (
        frozenset(
            {
                "Shrug It Off",
                "Blood Wall",
                "Impervious",
                "Flame Barrier",
                "Taunt",
                "True Grit",
                "Stone Armor",
                "Colossus",
                "Evil Eye",
                "Armaments",
                "Iron Wave",
                "Second Wind",
                "Feel No Pain",
                "Rage",
                "Crimson Mantle",
            }
        ),
        frozenset({"Body Slam", "Barricade", "Juggernaut", "Unmovable"}),
    ),
    "exhaust": (
        frozenset(
            {
                "True Grit",
                "Burning Pact",
                "Second Wind",
                "Brand",
                "Stoke",
                "Fiend Fire",
                "Havoc",
                "Cinder",
                "Thrash",
                "Offering",
                "Tremble",
                "Infernal Blade",
                "Forgotten Ritual",
                "Molten Fist",
                "Shockwave",
                "Impervious",
                "Dominate",
                "Feed",
            }
        ),
        frozenset(
            {
                "Feel No Pain",
                "Dark Embrace",
                "Ashen Strike",
                "Pact's End",
                "Evil Eye",
                "Drum of Battle",
                "Howl from Beyond",
            }
        ),
    ),
}
CARDS = {name: makers | payoffs for name, (makers, payoffs) in THEMES.items()}
PAIR_CAP = 8  # matching pairs counted per deck at most
MATCHING = 2  # pairs from which a deck counts as matching
# How a card reward showing theme cards was answered in a themed game (``facts["theme"]``).
FORCED, OWN = "forced", "own"
TAKE = "Take "


def base_name(name: str) -> str:
    """A card's name without its upgrade mark ("Tremble+" and "Tremble+2": "Tremble")."""
    return re.sub(r"\+\d*$", "", name.strip())


def theme_answers(public: dict[str, Any], theme: str) -> tuple[int, ...]:
    """The answers of a card reward that take one of the theme's cards; none elsewhere."""
    if not theme or public["context"]["interaction"].get("kind") != "card_reward_selection":
        return ()
    labels = [str(c.get("label") or "") for c in public["candidates"]]
    return tuple(
        i
        for i, label in enumerate(labels)
        if label.startswith(TAKE) and base_name(label[len(TAKE) :]) in CARDS[theme]
    )


def reward_key(public: dict[str, Any]) -> str:
    """Which card reward a menu shows: its floor and cards. A reward left and opened again,
    or shown again after a potion, is the same one, and its coin is not tossed twice."""
    run = public["context"]["persistent"]["run"]
    labels = (str(c.get("label") or "") for c in public["candidates"])
    return f"{run['act']}|{run['floor']}|" + "|".join(sorted(x for x in labels if x[:5] == TAKE))


def assign(themes: Sequence[str], share: float, count: int, label: str) -> list[str]:
    """Each game's theme ("": none): ``share`` of the round's games, drawn at random, with the
    themes spread evenly over them."""
    if any(t not in THEMES for t in themes):
        raise ValueError("Declare known card themes")
    out = [""] * count
    wanted = round(share * count) if themes else 0
    rng = random.Random(f"entity-themes-{label}")
    order = rng.sample(list(themes), len(themes))
    for n, i in enumerate(rng.sample(range(count), wanted)):
        out[i] = order[n % len(order)]
    return out


def deck_names(public: dict[str, Any]) -> list[str] | None:
    """The deck a screen shows, as card names; None when it shows none."""
    for read in public["context"].get("reads") or ():
        if read.get("kind") == "run_deck":
            return [str(c.get("name")) for c in (read.get("content") or {}).get("cards") or ()]
    return None


def pairs(deck: Iterable[str], theme: str) -> int:
    """Matching pairs: makers held times payoffs held, a card never paired with itself."""
    makers, payoffs = THEMES[theme]
    held = Counter(base_name(x) for x in deck)
    a, b = sum(held[x] for x in makers), sum(held[x] for x in payoffs)
    return min(PAIR_CAP, a * b - sum(held[x] for x in makers & payoffs))


def picks(result: dict[str, Any]) -> Counter[str]:
    """A game's card rewards showing its theme, by how they were answered."""
    return Counter(
        str(s["facts"]["theme"]) for s in result.get("steps") or () if s["facts"].get("theme")
    )


def matching(results: Sequence[dict[str, Any]], theme: str) -> dict[str, Any]:
    """How far the games' last decks match a theme."""
    counts = [pairs(d, theme) for r in results if (d := r.get("final_deck")) is not None]
    if not counts:
        return {"decks": 0}
    return {
        "decks": len(counts),
        "mean_pairs": round(statistics.fmean(counts), 3),
        "matching_share": round(sum(n >= MATCHING for n in counts) / len(counts), 4),
    }


def theme_report(results: Sequence[dict[str, Any]], themes: Sequence[str]) -> dict[str, Any]:
    """A round's themed games by theme, beside the ordinary games' decks (reports only)."""
    ordinary = [r for r in results if not r.get("theme") and r["status"] != "failed"]
    out: dict[str, Any] = {}
    for theme in themes:
        mine = [r for r in results if r.get("theme") == theme]
        played = [r for r in mine if r["status"] != "failed"]
        floors = [r["maximum_floor"] or 0 for r in played]
        answered = sum((picks(r) for r in played), Counter[str]())
        out[theme] = {
            "games": len(mine),
            "failed": len(mine) - len(played),
            "mean_floor": round(statistics.fmean(floors), 3) if floors else None,
            "act1_clears": sum((r.get("completed_acts") or 0) >= 1 for r in played),
            "act2_clears": sum((r.get("completed_acts") or 0) >= 2 for r in played),
            "wins": sum(r["status"] == "victory" for r in played),
            "forced_picks": answered[FORCED],
            "own_answers": answered[OWN],
            **matching(played, theme),
            "ordinary_games": matching(ordinary, theme),
        }
    return out


def theme_line(report: dict[str, Any]) -> str:
    """The console's line for a round's themed games."""
    parts = [
        f"{name} floor {row['mean_floor']} wins {row['wins']}/{row['games']} "
        f"forced {row['forced_picks']} matching {row.get('matching_share', 0):.0%} "
        f"(ordinary {row['ordinary_games'].get('matching_share', 0):.0%})"
        for name, row in report.items()
    ]
    return "  themes: " + " | ".join(parts)
