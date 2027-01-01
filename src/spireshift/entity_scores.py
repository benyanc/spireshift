"""main-v36 (docs/entity-learning-v36.md): card rewards taught by the critic's forecast for
every offered card, not only for the one taken.

After main-v35's round 50 the critic had begun to see that matching cards are worth more, and
its opinion of an offered card agreed with what then happened in Act 1 and leaned the right
way in Act 2 (not in Act 3). The player's picks still ignored the deck: a game tries one
answer per reward, and the luck of the rest of the game buries the little that answer added.

For a card reward the next map screen shows the deck with the chosen card in it. Here that
screen is asked again with every other offered card in its place (and with none, for Skip):
nothing else on it changes, so the forecasts differ by the card alone. The update then pulls
the player's odds toward the answers the critic prefers (``wanted``), a bounded step a round.

Training only: no forecast is read while a game is played, and the player answers alone. A
card's text as a deck shows it is taken from this round's own decks (``learn_cards``)."""

from __future__ import annotations

import copy
import json
import math
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from torch import Tensor

from spireshift.entity_themes import TAKE

if TYPE_CHECKING:
    from spireshift.entity_encoder import Encoded
    from spireshift.entity_ppo import Prepared, Settings

KIND = "card_reward_selection"
SKIP = "Skip"
WITHIN = 12  # choices after the reward in which the next map screen must come
CHUNK = 1024  # edited screens read and forecast at once
STEP = 1.0  # the most one answer's odds are pulled in one round (in log-probability)
NEW_SLOT = 399  # the public slot of the card put in place of the chosen one


def shown_deck(public: dict[str, Any]) -> dict[str, Any] | None:
    for read in public["context"]["reads"]:
        if read["kind"] == "run_deck":
            content: dict[str, Any] = read["content"]
            return content
    return None


def learn_cards(library: dict[str, Any], deck: dict[str, Any]) -> None:
    """Keep one plain copy (no enchantment) of every card a deck shows, by its full name."""
    for card in deck["cards"]:
        if card["name"] not in library and not card.get("existing_enchantment"):
            library[card["name"]] = {k: v for k, v in card.items() if k != "entity_id"}


def rewards_of(episode: dict[str, Any], last_act: int) -> list[tuple[int, int]]:
    """The game's card rewards that can be scored: (reward, next map screen), as step
    numbers. A reward left and opened again counts at its last answer only: until then the
    map screen's deck does not say what the earlier answer led to."""
    steps = episode["steps"]
    facts = [s["facts"] for s in steps]
    found: dict[tuple[int, Any], tuple[int, int]] = {}
    for t, here in enumerate(facts):
        if (
            here.get("kind") != KIND
            or here.get("in_fight")
            or len(steps[t]["factors"]) != 1
            or not isinstance(here.get("act"), int)
            or here["act"] > last_act
        ):
            continue
        for u in range(t + 1, min(t + 1 + WITHIN, len(steps))):
            if facts[u].get("in_fight"):
                break
            if facts[u].get("kind") == "map_navigation" and len(steps[u]["factors"]) == 1:
                offered = offers(steps[t]["factors"][0][0])
                found[(u, offered)] = (t, u)
                break
    return sorted(found.values())


def offers(blob: bytes) -> tuple[str, ...]:
    """A menu's answers by name."""
    from spireshift.entity_policy import unpack

    return tuple(str(c.get("label") or "") for c in unpack(blob)["candidates"])


def without(cards: Sequence[dict[str, Any]], name: str) -> list[dict[str, Any]] | None:
    """The deck without its newest copy of ``name``; None if it holds none."""
    at = [i for i, c in enumerate(cards) if c["name"] == name]
    return None if not at else [c for i, c in enumerate(cards) if i != at[-1]]


def variants(
    public: dict[str, Any], labels: Sequence[str], action: int, library: dict[str, Any]
) -> list[tuple[int, dict[str, Any]]] | None:
    """The map screen as it would be after each Take or Skip answer: (answer, screen).

    None when the reward cannot be compared: another kind of answer was given, the chosen
    card is not in the deck, or an offered card's text is not known yet."""
    deck = shown_deck(public)
    answers = [i for i, x in enumerate(labels) if x == SKIP or x.startswith(TAKE)]
    if deck is None or action not in answers or len(answers) < 2:
        return None
    names = {i: labels[i][len(TAKE) :] for i in answers if labels[i] != SKIP}
    if any(name not in library for name in names.values()):
        return None
    cards = deck["cards"]
    rest = cards if action not in names else without(cards, names[action])
    if rest is None:
        return None
    out = []
    for i in answers:
        held = list(rest)
        if i in names:
            held.append({**library[names[i]], "entity_id": {"public_slot": NEW_SLOT}})
        screen = copy.copy(public)
        screen["context"] = {
            **public["context"],
            "reads": [
                {**r, "content": {**deck, "cards": held, "card_count": len(held)}}
                if r["kind"] == "run_deck"
                else r
                for r in public["context"]["reads"]
            ],
        }
        out.append((i, screen))
    return out


def score_rewards(
    games: Sequence[tuple[Sequence[Prepared], dict[str, Any]]],
    value_of: Callable[[list[Encoded]], list[float]],
    encoder: Callable[[dict[str, Any]], Encoded],
    library: dict[str, Any],
    last_act: int,
) -> dict[str, Any]:
    """Give every scorable card reward of these full games the critic's forecast after each
    of its answers (``Prepared.scores``); how many were scored, for the record."""
    from spireshift.entity_policy import unpack

    # The map screens stay packed: a round's thousands of them unpacked would fill a gigabyte.
    rows: list[tuple[Prepared, bytes, tuple[str, ...], int]] = []
    for steps, episode in games:
        for t, u in rewards_of(episode, last_act):
            blob, action = episode["steps"][t]["factors"][0]
            screen = episode["steps"][u]["factors"][0][0]
            deck = shown_deck(unpack(screen))
            if deck is None:
                continue
            learn_cards(library, deck)
            rows.append((steps[t], screen, offers(blob), int(action)))
    waiting: list[tuple[int, int]] = []
    screens: list[Encoded] = []
    found: dict[int, dict[int, float]] = {}
    unknown = 0

    def read() -> None:
        for (n, answer), value in zip(waiting, value_of(screens), strict=True):
            found.setdefault(n, {})[answer] = float(value)
        waiting.clear()
        screens.clear()

    for n, (_, screen, labels, action) in enumerate(rows):
        made = variants(unpack(screen), labels, action, library)
        if made is None:
            unknown += 1
            continue
        for answer, edited in made:
            waiting.append((n, answer))
            screens.append(encoder(edited))
        if len(screens) >= CHUNK:
            read()
    if screens:
        read()
    spreads, favourite = [], 0
    for n, values in found.items():
        step, _, labels, action = rows[n]
        step.scores = tuple(sorted(values.items()))
        spreads.append(max(values.values()) - min(values.values()))
        favourite += max(values, key=lambda k: values[k]) == action
    return {
        "rewards": len(rows),
        "scored": len(found),
        "left_out": unknown,
        "forecasts": sum(len(v) for v in found.values()),
        "cards_known": len(library),
        "mean_spread": round(float(np.mean(spreads)), 5) if spreads else None,
        "forecast_favourite_taken": round(favourite / len(found), 4) if found else None,
    }


def wanted(logs: np.ndarray, scores: Sequence[tuple[int, float]], temperature: float) -> np.ndarray:
    """The odds the update pulls a card reward's answers toward, as shares of what the scored
    answers have together (0 for the others). ``logs``: the menu's log-probabilities when the
    update began. An answer the critic puts ``temperature`` above the player's own average is
    to become e times likelier against the rest, and at most ``STEP`` is asked for at once."""
    at = [i for i, _ in scores]
    values = np.array([v for _, v in scores], dtype=float)
    start = np.asarray(logs, dtype=float)[at]
    now = np.exp(start - start.max())
    now /= now.sum()
    push = np.clip((values - float(now @ values)) / temperature, -STEP, STEP)
    aim = now * np.exp(push)
    out = np.zeros(len(logs), dtype=np.float32)
    out[at] = aim / aim.sum()
    return out


def score_terms(logs: Tensor, target: Tensor) -> Tensor:
    """Per menu: how far its scored answers' odds, among themselves, are from the wanted ones
    (the wanted ones' KL divergence from the player's). 0 for a row without a target."""
    asked = target > 0
    low = torch.finfo(logs.dtype).min
    among = torch.where(asked, logs, torch.full_like(logs, low))
    total = torch.logsumexp(among, -1, keepdim=True)
    own = torch.where(asked, logs - total, torch.zeros_like(logs))
    aim = torch.where(asked, target, torch.ones_like(target)).log()
    return torch.where(asked, target * (aim - own), torch.zeros_like(logs)).sum(-1)


def targets_of(
    steps: Sequence[Prepared], menus: Sequence[np.ndarray | None], settings: Settings
) -> list[np.ndarray | None]:
    """Every step's wanted odds (``wanted``); None where nothing was scored."""
    if not settings.score_weight:
        return [None] * len(steps)
    return [
        wanted(row, step.scores, settings.score_temperature)
        if step.scores and row is not None
        else None
        for step, row in zip(steps, menus, strict=True)
    ]


def score_report(menus: Sequence[np.ndarray | None], steps: Sequence[Prepared]) -> dict[str, Any]:
    """Before the update: how often the player's favourite answer is the critic's, and the
    forecast its own answers give up against the critic's favourites, per reward."""
    same, given_up = [], []
    for row, step in zip(menus, steps, strict=True):
        if row is None or not step.scores:
            continue
        at = [i for i, _ in step.scores]
        values = np.array([v for _, v in step.scores])
        own = np.exp(row[at] - row[at].max())
        own /= own.sum()
        same.append(int(own.argmax()) == int(values.argmax()))
        given_up.append(float(values.max() - own @ values))
    if not same:
        return {"rewards": 0}
    return {
        "rewards": len(same),
        "same_favourite": round(float(np.mean(same)), 4),
        "forecast_given_up": round(math.fsum(given_up) / len(given_up), 5),
    }


def load_library(path: Path) -> dict[str, Any]:
    found: dict[str, Any] = json.loads(path.read_text()) if path.exists() else {}
    return found
