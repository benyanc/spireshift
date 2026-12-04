"""Read a public decision as a set of game items instead of one hashed vector.

Every list item that carries a game identity (``definition_id``) or a public
slot (``entity_id``) becomes its own token: each card in the hand, draw,
discard and exhaust piles and the run deck, each enemy, power, relic, potion,
map node, shop item and offered card. Dicts that are not list items, such as
the player, the run summary and each read's content, also become tokens.
Nested values without their own identity (an enemy's intents, a map node's
children, a card's display view) are folded into their owner's token. Each
legal candidate becomes one action token.

A token is a bag of attributes. A text, boolean or null value becomes
``key=value``. A number becomes ``key#bucket`` plus the key scaled by the
number, so the model sees both the exact small value and its size. Keys keep
their field names but drop list positions, so "Bash" means the same thing in
the hand, the draw pile and the deck. Attributes go into a large table through
two independent hashes, so two different facts almost never share both rows.

Public slots are per-run handles. They are kept as references (own slot,
referenced slots), which the model matches with fixed random vectors, never as
meaningful numbers. The player-visible ``referents`` list repeats facts that
the context and candidates already carry, so it is skipped. Only public input
is read; nothing here sees hidden or native-only state.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
from numpy.typing import NDArray

ENCODER_ID = "entity-public-items-v1"
TABLE_BITS = 16
TABLE_ROWS = 1 << TABLE_BITS
SLOT_ROWS = 1024
MAX_STATE_TOKENS = 384
MAX_ACTION_TOKENS = 1024  # card-selection menus reach 327 combinations
MAX_ATTRIBUTES_PER_TOKEN = 96
SKIP_KEYS = frozenset({"referents", "completeness", "capabilities", "sources", "input_layout"})
IDENTITY_KEYS = ("definition_id", "entity_id", "player_entity_id")
TAG_KEYS = ("zone", "kind", "role")


@lru_cache(maxsize=1 << 18)
def rows(text: str) -> tuple[int, int]:
    """Two independent table rows for one attribute string."""
    digest = hashlib.blake2b(text.encode(), digest_size=8).digest()
    first = int.from_bytes(digest[:4], "little") % TABLE_ROWS
    second = int.from_bytes(digest[4:], "little") % TABLE_ROWS
    return first, second


def bucket(value: float) -> str:
    if value == int(value) and -20 <= value <= 120:
        return str(int(value))
    sign = "-" if value < 0 else ""
    return f"{sign}e{int(math.log2(abs(value) + 1))}"


def numeric(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)) and math.isfinite(value):
        return float(value)
    if isinstance(value, str) and value.isdigit() and len(value) < 7:
        return float(value)
    return None


def clean_key(key: str) -> str:
    # Card-view owners spell their source path ("interaction:/context/player/hand/*").
    return "view" if ":/" in key else key


def slot_of(value: Any) -> int | None:
    if isinstance(value, dict) and set(value) == {"public_slot"}:
        slot = value["public_slot"]
        if type(slot) is int and slot >= 0:
            return slot
    return None


@dataclass
class Token:
    kind: str
    attributes: list[tuple[str, float]]
    own_slot: int | None = None
    owner_slot: int | None = None
    references: list[int] | None = None

    def add(self, text: str, weight: float = 1.0) -> None:
        if len(self.attributes) < MAX_ATTRIBUTES_PER_TOKEN:
            self.attributes.append((text, weight))


@dataclass(frozen=True)
class Encoded:
    """Flat arrays for one decision; compact, picklable and cheap to batch."""

    state_tokens: int
    action_tokens: int
    # One row per (token, table row, weight), grouped by token: state first, then actions.
    token_index: NDArray[np.int32]
    table_row: NDArray[np.int32]
    weight: NDArray[np.float32]
    own_slot: NDArray[np.int32]  # per token, -1 when none
    owner_slot: NDArray[np.int32]  # per token, -1 when none
    reference_token: NDArray[np.int32]
    reference_slot: NDArray[np.int32]

    def same(self, other: Encoded) -> bool:
        return (self.state_tokens, self.action_tokens) == (
            other.state_tokens,
            other.action_tokens,
        ) and all(
            np.array_equal(getattr(self, name), getattr(other, name))
            for name in (
                "token_index",
                "table_row",
                "weight",
                "own_slot",
                "owner_slot",
                "reference_token",
                "reference_slot",
            )
        )


def is_identity(value: dict[str, Any]) -> bool:
    return any(key in value for key in IDENTITY_KEYS)


class Builder:
    def __init__(self, split: bool = True) -> None:
        self.tokens: list[Token] = []
        # Candidates fold everything into one action token; the state splits items.
        self.split = split

    def token(self, kind: str, owner: int | None) -> Token:
        made = Token(kind, [], owner_slot=owner, references=[])
        self.tokens.append(made)
        made.add("@" + kind)
        return made

    def fold(self, token: Token, value: Any, key: str, owner: int | None, path: str) -> None:
        """Add one field's value to ``token``; identity list items become their own tokens."""
        slot = slot_of(value)
        if slot is not None:
            if key in ("entity_id", "player_entity_id") and token.own_slot is None:
                token.own_slot = slot
            else:
                assert token.references is not None
                token.references.append(slot)
                token.add(f"{key}@ref")
            return
        if isinstance(value, dict):
            for name, item in sorted(value.items()):
                if name in SKIP_KEYS:
                    continue
                self.fold(token, item, f"{key}/{clean_key(name)}" if key else name, owner, path)
            return
        if isinstance(value, list):
            token.add(f"{key}#n", math.log1p(len(value)))
            for item in value:
                if self.split and isinstance(item, dict) and is_identity(item):
                    here = token.own_slot if token.own_slot is not None else owner
                    self.item(item, f"{path}/{key}[]", here)
                elif isinstance(item, dict):
                    # A grouping dict (a pile zone, a reward group) tags its items' kind.
                    tag = next((str(item[k]) for k in TAG_KEYS if isinstance(item.get(k), str)), "")
                    self.fold(token, item, key, owner, f"{path}:{tag}" if tag else path)
                else:
                    self.fold(token, item, key, owner, path)
            return
        number = numeric(value)
        if number is not None:
            token.add(f"{key}#{bucket(number)}")
            token.add(f"{key}#x", math.asinh(number) / 3)
        elif value is None:
            token.add(f"{key}=null")
        else:
            text = str(value)
            token.add(f"{key}={text[:160]}")

    def item(self, value: dict[str, Any], kind: str, owner: int | None) -> Token:
        made = self.token(kind, owner)
        for name, item in sorted(value.items()):
            if name in SKIP_KEYS:
                continue
            self.fold(made, item, clean_key(name), owner, kind)
        return made

    def section(self, value: dict[str, Any], kind: str) -> None:
        """A plain dict section: scalars go on one token, child dicts split by name."""
        here = self.token(kind, None)
        for name, item in sorted(value.items()):
            if name in SKIP_KEYS:
                continue
            key = clean_key(name)
            if isinstance(item, dict) and slot_of(item) is None and not is_identity(item):
                self.section(item, f"{kind}/{key}")
            elif isinstance(item, dict):
                self.item(item, f"{kind}/{key}", None)
            else:
                self.fold(here, item, key, None, kind)


def encode(public: dict[str, Any]) -> Encoded:
    """Tokens for one public decision. Raise when the menu cannot be read whole."""
    context, candidates = public["context"], public["candidates"]
    if not candidates:
        raise ValueError("Never encode an empty public menu")
    if len(candidates) > MAX_ACTION_TOKENS:
        raise ValueError("Public menu exceeds the declared action capacity")
    state = Builder()
    state.section(context.get("interaction", {}), "interaction")
    state.section(context.get("persistent", {}), "persistent")
    for read in context.get("reads", []):
        content = read.get("content", {})
        state.section(content, f"read/{content.get('kind', read.get('kind', 'unknown'))}")
    # Bound the state, keeping the earliest (current interaction and player) tokens.
    tokens = state.tokens[:MAX_STATE_TOKENS]
    actions = Builder(split=False)
    for candidate in candidates:
        action = actions.token("candidate", None)
        for name, item in sorted(candidate.items()):
            actions.fold(action, item, clean_key(name), None, "candidate")
        subject = candidate.get("subject") or {}
        if type(subject.get("public_slot")) is int:
            assert action.references is not None
            action.references.append(subject["public_slot"])
    action_tokens = actions.tokens
    if len(action_tokens) != len(candidates):
        raise ValueError("Every candidate must map to exactly one action token")
    every = tokens + action_tokens
    token_index: list[int] = []
    table_row: list[int] = []
    weight: list[float] = []
    reference_token: list[int] = []
    reference_slot: list[int] = []
    for index, token in enumerate(every):
        for text, amount in token.attributes:
            for row in rows(text):
                token_index.append(index)
                table_row.append(row)
                weight.append(amount)
        for slot in token.references or []:
            reference_token.append(index)
            reference_slot.append(slot % SLOT_ROWS)
    return Encoded(
        len(tokens),
        len(action_tokens),
        np.asarray(token_index, dtype=np.int32),
        np.asarray(table_row, dtype=np.int32),
        np.asarray(weight, dtype=np.float32),
        np.asarray([-1 if t.own_slot is None else t.own_slot % SLOT_ROWS for t in every], np.int32),
        np.asarray(
            [-1 if t.owner_slot is None else t.owner_slot % SLOT_ROWS for t in every], np.int32
        ),
        np.asarray(reference_token, dtype=np.int32),
        np.asarray(reference_slot, dtype=np.int32),
    )
