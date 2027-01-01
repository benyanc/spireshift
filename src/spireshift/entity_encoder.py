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
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Any

import numpy as np
from numpy.typing import NDArray

ENCODER_ID = "entity-public-items-v1"
TABLE_BITS = 16
TABLE_ROWS = 1 << TABLE_BITS
SLOT_ROWS = 1024
# main-v31: facts added after a player was trained (entity_damage) have table rows of their
# own after the hashed ones. They start at zero, so the player starts out playing exactly as
# before, and count ``FACT_WEIGHT`` times, so it can learn them in rounds rather than days.
FACT_ROWS = 1 << 13
FACT_PREFIX = "fact:"
FACT_WEIGHT = 4.0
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
    first = int.from_bytes(digest[:4], "little")
    second = int.from_bytes(digest[4:], "little")
    if text.startswith(FACT_PREFIX):
        return TABLE_ROWS + first % FACT_ROWS, TABLE_ROWS + second % FACT_ROWS
    return first % TABLE_ROWS, second % TABLE_ROWS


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


ENCODED_ARRAYS = (
    "token_index",
    "table_row",
    "weight",
    "own_slot",
    "owner_slot",
    "reference_token",
    "reference_slot",
)


@dataclass(frozen=True)
class Packed:
    """One decision's encoding stored in about a third of the memory, exactly recoverable.

    Rows are grouped by token, so ``token_index`` is kept as a row count per token;
    the hashed table rows fit 16 bits (``TABLE_ROWS`` is 2**16) and the few rows past them
    (main-v31's added facts, ``FACT_ROWS``) are kept as 16-bit offsets with their places in
    ``high``; a decision uses few distinct weights, so each is kept as an 8-bit code into
    its own float32 table. ``encoded`` rebuilds the identical arrays. A
    decision that does not fit this layout is kept whole in ``raw``.
    """

    raw: Encoded | None
    state_tokens: int = 0
    action_tokens: int = 0
    rows_per_token: NDArray[np.uint16] | None = None
    table_row: NDArray[np.uint16] | None = None
    weight_table: NDArray[np.float32] | None = None
    weight_code: NDArray[np.uint8] | None = None
    small: tuple[NDArray[np.int32], ...] = ()
    high: NDArray[np.int32] | None = None  # places in ``table_row`` that count from TABLE_ROWS

    @property
    def answers(self) -> int:
        """How many answers the menu offers, without rebuilding the encoding."""
        return self.action_tokens if self.raw is None else self.raw.action_tokens

    def encoded(self) -> Encoded:
        if self.raw is not None:
            return self.raw
        assert self.rows_per_token is not None and self.table_row is not None
        assert self.weight_table is not None and self.weight_code is not None
        tokens = self.state_tokens + self.action_tokens
        own, owner, reference_token, reference_slot = self.small
        table_row = self.table_row.astype(np.int32)
        if self.high is not None:
            table_row[self.high] += TABLE_ROWS
        return Encoded(
            self.state_tokens,
            self.action_tokens,
            np.repeat(np.arange(tokens, dtype=np.int32), self.rows_per_token.astype(np.int64)),
            table_row,
            self.weight_table[self.weight_code],
            own,
            owner,
            reference_token,
            reference_slot,
        )

    def same(self, other: Encoded | Packed) -> bool:
        theirs = other.encoded() if isinstance(other, Packed) else other
        return self.encoded().same(theirs)


def pack_encoded(encoded: Encoded | Packed) -> Packed:
    """The compact form of one decision's encoding; checked to rebuild exactly.

    main-v31 and main-v32 kept about two decisions in three whole, because their added facts
    use rows past 16 bits; one saved that way is made compact here too."""
    if isinstance(encoded, Packed):
        if encoded.raw is None:
            return encoded
        whole, encoded = encoded, encoded.raw
    else:
        whole = Packed(encoded)
    tokens = encoded.state_tokens + encoded.action_tokens
    index = encoded.token_index
    if (
        index.dtype != np.int32
        or encoded.table_row.dtype != np.int32
        or encoded.weight.dtype != np.float32
        or (index.size and (index.min() < 0 or index.max() >= tokens))
        or (index.size > 1 and bool(np.any(np.diff(index) < 0)))
        or (
            encoded.table_row.size
            and (encoded.table_row.min() < 0 or encoded.table_row.max() >= 2 * TABLE_ROWS)
        )
    ):
        return whole
    counts = np.bincount(index, minlength=tokens)
    table, code = np.unique(encoded.weight, return_inverse=True)
    if counts.size and counts.max() > 0xFFFF or table.size > 256:
        return whole
    high = np.flatnonzero(encoded.table_row >= TABLE_ROWS).astype(np.int32)
    packed = Packed(
        None,
        encoded.state_tokens,
        encoded.action_tokens,
        counts.astype(np.uint16),
        (encoded.table_row % TABLE_ROWS).astype(np.uint16),
        table.astype(np.float32),
        code.reshape(-1).astype(np.uint8),
        (encoded.own_slot, encoded.owner_slot, encoded.reference_token, encoded.reference_slot),
        high if high.size else None,
    )
    rebuilt = packed.encoded()
    for name in ENCODED_ARRAYS:
        mine, theirs = getattr(rebuilt, name), getattr(encoded, name)
        # Byte for byte, so even a -0.0 weight could never come back as 0.0.
        if mine.dtype != theirs.dtype or mine.shape != theirs.shape:
            return whole
        if mine.tobytes() != theirs.tobytes():
            return whole
    return packed


PACKED_ARRAYS = ("rows_per_token", "table_row", "weight_table", "weight_code")


def side_by_side(items: list[Packed]) -> list[Packed]:
    """The same encodings with their small arrays in one block of memory (main-v40).

    A round keeps about 200,000 encodings of ten small arrays each, made between far more
    memory that is soon let go of. Spread out, they kept about as much again from being
    given back; together, the memory around them is free. Every value is the same."""
    rows = [
        [] if p.raw is not None else [getattr(p, k) for k in PACKED_ARRAYS] + [*p.small, p.high]
        for p in items
    ]
    block = np.empty(sum(-(-a.nbytes // 8) * 8 for r in rows for a in r if a is not None), np.uint8)
    at = 0
    out: list[Packed] = []
    for packed, row in zip(items, rows, strict=True):
        if not row:
            out.append(packed)
            continue
        moved: list[Any] = []
        for a in row:
            if a is None:
                moved.append(None)
                continue
            here = block[at : at + a.nbytes].view(a.dtype)
            here[:] = a
            at += -(-a.nbytes // 8) * 8
            moved.append(here)
        small = tuple(moved[len(PACKED_ARRAYS) : -1])
        named = dict(zip(PACKED_ARRAYS, moved, strict=False))
        out.append(replace(packed, **named, small=small, high=moved[-1]))
    return out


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


ENCODER_V2 = "entity-public-items-v2"
ENCODER_V3 = "entity-public-items-v3"  # main-v12: v2 without copied target statuses
ENCODERS = (ENCODER_ID, ENCODER_V2, ENCODER_V3)


def encoder_for(name: str) -> Callable[[dict[str, Any]], Encoded]:
    """The encode function a model was declared with (v1 here, v2 in entity_encoder_v2)."""
    if name == ENCODER_ID:
        return encode
    if name == ENCODER_V2:
        from spireshift.entity_encoder_v2 import encode as encode_v2

        return encode_v2
    if name == ENCODER_V3:
        from spireshift.entity_encoder_v2 import encode_v3

        return encode_v3
    raise ValueError(f"Unknown entity encoder: {name}")
