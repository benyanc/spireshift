"""Entity encoder v2: the v1 item reading, with the gaps found on real screens closed.

docs/entity-adapter-check-v1.md compared what the game sends with what v1 makes of it,
on 1,805 saved main-v7 screens and 2,725 saved raw game states. v1 loses or blurs
facts in six places; v2 changes exactly those and reads everything else as v1 does
(same table, same slot vectors, same caps, so a v1-trained model loads unchanged):

1. **Actions keep their name.** An action token holds at most 96 facts. v1 folded every
   field alphabetically, so "Use <potion>" on oneself (the player argument carries the
   whole hand) and multi-card "Confirm" overflowed and lost verb, label and subject.
   v2 reads ``verb``, ``label`` and ``subject`` first, and inside an action an item that
   has its own public slot nested in an argument (a hand card inside the player) becomes
   a slot link, not a full copy: its facts are already on its own state token.
2. **A read that is itself one item stays one item.** v1 split each per-card detail read
   (``surface_card``) into about seven tokens with no link to the card. v2 reads such a
   read as one item token that owns the card's slot.
3. **Public slots are links only.** v1 read ``public_slot`` keys beside other fields as
   numbers (``subject/public_slot#51``). v2 turns every public slot into a slot link.
4. **Numbers above 120 stay readable.** v1 had exact tokens only from -20 to 120, then
   log2 buckets (128-255 one bucket). v2 adds a tens bucket (``#d15`` = 150-159) and a
   linear size (value / 1000) for numbers outside that range.
5. **Sentences generalize and their numbers are read as numbers.** v1 kept each text as
   one label, so "Deal 6 damage." and "Deal 9 damage." were unrelated, and numbers
   written only in text ("Lose 8 HP", "9 Gold") were opaque. v2 reads a text with digits
   as its pattern (``description~=Lose # HP.``) plus each number in order
   (``description/n0#8``). Identifiers (``*_id``, ``text_key``) are kept whole.
6. **Grouped facts keep their pairing.** v1 merged a list of plain records (intents,
   map children, tooltips) into one bag, losing which value went with which. v2 also
   adds one short summary per record (``children{}=col:3|point_type:elite|row:2``), and
   a record that names a map position (``row`` and ``col``) of a node shown on screen
   links to that node's slot, so the map is a graph of links.

Only public input is read, as in v1. The token layout and caps are unchanged.
"""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np

from spireshift.entity_encoder import (
    FACT_PREFIX,
    FACT_WEIGHT,
    IDENTITY_KEYS,
    MAX_ACTION_TOKENS,
    MAX_ATTRIBUTES_PER_TOKEN,
    MAX_STATE_TOKENS,
    SKIP_KEYS,
    SLOT_ROWS,
    TAG_KEYS,
    Encoded,
    Token,
    clean_key,
    rows,
    slot_of,
)

ENCODER_ID = "entity-public-items-v2"
# An action reads these first, so the cap can never cut what the action is.
ACTION_FIRST = ("verb", "label", "subject")
# v3 also reads the two history flags before the subject: a long subject (an event
# option's tooltips) can never push them past the cap.
ACTION_FIRST_V3 = ("verb", "label", "history", "subject")
# main-v31: the facts entity_damage adds: what a choice would do ("preview") and what the
# enemies intend ("ahead", with the player's own facts in a fight).
FACT_KEYS = ("preview", "ahead")
DIGITS = re.compile(r"-?\d+(?:\.\d+)?")
SUMMARY_TEXT = 24  # longest text kept in a record summary
MAX_TEXT_NUMBERS = 8


def bucket(value: float) -> list[str]:
    if value == int(value) and -20 <= value <= 120:
        return [str(int(value))]
    sign = "-" if value < 0 else ""
    out = [f"{sign}e{int(math.log2(abs(value) + 1))}"]
    if value == int(value) and abs(value) < 10_000:
        out.append(f"{sign}d{int(abs(value)) // 10}")
    return out


def numeric(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)) and math.isfinite(value):
        return float(value)
    if isinstance(value, str) and re.fullmatch(r"-?\d{1,6}", value):
        return float(value)
    return None


def whole_text(key: str) -> bool:
    last = key.rsplit("/", 1)[-1]
    return last.endswith("_id") or last in ("text_key", "kind", "zone", "role")


def card_views(views: dict[str, Any]) -> dict[str, Any]:
    """A card's views under one name; a view equal to an earlier one is read once.

    The same card can be shown by the surface and by a detail read
    (``interaction:/surface/cards/*`` and ``read:surface_card:``) with the same facts.
    Different views stay apart (``view``, ``view2``, ...) in a stable order."""
    out: dict[str, Any] = {}
    seen: list[Any] = []
    for name in sorted(views, key=lambda n: (not n.startswith("interaction:"), n)):
        if views[name] in seen:
            continue
        seen.append(views[name])
        out["view" if len(out) == 0 else f"view{len(out) + 1}"] = views[name]
    return out


def is_identity(value: dict[str, Any]) -> bool:
    return any(key in value for key in IDENTITY_KEYS)


class Builder:
    def __init__(
        self,
        split: bool = True,
        positions: dict[tuple[int, int], int] | None = None,
        version: int = 2,
    ):
        self.tokens: list[Token] = []
        self.split = split  # actions fold everything into one token
        self.positions = positions or {}
        self.version = version

    def token(self, kind: str, owner: int | None) -> Token:
        made = Token(kind, [], owner_slot=owner, references=[])
        self.tokens.append(made)
        made.add("@" + kind)
        return made

    def link(self, token: Token, key: str, slot: int) -> None:
        assert token.references is not None
        token.references.append(slot)
        token.add(f"{key}@ref")

    def number(self, token: Token, key: str, number: float) -> None:
        for name in bucket(number):
            token.add(f"{key}#{name}")
        token.add(f"{key}#x", math.asinh(number) / 3)
        if not -20 <= number <= 120:
            token.add(f"{key}#l", number / 1000)

    def text(self, token: Token, key: str, text: str) -> None:
        found = DIGITS.findall(text)
        if not found or whole_text(key):
            token.add(f"{key}={text[:160]}")
            return
        token.add(f"{key}~={DIGITS.sub('#', text)[:160]}")
        for i, raw in enumerate(found[:MAX_TEXT_NUMBERS]):
            # Exact token(s) only: the text's numbers are usually also a field of their own.
            for name in bucket(float(raw)):
                token.add(f"{key}/n{i}#{name}")

    def summary(self, token: Token, key: str, record: dict[str, Any]) -> None:
        parts = []
        for name, value in sorted(record.items()):
            if isinstance(value, bool) or value is None:
                parts.append(f"{name}:{value}")
            elif isinstance(value, (int, float)):
                parts.append(f"{name}:{value:g}")
            elif isinstance(value, str) and len(value) <= SUMMARY_TEXT:
                parts.append(f"{name}:{value}")
        if parts:
            token.add(f"{key}{{}}=" + "|".join(parts))

    def place(self, token: Token, key: str, record: dict[str, Any]) -> bool:
        row, col = record.get("row"), record.get("col")
        if type(row) is int and type(col) is int and (row, col) in self.positions:
            self.link(token, f"{key}/at", self.positions[(row, col)])
            return True
        return False

    def fold(
        self, token: Token, value: Any, key: str, owner: int | None, path: str, nested: bool = False
    ) -> None:
        """Add one field's value to ``token``; identity list items become their own tokens."""
        slot = slot_of(value)
        if slot is not None:
            if key in ("entity_id", "player_entity_id") and token.own_slot is None:
                token.own_slot = slot
            else:
                self.link(token, key, slot)
            return
        if isinstance(value, dict):
            if key.rsplit("/", 1)[-1] == "public_card_views":
                value = card_views(value)
            for name, item in sorted(value.items()):
                if name in SKIP_KEYS:
                    continue
                name = clean_key(name)
                if name == "public_slot" and type(item) is int and item >= 0:
                    # A slot beside other fields (an action's subject, an argument entity).
                    if token.own_slot != item:
                        self.link(token, f"{key}/public_slot" if key else "public_slot", item)
                    continue
                here = f"{key}/{name}" if key else name
                self.fold(token, item, here, owner, path, nested)
            return
        if isinstance(value, list):
            token.add(f"{key}#n", math.log1p(len(value)))
            records = [x for x in value if isinstance(x, dict) and not is_identity(x)]
            for item in value:
                if isinstance(item, dict) and is_identity(item):
                    if self.split:
                        parent = token.own_slot if token.own_slot is not None else owner
                        self.item(item, f"{path}/{key}[]", parent)
                    elif nested:
                        if self.version >= 3 and key.count("/") > 2:
                            # v3: the items an argument entity holds (a player's hand cards,
                            # relics and potions, a creature's statuses and powers) are on
                            # that entity's state token, which the action links to; the
                            # action keeps their count. v2 added a link per item and copied
                            # statuses whole, so a targeted action could pass the 96-fact
                            # cap and lose its last facts (its target role and history).
                            continue
                        # Inside an action, an item nested in an argument is a link only.
                        slot = slot_of(item.get("entity_id")) or slot_of(
                            item.get("player_entity_id")
                        )
                        if slot is not None:
                            self.link(token, key, slot)
                        else:
                            self.fold(token, item, key, owner, path, nested)
                    else:
                        self.fold(token, item, key, owner, path, True)
                elif isinstance(item, dict):
                    if nested and not self.split and key.count("/") > 2:
                        # Records inside an argument entity (its intents, statuses) are on
                        # that entity's own state token, which the action links to.
                        continue
                    tag = next((str(item[k]) for k in TAG_KEYS if isinstance(item.get(k), str)), "")
                    if self.place(token, key, item):
                        # Linked to the node at that position: the link says where it is.
                        item = {k: v for k, v in item.items() if k not in ("row", "col")}
                    elif len(records) > 1:
                        self.summary(token, key, item)
                    self.fold(token, item, key, owner, f"{path}:{tag}" if tag else path, nested)
                else:
                    self.fold(token, item, key, owner, path, nested)
            return
        number = numeric(value)
        if number is not None:
            self.number(token, key, number)
        elif value is None:
            token.add(f"{key}=null")
        else:
            self.text(token, key, str(value))

    def facts(self, token: Token, value: dict[str, Any]) -> None:
        """Added facts, in rows of their own; they never push an older fact past the cap."""
        for key in FACT_KEYS:
            if key in value:
                apart = Token(token.kind, [])
                self.fold(apart, value[key], FACT_PREFIX + key, None, token.kind)
                token.attributes += [(name, FACT_WEIGHT * w) for name, w in apart.attributes]

    def item(self, value: dict[str, Any], kind: str, owner: int | None) -> Token:
        made = self.token(kind, owner)
        for name, item in sorted(value.items()):
            if name in SKIP_KEYS or name in FACT_KEYS:
                continue
            self.fold(made, item, clean_key(name), owner, kind)
        self.facts(made, value)
        return made

    def section(self, value: dict[str, Any], kind: str) -> None:
        """A plain dict section: scalars go on one token, child dicts split by name."""
        if is_identity(value):
            self.item(value, kind, None)
            return
        here = self.token(kind, None)
        self.place(here, "position", value)
        for name, item in sorted(value.items()):
            if name in SKIP_KEYS or name in FACT_KEYS:
                continue
            key = clean_key(name)
            if isinstance(item, dict) and slot_of(item) is None and not is_identity(item):
                self.section(item, f"{kind}/{key}")
            elif isinstance(item, dict) and slot_of(item) is None:
                self.item(item, f"{kind}/{key}", None)
            else:
                self.fold(here, item, key, None, kind)
        self.facts(here, value)

    def action(self, candidate: dict[str, Any]) -> Token:
        made = self.token("candidate", None)
        first = ACTION_FIRST_V3 if self.version >= 3 else ACTION_FIRST
        names = [n for n in first if n in candidate]
        names += sorted(n for n in candidate if n not in first and n not in FACT_KEYS)
        for name in names:
            # Items with their own slot nested in an action are links to their state token.
            self.fold(made, candidate[name], clean_key(name), None, "candidate", True)
        self.facts(made, candidate)
        return made


def positions_of(context: dict[str, Any]) -> dict[tuple[int, int], int]:
    """Map positions (row, col) of the nodes shown on screen, to their public slots."""
    found: dict[tuple[int, int], int] = {}

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            row, col, slot = node.get("row"), node.get("col"), slot_of(node.get("entity_id"))
            if type(row) is int and type(col) is int and slot is not None:
                found.setdefault((row, col), slot)
            for name, value in node.items():
                if name not in SKIP_KEYS:
                    walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(context.get("interaction", {}))
    return found


def state_tokens(public: dict[str, Any], version: int = 2) -> list[Token]:
    context = public["context"]
    state = Builder(positions=positions_of(context), version=version)
    state.section(context.get("interaction", {}), "interaction")
    state.section(context.get("persistent", {}), "persistent")
    for read in context.get("reads", []):
        content = read.get("content", {})
        state.section(content, f"read/{content.get('kind', read.get('kind', 'unknown'))}")
    return state.tokens


def action_tokens(public: dict[str, Any], version: int = 2) -> list[Token]:
    actions = Builder(split=False, positions=positions_of(public["context"]), version=version)
    for candidate in public["candidates"]:
        action = actions.action(candidate)
        subject = candidate.get("subject") or {}
        if type(subject.get("public_slot")) is int:
            assert action.references is not None
            action.references.append(subject["public_slot"])
    return actions.tokens


def encode(public: dict[str, Any], version: int = 2) -> Encoded:
    """Tokens for one public decision. Raise when the menu cannot be read whole."""
    candidates = public["candidates"]
    if not candidates:
        raise ValueError("Never encode an empty public menu")
    if len(candidates) > MAX_ACTION_TOKENS:
        raise ValueError("Public menu exceeds the declared action capacity")
    tokens = state_tokens(public, version)[:MAX_STATE_TOKENS]
    actions = action_tokens(public, version)
    if len(actions) != len(candidates):
        raise ValueError("Every candidate must map to exactly one action token")
    every = tokens + actions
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
        len(actions),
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


def encode_v3(public: dict[str, Any]) -> Encoded:
    """Encoder v3 (main-v12): v2 with an argument entity's statuses linked, not copied."""
    return encode(public, 3)


assert MAX_ATTRIBUTES_PER_TOKEN == 96  # same caps as v1, so v1-trained weights load
