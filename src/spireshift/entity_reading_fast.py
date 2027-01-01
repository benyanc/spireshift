"""The same reading of a screen, with less bookkeeping (main-v40, game speedups v4).

Three exact replacements on the path every played choice takes:

* ``encode_v3_fast``: encoder v3's arrays (entity_encoder_v2), byte for byte. What one field
  adds to a token is remembered by (key, value), because a screen repeats most of the last
  one's fields; the type of a value is looked at once.
* ``validate_fast``: ``engine_neural.validate_public_input``'s checks, with the forbidden
  names put together once rather than once a field.
* ``collate_one``: ``entity_model.collate`` for one decision, without rounding the table rows
  and links up to a fixed size. Only an accelerator gains from the rounding; the extra rows
  have no weight, and the positions (which could change a last digit) keep their rounding.

Nothing here decides anything. ``same_reading`` is the check that the results are identical.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Any

import numpy as np
import torch

from spireshift import engine_neural
from spireshift.engine_neural import INPUT_SCHEMA, METADATA
from spireshift.engine_run import PRIVATE_FIELDS
from spireshift.entity_encoder import (
    MAX_ACTION_TOKENS,
    MAX_ATTRIBUTES_PER_TOKEN,
    MAX_STATE_TOKENS,
    SKIP_KEYS,
    SLOT_ROWS,
    TAG_KEYS,
    Encoded,
    Token,
    rows,
)
from spireshift.entity_encoder_v2 import Builder, card_views, encode_v3, is_identity, positions_of
from spireshift.entity_model import Batch, collate
from spireshift.entity_policy import Player

Facts = tuple[tuple[str, float], ...]
FORBIDDEN = frozenset(PRIVATE_FIELDS | METADATA)
HANDLES = ("entity_id", "entity_ids", "referent_id", "referent_ids")
PLAIN = Builder()


def noted(key: str, value: Any) -> Facts:
    """What encoder v3 adds to a token for one plain value (a fresh token, so no cap)."""
    made = Token("", [], references=[])
    Builder.fold(PLAIN, made, value, key, None, "")
    return tuple(made.attributes)


@lru_cache(maxsize=1 << 16)
def text_facts(key: str, value: str) -> Facts:
    return noted(key, value)


@lru_cache(maxsize=1 << 16)
def whole_facts(key: str, value: int) -> Facts:
    return noted(key, value)


@lru_cache(maxsize=1 << 12)
def flag_facts(key: str, value: bool | None) -> Facts:
    return noted(key, value)


@lru_cache(maxsize=1 << 12)
def count_fact(key: str, count: int) -> tuple[str, float]:
    return f"{key}#n", math.log1p(count)


@lru_cache(maxsize=1 << 14)
def joined(key: str, name: str) -> str:
    name = "view" if ":/" in name else name
    return f"{key}/{name}" if key else name


@lru_cache(maxsize=1 << 12)
def holds_views(key: str) -> bool:
    return key.rsplit("/", 1)[-1] == "public_card_views"


class FastBuilder(Builder):
    """``Builder`` (version 3) with ``fold`` reading each value's type once."""

    def fold(
        self, token: Token, value: Any, key: str, owner: int | None, path: str, nested: bool = False
    ) -> None:
        kind = type(value)
        if kind is str:
            found = text_facts(key, value)
        elif kind is int:
            found = whole_facts(key, value)
        elif kind is bool or value is None:
            found = flag_facts(key, value)
        elif kind is dict:
            self.fold_dict(token, value, key, owner, path, nested)
            return
        elif kind is list:
            self.fold_list(token, value, key, owner, path, nested)
            return
        else:  # a fraction: too many of them to remember, and -0.0 is not 0.0
            super().fold(token, value, key, owner, path, nested)
            return
        attributes = token.attributes
        room = MAX_ATTRIBUTES_PER_TOKEN - len(attributes)
        if room >= len(found):
            attributes.extend(found)
        elif room > 0:
            attributes.extend(found[:room])

    def fold_dict(
        self,
        token: Token,
        value: dict[str, Any],
        key: str,
        owner: int | None,
        path: str,
        nested: bool,
    ) -> None:
        if len(value) == 1 and "public_slot" in value:
            slot = value["public_slot"]
            if type(slot) is int and slot >= 0:
                if key in ("entity_id", "player_entity_id") and token.own_slot is None:
                    token.own_slot = slot
                else:
                    self.link(token, key, slot)
                return
        if holds_views(key):
            value = card_views(value)
        for name in sorted(value):
            if name in SKIP_KEYS:
                continue
            item = value[name]
            if name == "public_slot" and type(item) is int and item >= 0:
                if token.own_slot != item:
                    self.link(token, joined(key, name), item)
                continue
            self.fold(token, item, joined(key, name), owner, path, nested)

    def fold_list(
        self, token: Token, value: list[Any], key: str, owner: int | None, path: str, nested: bool
    ) -> None:
        if any(type(item) is dict and is_identity(item) for item in value):
            # Items of their own: the encoder's own rules (they come back here field by field).
            super().fold(token, value, key, owner, path, nested)
            return
        token.add(*count_fact(key, len(value)))
        records = sum(type(item) is dict for item in value)
        for item in value:
            if type(item) is not dict:
                self.fold(token, item, key, owner, path, nested)
                continue
            if nested and not self.split and key.count("/") > 2:
                continue
            tag = next((str(item[k]) for k in TAG_KEYS if isinstance(item.get(k), str)), "")
            if self.place(token, key, item):
                item = {k: v for k, v in item.items() if k not in ("row", "col")}
            elif records > 1:
                self.summary(token, key, item)
            self.fold(token, item, key, owner, f"{path}:{tag}" if tag else path, nested)


def encode_v3_fast(public: dict[str, Any]) -> Encoded:
    """``encode_v3(public)``, the same arrays."""
    candidates = public["candidates"]
    if not candidates:
        raise ValueError("Never encode an empty public menu")
    if len(candidates) > MAX_ACTION_TOKENS:
        raise ValueError("Public menu exceeds the declared action capacity")
    context = public["context"]
    positions = positions_of(context)
    state = FastBuilder(positions=positions, version=3)
    state.section(context.get("interaction", {}), "interaction")
    state.section(context.get("persistent", {}), "persistent")
    for read in context.get("reads", []):
        content = read.get("content", {})
        state.section(content, f"read/{content.get('kind', read.get('kind', 'unknown'))}")
    menu = FastBuilder(split=False, positions=positions, version=3)
    for candidate in candidates:
        action = menu.action(candidate)
        subject = candidate.get("subject") or {}
        if type(subject.get("public_slot")) is int:
            assert action.references is not None
            action.references.append(subject["public_slot"])
    tokens = state.tokens[:MAX_STATE_TOKENS]
    if len(menu.tokens) != len(candidates):
        raise ValueError("Every candidate must map to exactly one action token")
    every = tokens + menu.tokens
    pairs = [rows(text) for token in every for text, _ in token.attributes]
    weights = [amount for token in every for _, amount in token.attributes]
    counts = [2 * len(token.attributes) for token in every]
    links = [token.references or () for token in every]
    places = np.arange(len(every), dtype=np.int32)
    return Encoded(
        len(tokens),
        len(menu.tokens),
        np.repeat(places, counts),
        np.asarray(pairs, dtype=np.int32).reshape(-1),
        np.repeat(np.asarray(weights, dtype=np.float32), 2),
        np.asarray([-1 if t.own_slot is None else t.own_slot % SLOT_ROWS for t in every], np.int32),
        np.asarray(
            [-1 if t.owner_slot is None else t.owner_slot % SLOT_ROWS for t in every], np.int32
        ),
        np.repeat(places, [len(x) for x in links]),
        np.asarray([slot % SLOT_ROWS for x in links for slot in x], dtype=np.int32),
    )


@lru_cache(maxsize=1 << 12)
def names_handles(key: str) -> bool:
    return key.endswith(HANDLES)


def unresolved(pointer: Any) -> bool:
    return pointer is not None and (
        type(pointer) is not dict
        or len(pointer) != 1
        or type(pointer.get("public_slot")) is not int
        or pointer["public_slot"] < 0
    )


def validate_fast(value: dict[str, Any]) -> None:
    """``validate_public_input(value)``: the same screens pass and the same ones fail.

    A screen this pass does not accept outright goes to the original check, which names
    the problem (or accepts a value of an unusual type)."""
    if not plainly_valid(value):
        engine_neural.validate_public_input(value)


def plainly_valid(value: dict[str, Any]) -> bool:
    if (
        set(value) != {"schema_version", "context", "candidates"}
        or value["schema_version"] != INPUT_SCHEMA
        or type(value["context"]) is not dict
        or type(value["candidates"]) is not list
    ):
        return False
    waiting: list[Any] = [value]
    while waiting:
        here = waiting.pop()
        if type(here) is dict:
            if not FORBIDDEN.isdisjoint(here):
                return False
            for name, item in here.items():
                if names_handles(name) and (
                    any(map(unresolved, item)) if type(item) is list else unresolved(item)
                ):
                    return False
                kind = type(item)
                if kind is dict or kind is list:
                    waiting.append(item)
                elif kind is float:
                    if not math.isfinite(item):
                        return False
                elif kind is not str and kind is not int and kind is not bool and item is not None:
                    return False
        else:
            for item in here:
                kind = type(item)
                if kind is dict or kind is list:
                    waiting.append(item)
                elif kind is float:
                    if not math.isfinite(item):
                        return False
                elif kind is not str and kind is not int and kind is not bool and item is not None:
                    return False
    return True


def collate_one(item: Encoded) -> Batch:
    """``collate([item])`` without the padding rows and links past the decision's own."""
    return collate([item], row_step=1, reference_step=1)


class QuickPlayer(Player):
    """``player`` (the same module, not a copy) behind the three replacements above."""

    def __init__(self, player: Player) -> None:
        if player.encode is not encode_v3:
            raise ValueError("The faster reading is encoder v3's")
        self.module, self.model_id = player.module, player.model_id
        self.greedy, self.encode = player.greedy, encode_v3_fast

    def score(self, encoded: Encoded) -> tuple[list[float], list[float]]:
        with torch.inference_mode():
            logits, values = self.module(collate_one(encoded))
        return logits[0].tolist(), values[0].tolist()

    def validate(self, public: dict[str, Any]) -> None:
        validate_fast(public)


def same_reading(public: dict[str, Any]) -> bool:
    """Whether the fast reading of this screen is the original's, byte for byte."""
    old, new = encode_v3(public), encode_v3_fast(public)
    return (old.state_tokens, old.action_tokens) == (new.state_tokens, new.action_tokens) and all(
        (a := getattr(old, name)).dtype == (b := getattr(new, name)).dtype
        and a.shape == b.shape
        and a.tobytes() == b.tobytes()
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
