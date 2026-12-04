"""Encode live and v4 model inputs with the entity encoder and report what changes.

Usage: encode-entity-projection-pairs-v1.py SRC_DIR pairs.jsonl
(pairs come from scripts/convert-entity-projection-pairs-v1.mjs). Reports whether the
token layout is unchanged, which tokens gain attributes, and whether any state or
attribute cap is reached.
"""

from __future__ import annotations

import collections
import json
import sys
from typing import Any

sys.path.insert(0, sys.argv[1])

from spireshift.entity_encoder import (  # noqa: E402
    MAX_ATTRIBUTES_PER_TOKEN,
    MAX_STATE_TOKENS,
    Builder,
    Token,
    encode,
)


def state_tokens(public: dict[str, Any]) -> list[Token]:
    builder, context = Builder(), public["context"]
    builder.section(context.get("interaction", {}), "interaction")
    builder.section(context.get("persistent", {}), "persistent")
    for read in context.get("reads", []):
        content = read.get("content", {})
        builder.section(content, f"read/{content.get('kind', read.get('kind', 'unknown'))}")
    return builder.tokens


def main() -> None:
    stats: collections.Counter[str] = collections.Counter()
    gained: collections.Counter[str] = collections.Counter()
    dropped: collections.Counter[str] = collections.Counter()
    caps: collections.Counter[str] = collections.Counter()
    largest = 0
    with open(sys.argv[2]) as handle:
        for line in handle:
            pair = json.loads(line)
            if "error" in pair or pair.get("v4") is None:
                stats["not_converted"] += 1
                continue
            stats["screens"] += 1
            live, new = state_tokens(pair["live"]), state_tokens(pair["v4"])
            stats["same_token_kinds"] += [t.kind for t in live] == [t.kind for t in new]
            caps["live_over_state_cap"] += len(live) > MAX_STATE_TOKENS
            caps["v4_over_state_cap"] += len(new) > MAX_STATE_TOKENS
            largest = max(largest, len(new))
            for a, b in zip(live, new, strict=False):
                old = [text for text, _ in a.attributes]
                now = [text for text, _ in b.attributes]
                caps["v4_tokens_at_attribute_cap"] += len(now) >= MAX_ATTRIBUTES_PER_TOKEN
                if old != now:
                    stats[f"changed {a.kind}"] += 1
                    gained.update(t.split("#")[0].split("=")[0] for t in now if t not in old)
                    dropped.update(t for t in old if t not in now)
            encode(pair["v4"])
            stats["v4_encodes"] += 1
    print(json.dumps({**stats, **caps, "largest_state": largest}))
    print("attributes replaced:", dict(dropped.most_common(5)))
    print("attributes gained:", dict(gained.most_common(25)))


if __name__ == "__main__":
    main()
