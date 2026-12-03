"""Compare a saved game's live screens with offline v3 and v4 replays of the same raw states.

Usage: compare-entity-projection-v1.py public-observations.jsonl.gz v3.jsonl v4.jsonl
(the replays come from scripts/replay-entity-projection-v1.mjs). Checks that the v3
replay equals what the live run saved, that v4 changes nothing but the run deck, and
that every v4 deck card carries exactly the game's own numbers and upgrade preview.
"""

from __future__ import annotations

import collections
import gzip
import json
import re
import sys
from typing import Any


def load(path: str) -> dict[int, dict[str, Any]]:
    with open(path) as handle:
        return {row["index"]: row for row in map(json.loads, handle)}


def diffs(a: Any, b: Any, path: str = "") -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    if a == b:
        return out
    if isinstance(a, dict) and isinstance(b, dict):
        for key in sorted(set(a) | set(b)):
            if key not in a:
                out.append(("added", f"{path}/{key}"))
            elif key not in b:
                out.append(("removed", f"{path}/{key}"))
            else:
                out += diffs(a[key], b[key], f"{path}/{key}")
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            out += diffs(x, y, f"{path}[{i}]")
    else:
        out.append(("changed", path))
    return out


def card_key(name: Any, upgraded: bool, stats: Any, preview: Any) -> str:
    return json.dumps([name, upgraded, stats, preview], sort_keys=True)


def main() -> None:
    observations, v3_path, v4_path = sys.argv[1:4]
    v3, v4 = load(v3_path), load(v4_path)
    stats: collections.Counter[str] = collections.Counter()
    kinds: collections.Counter[tuple[Any, ...]] = collections.Counter()
    deck_cards = deck_numbered = 0
    with gzip.open(observations, "rt") as handle:
        for line in handle:
            seen = json.loads(line)
            a, b = v3.get(seen["index"]), v4.get(seen["index"])
            if a is None or a["matched"] is None or b is None or b["matched"] is None:
                stats["not_replayed"] += 1
                continue
            stats["screens"] += 1
            stats["v3_snapshot_equal_live"] += (
                dict(seen["snapshot"], observed_at=None) == a["snapshot"]
            )
            live = {r["read_id"]: [r["content"], r["completeness"]] for r in seen["reads"]}
            old = {
                r["descriptor"]["read_id"]: [r["content"], r["completeness"]] for r in a["reads"]
            }
            new = {
                r["descriptor"]["read_id"]: [r["content"], r["completeness"]] for r in b["reads"]
            }
            stats["v3_reads_equal_live"] += live == old
            stats["v4_snapshot_equal_v3"] += a["snapshot"] == b["snapshot"]
            for kind, where in diffs(a["snapshot"], b["snapshot"]):
                kinds[("snapshot", kind, re.sub(r"\[\d+\]", "[]", where))] += 1
            for rid in set(old) | set(new):
                place = (old.get(rid) or new[rid])[0].get("kind")
                for kind, where in diffs(old.get(rid), new.get(rid)):
                    kinds[(place, kind, re.sub(r"\[\d+\]", "[]", where))] += 1
            deck = next((c for c, _ in new.values() if c.get("kind") == "run_deck"), None)
            raw = b["raw"].get("player", {}).get("deck")
            if deck is None or raw is None:
                continue
            mine = collections.Counter(
                card_key(
                    c["name"],
                    c["is_upgraded"],
                    c.get("stats", "MISSING"),
                    c.get("after_upgrade", "MISSING"),
                )
                for c in deck["cards"]
            )
            game = collections.Counter(
                card_key(
                    c["name"],
                    c.get("is_upgraded") is True or c.get("upgraded") is True,
                    c.get("stats"),
                    c.get("after_upgrade"),
                )
                for c in raw
            )
            stats["deck_screens"] += 1
            stats["deck_numbers_match_game"] += mine == game
            deck_cards += len(deck["cards"])
            deck_numbered += sum(c.get("stats") is not None for c in deck["cards"])
    print(json.dumps({**stats, "deck_cards": deck_cards, "deck_cards_with_numbers": deck_numbered}))
    print("v4 vs v3 differences (where, kind, path): count")
    for key, count in kinds.most_common(30):
        print(" ", count, key)


if __name__ == "__main__":
    main()
