"""Check that entity_frozen_view gives back the frozen model input on saved screens.

Usage: check-entity-frozen-view-v1.py SRC_DIR pairs.jsonl [...]
(pairs from convert-entity-projection-pairs-v1.mjs or convert-entity-simulated-pairs-v1.mjs:
``live`` is what the frozen setup showed, ``v4`` the newer input). Reports, per screen
kind, how many screens differ before the view and how many the view returns exactly.
"""

from __future__ import annotations

import collections
import json
import sys

sys.path.insert(0, sys.argv[1])

from spireshift.entity_frozen_view import frozen_view  # noqa: E402


def main() -> None:
    tally: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
    for path in sys.argv[2:]:
        with open(path) as handle:
            for line in handle:
                pair = json.loads(line)
                if "error" in pair or pair.get("v4") is None:
                    tally["(not converted)"]["screens"] += 1
                    continue
                kind = pair["live"]["context"]["interaction"]["kind"]
                row = tally[kind]
                row["screens"] += 1
                row["newer_differs"] += pair["v4"] != pair["live"]
                row["view_equals_frozen"] += frozen_view(pair["v4"]) == pair["live"]
                row["view_of_frozen_unchanged"] += frozen_view(pair["live"]) == pair["live"]
    print(json.dumps({k: dict(v) for k, v in sorted(tally.items())}, indent=1))


if __name__ == "__main__":
    main()
