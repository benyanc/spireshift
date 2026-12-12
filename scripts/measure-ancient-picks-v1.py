"""Measurement only (docs/entity-learning-v20.md): human win rates for each Ancient pick
(Neow in Act 1, the Ancients of Acts 2 and 3), compared with main-v19's greedy test picks
(dev-ema-r0010 and r0020) and its training picks (rounds 14-23). Nothing feeds training.

Usage: uv run python scripts/measure-ancient-picks-v1.py <spireshift checkout> <output.json>
"""

from __future__ import annotations

import gzip
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from spireshift.entity_human import eligible

ROOT = Path(sys.argv[1])
OUT = Path(sys.argv[2])


def key_of(label: str) -> str:
    return re.sub(r"[^A-Z0-9]+", "_", label.upper().replace("'", "")).strip("_")


# --- humans ---------------------------------------------------------------------------------
offered: Counter[tuple[int, str]] = Counter()
picked: Counter[tuple[int, str]] = Counter()
picked_wins: Counter[tuple[int, str]] = Counter()
offered_not_picked_wins: Counter[tuple[int, str]] = Counter()
runs = runs_a8 = 0
by_asc: dict[int, Counter[str]] = defaultdict(Counter)
picked_a8: Counter[tuple[int, str]] = Counter()
picked_wins_a8: Counter[tuple[int, str]] = Counter()
with gzip.open(ROOT / "artifacts/human-runs/runs-v0.111.0.jsonl.gz", "rt") as handle:
    for line in handle:
        run = json.loads(line)
        if not eligible(run) or len(run.get("acts") or []) != 3:
            continue
        runs += 1
        a8 = run.get("ascension") == 8
        runs_a8 += a8
        win = bool(run.get("win"))
        for act, points in enumerate(run.get("map_point_history") or [], 1):
            for point in points:
                if point.get("map_point_type") != "ancient":
                    continue
                stats = (point.get("player_stats") or [{}])[0]
                choices = stats.get("ancient_choice") or []
                if not choices:
                    continue
                for c in choices:
                    k = (act, str(c.get("TextKey")))
                    offered[k] += 1
                    if c.get("was_chosen"):
                        picked[k] += 1
                        picked_wins[k] += win
                        if a8:
                            picked_a8[k] += 1
                            picked_wins_a8[k] += win
                    else:
                        offered_not_picked_wins[k] += win


# --- main-v19 -------------------------------------------------------------------------------
def v19_menus(path: Path) -> list[tuple[int, list[str], str, bool]]:
    rows = json.loads(gzip.decompress(path.read_bytes()))
    out = []
    for g in rows:
        seen = set()
        for c in g.get("choices") or []:
            if c["kind"] != "event_option" or c["act"] in seen:
                continue
            seen.add(c["act"])
            answers = [a for a in c["answers"] if not a.startswith(("Discard ", "Use "))]
            if len(answers) >= 2 and c["chosen"] in answers:
                out.append((c["act"], answers, c["chosen"], bool(g.get("won"))))
    return out


area = ROOT / "artifacts/entity-learning/main-v19/choice-log"
test = v19_menus(area / "dev-ema-r0020.json.gz") + v19_menus(area / "dev-ema-r0010.json.gz")
train = [m for r in range(14, 24) for m in v19_menus(area / f"r{r:04d}.json.gz")]


def rate(n: int, d: int) -> float | None:
    return round(n / d, 4) if d else None


def human(act: int, label: str) -> dict[str, object]:
    k = (act, key_of(label))
    return {
        "offered": offered[k],
        "picked": picked[k],
        "pick_rate": rate(picked[k], offered[k]),
        "win_when_picked": rate(picked_wins[k], picked[k]),
        "win_when_offered_not_picked": rate(offered_not_picked_wins[k], offered[k] - picked[k]),
    }


MIN_PICKS = 30
report: dict[str, object] = {"human_runs": runs, "human_runs_a8": runs_a8}
for name, menus in (("test", test), ("train", train)):
    rows = []
    gap_total, compared, best_same, missing = 0.0, 0, 0, Counter()
    by_option: dict[tuple[int, str], Counter[str]] = defaultdict(Counter)
    for act, answers, chosen, _won in menus:
        by_option[(act, chosen)]["picked"] += 1
        for a in answers:
            by_option[(act, a)]["offered"] += 1
        known = {
            a: human(act, a)["win_when_picked"]
            for a in answers
            if picked[(act, key_of(a))] >= MIN_PICKS
        }
        for a in answers:
            if offered[(act, key_of(a))] == 0:
                missing[a] += 1
        if chosen in known and len(known) >= 2:
            best = max(known, key=lambda a: known[a])  # type: ignore[arg-type,return-value]
            compared += 1
            best_same += best == chosen
            gap_total += float(known[best]) - float(known[chosen])  # type: ignore[arg-type]
    for (act, option), c in sorted(by_option.items()):
        rows.append(
            {
                "act": act,
                "option": option,
                "v19_offered": c["offered"],
                "v19_picked": c["picked"],
                "v19_pick_rate": rate(c["picked"], c["offered"]),
                **{f"human_{k}": v for k, v in human(act, option).items()},
            }
        )
    report[name] = {
        "menus": len(menus),
        "compared_with_humans": compared,
        "v19_took_humans_best": best_same,
        "mean_win_rate_gap_to_humans_best": round(gap_total / compared, 4) if compared else None,
        "unmatched_labels": dict(missing.most_common(10)),
        "options": rows,
    }
OUT.write_text(json.dumps(report, indent=1))
summary = {
    k: ({x: y for x, y in v.items() if x != "options"} if isinstance(v, dict) else v)
    for k, v in report.items()
}
print(json.dumps(summary, indent=1))
