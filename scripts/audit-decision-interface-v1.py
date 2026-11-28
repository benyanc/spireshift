"""Saved-only decision-interface audit of sealed native journals.

Reads sealed ``shared-public.jsonl.gz`` journals (cells with ``done.json``) and
reports invariant checks that fail-closed execution and native/official pairing
cannot see: menu/state consistency, sentinel values, single-option decisions,
whether displayed intents predict the HP actually lost, where runs end, and how
well the exact final actor encoding carries key combat quantities. It launches
no game, changes no state file and writes only under ``--out``.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

SENTINEL = 100_000
HAND_VIEW = "interaction:/context/player/hand/*"


def journals(root: Path, pattern: str) -> list[Path]:
    return [p for p in sorted(root.glob(pattern)) if (p.parent / "done.json").exists()]


def rows(path: Path) -> Any:
    with gzip.open(path, "rt") as stream:
        for line in stream:
            yield json.loads(line)


def combat(public: dict[str, Any]) -> dict[str, Any]:
    return public["context"]["interaction"]["content"]["context"]


def incoming(context: dict[str, Any]) -> float:
    """Total announced attack damage, counting multi-hit labels such as 5x2."""
    total = 0.0
    for enemy in context["enemies"]:
        for intent in enemy.get("intents", []):
            damage = intent.get("damage")
            if intent.get("type") not in {"Attack", "DeathBlow"} or not isinstance(
                damage, (int, float)
            ):
                continue
            hits = re.fullmatch(r"(\d+)x(\d+)", intent.get("label") or "")
            if hits and damage == int(hits.group(1)):
                total += damage * int(hits.group(2))
            else:
                total += damage
    return total


def encounter(context: dict[str, Any]) -> str:
    return "+".join(sorted({e["definition_id"] for e in context["enemies"]}))


def walk(value: Any, path: str, out: dict[str, list[float]]) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            walk(item, f"{path}/{key}", out)
    elif isinstance(value, list):
        for item in value:
            walk(item, f"{path}/*", out)
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        lo, hi, n = out.get(path, (value, value, 0))
        out[path] = [min(lo, value), max(hi, value), n + 1]


def scan(paths: list[Path]) -> dict[str, Any]:
    families: Counter[str] = Counter()
    single: Counter[str] = Counter()
    deliveries: Counter[str] = Counter()
    consistency: Counter[str] = Counter()
    missing: Counter[str] = Counter()
    numeric: dict[str, list[float]] = {}
    sentinel_examples: dict[str, str] = {}
    damage: Counter[str] = Counter()
    damage_by: dict[str, Counter[str]] = defaultdict(Counter)
    deaths: Counter[str] = Counter()
    death_types: Counter[str] = Counter()
    final_acts: Counter[int] = Counter()
    decisions: list[int] = []
    digest = hashlib.sha256()
    for path in paths:
        digest.update(str(path).encode())
        frame: dict[str, Any] | None = None
        pending: tuple[dict[str, Any], dict[str, Any]] | None = None
        last: tuple[str, str] | None = None
        count = 0
        for row in rows(path):
            if row["kind"] in {"policy_input", "final_observation"}:
                frame = row["frame"]
                public = frame["public_input"]
                for name in public["context"]["persistent"]["completeness"]["missing"]:
                    missing[name] += 1
                if row["kind"] == "final_observation":
                    final_acts[public["context"]["persistent"]["run"]["act"]] += 1
                    continue
                family = frame["source_family"]
                families[family] += 1
                single[family] += len(public["candidates"]) == 1
                before = {k: v[2] for k, v in numeric.items()}
                walk(public["context"], "ctx", numeric)
                walk(public["candidates"], "cand", numeric)
                for key, (lo, hi, n) in numeric.items():
                    if (
                        max(abs(lo), abs(hi)) >= SENTINEL
                        and key not in sentinel_examples
                        and n > before.get(key, 0)
                    ):
                        sentinel_examples[key] = path.parent.name
                if family != "combat_turn":
                    pending = None
                    continue
                ctx = combat(public)
                last = (ctx["encounter_type"], encounter(ctx))
                playable = {
                    card["entity_id"]["public_slot"]
                    for card in ctx["player"]["hand"]
                    if (card.get("public_card_views", {}).get(HAND_VIEW) or {}).get("can_play")
                }
                offered = {
                    c["subject"]["public_slot"] for c in public["candidates"] if c["verb"] == "play"
                }
                consistency["combat_frames"] += 1
                consistency["hand_playable_differs_from_play_menu"] += playable != offered
                for enemy in ctx["enemies"]:
                    for intent in enemy.get("intents", []):
                        label, amount = intent.get("label") or "", intent.get("damage")
                        if re.fullmatch(r"\d+", label) and amount is not None:
                            consistency["intent_label_differs_from_damage"] += int(label) != amount
                if pending is not None:
                    start, start_ctx = pending
                    if ctx["round"] == start_ctx["round"] + 1:
                        lost = (
                            start["context"]["persistent"]["player"]["hp"]
                            - public["context"]["persistent"]["player"]["hp"]
                        )
                        shown = max(0.0, incoming(start_ctx) - start_ctx["player"]["block"])
                        kind = "exact" if lost == shown else "more" if lost > shown else "less"
                        damage["turns"] += 1
                        damage[kind] += 1
                        damage["more_by_10_or_more"] += lost - shown >= 10
                        bucket = damage_by[encounter(start_ctx)]
                        bucket["turns"] += 1
                        bucket[kind] += 1
                    pending = None
            elif row["kind"] == "policy_choice" and frame is not None:
                count += 1
                deliveries[str(row.get("receipt", {}).get("delivery"))] += 1
                public = frame["public_input"]
                verb = public["candidates"][row["choice"]["action_index"]]["verb"]
                if frame["source_family"] == "combat_turn" and verb == "end_turn":
                    pending = (public, combat(public))
                else:
                    pending = None
        decisions.append(count)
        if last is not None:
            deaths[f"{last[0]}:{last[1]}"] += 1
            death_types[last[0]] += 1
    decisions.sort()
    total = sum(families.values())
    return {
        "games": len(paths),
        "scanned_paths_digest": digest.hexdigest(),
        "decisions": sum(decisions),
        "deliveries": dict(deliveries),
        "decisions_per_game": {
            "p50": decisions[len(decisions) // 2],
            "p99": decisions[int(len(decisions) * 0.99)],
            "max": decisions[-1],
        },
        "single_option_decisions": {
            "all": sum(single.values()),
            "fraction": sum(single.values()) / total,
            "by_family": {f: [families[f], single[f]] for f in families},
        },
        "exporter_declared_missing_fields": dict(missing),
        "menu_state_consistency": dict(consistency),
        "sentinel_numeric_paths": {
            k: {"min": numeric[k][0], "max": numeric[k][1], "example": v}
            for k, v in sorted(sentinel_examples.items())
        },
        "displayed_intent_vs_hp_lost": {
            **dict(damage),
            "worst_encounters": [
                {"encounter": k, **dict(v)}
                for k, v in sorted(
                    damage_by.items(),
                    key=lambda kv: -kv[1]["more"] / max(1, kv[1]["turns"]),
                )
                if v["turns"] >= 100
            ][:8],
        },
        "final_act": dict(final_acts),
        "last_combat_type": dict(death_types),
        "last_combat_encounters": dict(deaths.most_common(15)),
    }


def decodability(paths: list[Path], state_path: Path, score_path: Path) -> dict[str, Any]:
    """Held-out linear decodability of combat facts from the exact final actor row."""
    import numpy as np

    from spireshift import native_combat_intent_model as intent_model
    from spireshift.native_normalized_actor_v1 import load, using_correction_scoring
    from spireshift.training_objective import load_training_score_spec

    score = load_training_score_spec(score_path)
    state, state_id = load(state_path)
    model = state.model
    if score.spec_id != model.feature_spec_id:
        raise ValueError("Score specification differs from the final model")
    names = ("player_hp", "energy", "player_block", "incoming_attack", "enemy_hp", "round")
    xs, ys, groups = [], [], []
    with using_correction_scoring(), intent_model.using_intent_encoder():
        for group, path in enumerate(paths):
            for row in rows(path):
                if row["kind"] != "policy_input" or row["frame"]["source_family"] != "combat_turn":
                    continue
                public = row["frame"]["public_input"]
                ends = [i for i, c in enumerate(public["candidates"]) if c["verb"] == "end_turn"]
                if not ends:
                    continue
                encoded, _ = intent_model.encode(public, model, score)
                vector = np.zeros(model.actor.dimension)
                for i, v in encoded[ends[0]].items():
                    vector[i] = v
                ctx = combat(public)
                xs.append(vector)
                ys.append(
                    [
                        public["context"]["persistent"]["player"]["hp"],
                        ctx["player"]["energy"],
                        ctx["player"]["block"],
                        incoming(ctx),
                        sum(e["hp"] for e in ctx["enemies"] if e["hp"] < SENTINEL),
                        ctx["round"],
                    ]
                )
                groups.append(group)
    x, y, g = np.array(xs), np.array(ys, float), np.array(groups)
    test = g % 5 == 0  # whole games held out

    def r2(target: Any) -> float:
        best = -1e9
        mu, mean = x[~test].mean(0), target[~test].mean()
        a = x[~test] - mu
        for lam in (0.01, 0.1, 1.0, 10.0):
            w = np.linalg.solve(a.T @ a + lam * np.eye(a.shape[1]), a.T @ (target[~test] - mean))
            pred = (x[test] - mu) @ w + mean
            err = ((target[test] - pred) ** 2).sum()
            best = max(best, 1 - err / ((target[test] - target[test].mean()) ** 2).sum())
        return float(best)

    return {
        "state_id": state_id,
        "row": "end_turn_candidate_actor_input",
        "frames": len(xs),
        "games": len(set(groups)),
        "held_out": "every_fifth_game",
        "heldout_r2": {n: round(r2(y[:, i]), 3) for i, n in enumerate(names)},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunks", default="artifacts/native-hidden-normalization/study-v2/chunks")
    parser.add_argument(
        "--state",
        default="artifacts/native-hidden-normalization/study-v2/chunks/"
        "fit-p2-normalized-r064/shared.json",
    )
    parser.add_argument(
        "--score",
        default="configs/training-objective/sts2-v0.111.0-ironclad-a8-native-bootstrap-v8.json",
    )
    parser.add_argument("--out", default="artifacts/decision-interface-audit/scan-v1")
    args = parser.parse_args()
    started, cpu = time.monotonic(), time.process_time()
    chunks = Path(args.chunks)
    every = journals(chunks, "*/shared-public.jsonl.gz")
    development = journals(chunks, "development-*/shared-public.jsonl.gz")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report = {
        "schema_version": "decision-interface-audit-v1",
        "chunks": args.chunks,
        "all_sealed_games": scan(every),
        "development_games": scan(development),
        "encoding": decodability(development[::6], Path(args.state), Path(args.score)),
        "games_launched": 0,
        "optimizer_updates": 0,
        "wall_seconds": round(time.monotonic() - started, 1),
        "cpu_seconds": round(time.process_time() - cpu, 1),
    }
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=1)[:6000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
