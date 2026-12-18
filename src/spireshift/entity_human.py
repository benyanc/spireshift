"""Human games as extra examples for the critic (main-v19, docs/entity-learning-v19.md).

The Spire Codex export (``artifacts/human-runs/runs-v0.111.0.jsonl.gz``) records, per
human run, every room's outcome (HP, max HP and gold after it, cards gained, removed,
upgraded or transformed, relics and potions taken, used or discarded) and the final deck
and relics with the floor each was added. From that, the state after each room is rebuilt
(deck, relics, potions, HP, gold, floor, act, the act's boss) and written into one of this
run's own recorded map menus from the same act and a near floor (``templates/rNNNN.pkl``,
saved each round by the trainer), with every card, relic and potion taken from the public
facts this run's own menus showed for it. The map itself stays the template's.

Each example's target is the run's discounted result from that menu with the declared
rewards (``entity_ppo.episode_rewards``, potential HP): a floor reward per room reached,
the elite and boss rewards for fights won, the HP potential's changes, the victory reward,
and the potential's loss at the end of the run. The big-picture chain discounts once per
choice outside fights; main-v18's round-50 runs made about 4.7 such choices per floor
(3.73 logged choices plus one map choice), so each room is discounted by gamma ** 4.7.

Only the critic learns from these examples (``Settings.human_share``), never the player's
own choices, and the critic's held-back check stays on its own games. Cards or relics the
templates never showed are left out of that state (not the whole example, which would
favour short, losing runs) and counted.
"""

from __future__ import annotations

import argparse
import copy
import gzip
import hashlib
import json
import math
import pickle
import random
import statistics
import sys
import time
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from spireshift.entity_encoder import encoder_for, pack_encoded
from spireshift.entity_policy import unpack
from spireshift.entity_ppo import (
    FIGHT_REWARD,
    FLOOR_REWARD,
    HP_POTENTIAL,
    MAX_FLOOR,
    VICTORY_REWARD,
    Prepared,
)

SCHEMA = "entity-human-critic-examples-v1"
SCHEMA_V2 = "entity-human-critic-examples-v2"  # main-v27: next elite/boss targets added
CHOICES_PER_FLOOR = 4.7  # main-v18 round 50: 3.73 logged choices + 1 map choice per floor
CHARACTER = "CHARACTER.IRONCLAD"
ASCENSIONS = (8, 9, 10)
BUILD = "v0.111.0"
DECK_READ = "read:run_deck:/cards/*"


def strip(text: str) -> str:
    """``CARD.ARMAMENTS`` -> ``ARMAMENTS`` (the export's ids carry their kind)."""
    return text.split(".", 1)[1] if "." in text else text


# --- the export ---------------------------------------------------------------------------


def eligible(run: dict[str, Any]) -> bool:
    """A finished single-player standard three-act Ironclad run at Ascension 8-10 on
    v0.111.0."""
    players = run.get("players") or []
    if len(players) != 1 or players[0].get("character") != CHARACTER:
        return False
    if run.get("build_id") != BUILD or run.get("game_mode") != "standard":
        return False
    if run.get("ascension") not in ASCENSIONS or run.get("modifiers"):
        return False
    if run.get("was_abandoned"):
        return False
    # Our runs end after three acts (a win at floor 48); a few exported runs list four.
    if len(run.get("acts") or []) != 3 or len(run.get("map_point_history") or []) > 3:
        return False
    died = run.get("killed_by_encounter") not in (None, "NONE.NONE") or run.get(
        "killed_by_event"
    ) not in (None, "NONE.NONE")
    return bool(run.get("win")) or died


def rooms(run: dict[str, Any]) -> list[dict[str, Any]]:
    """One entry per room (a floor), in order: act (1-based), floor, room type, and the
    player's stats after it."""
    out: list[dict[str, Any]] = []
    for a, act in enumerate(run.get("map_point_history") or []):
        for point in act:
            stats = (point.get("player_stats") or [{}])[0]
            room = (point.get("rooms") or [{}])[0]
            out.append(
                {
                    "act": a + 1,
                    "floor": len(out) + 1,
                    "type": point.get("map_point_type"),
                    "model": room.get("model_id"),
                    "stats": stats,
                }
            )
    return out


def returns(run: dict[str, Any], gamma: float) -> list[float]:
    """The discounted result from the map menu after each room (the last room has none).

    Mirrors ``entity_ppo.episode_rewards`` with potential HP: entering a room pays the
    floor reward; surviving an elite or boss pays its fight reward; every room pays the
    change of the HP potential; the end of the run takes the potential to 0, and a
    victory adds the victory reward."""
    path = rooms(run)
    discount = gamma**CHOICES_PER_FLOOR

    def potential(stats: dict[str, Any]) -> float:
        return HP_POTENTIAL * float(stats.get("current_hp") or 0) / max(1, stats.get("max_hp") or 0)

    win = bool(run.get("win"))
    rewards = []
    for j in range(1, len(path)):
        here, before = path[j]["stats"], path[j - 1]["stats"]
        last = j == len(path) - 1
        reward = FLOOR_REWARD
        died = last and not win
        if not died:
            reward += FIGHT_REWARD.get(str(path[j]["type"]), 0.0)
            reward += potential(here) - potential(before)
        else:
            reward -= potential(before)
        if last and win:
            reward += VICTORY_REWARD - potential(here)
        rewards.append(reward)
    out = [0.0] * len(rewards)
    running = 0.0
    for k in reversed(range(len(rewards))):
        running = rewards[k] + discount * running
        out[k] = running
    return out  # out[i]: from the map menu after room i


def next_big(path: list[dict[str, Any]], i: int, win: bool) -> tuple[float, float] | None:
    """main-v27: from the map menu after room i, the run's next elite or boss room's
    result: (1, HP share after it) when the run went on (or won), (0, 0) when it died
    there; None when no such room follows."""
    for j in range(i + 1, len(path)):
        if str(path[j]["type"]) in ("elite", "boss"):
            died = j == len(path) - 1 and not win
            if died:
                return (0.0, 0.0)
            stats = path[j]["stats"]
            return (1.0, float(stats.get("current_hp") or 0) / max(1, stats.get("max_hp") or 0))
    return None


def deck_at(run: dict[str, Any], floor: int) -> list[tuple[str, int]] | None:
    """The deck after room ``floor``: (card id, upgrade level) per copy, rebuilt from the
    final deck by undoing later transforms, removals and upgrades; None when the record
    cannot be undone consistently."""
    player = run["players"][0]
    deck = [
        [c["id"], int(c.get("floor_added_to_deck") or 1), int(c.get("current_upgrade_level") or 0)]
        for c in player.get("deck") or []
    ]
    later = [r for r in rooms(run) if r["floor"] > floor]
    for room in reversed(later):
        # Undone latest first: removals, then transforms, then upgrades.
        stats = room["stats"]
        for removed in stats.get("cards_removed") or []:
            deck.append(
                [
                    removed["id"],
                    int(removed.get("floor_added_to_deck") or 1),
                    int(removed.get("current_upgrade_level") or 0),
                ]
            )
        for change in stats.get("cards_transformed") or []:
            final, original = change.get("final_card") or {}, change.get("original_card") or {}
            match = [c for c in deck if c[0] == final.get("id")]
            if not match:
                return None
            match[0][0] = original.get("id")
            match[0][1] = int(original.get("floor_added_to_deck") or 1)
            match[0][2] = int(original.get("current_upgrade_level") or 0)
        for up in stats.get("upgraded_cards") or []:
            match = [c for c in deck if c[0] == up and c[2] > 0]
            if not match:
                return None
            max(match, key=lambda c: c[2])[2] -= 1
    return sorted((c[0], c[2]) for c in deck if c[1] <= floor)


def relics_at(run: dict[str, Any], floor: int) -> list[str]:
    """Relic ids held after room ``floor``, in the order they were taken."""
    player = run["players"][0]
    held = [
        (int(r.get("floor_added_to_deck") or 1), r["id"])
        for r in player.get("relics") or []
        if int(r.get("floor_added_to_deck") or 1) <= floor
    ]
    for room in rooms(run):
        if room["floor"] > floor:
            for gone in room["stats"].get("relics_removed") or []:
                held.append((0, gone))
    return [r for _, r in sorted(held, key=lambda x: x[0])]


def potions_at(run: dict[str, Any], floor: int, slots: int) -> list[str]:
    """Potions held after room ``floor``: taken minus used and discarded, in order,
    at most ``slots``."""
    held: list[str] = []
    for room in rooms(run):
        if room["floor"] > floor:
            break
        stats = room["stats"]
        for gone in [*(stats.get("potion_used") or []), *(stats.get("potion_discarded") or [])]:
            if gone in held:
                held.remove(gone)
        taken = [p["choice"] for p in stats.get("potion_choices") or [] if p.get("was_picked")]
        for potion in [*taken, *(stats.get("bought_potions") or [])]:
            if len(held) < slots:
                held.append(potion)
    return held


def boss_of(run: dict[str, Any], act: int) -> str | None:
    """The act's boss encounter id, from its boss room (None if never reached)."""
    for room in rooms(run):
        if room["act"] == act and room["type"] == "boss" and room["model"]:
            return strip(str(room["model"]))
    return None


# --- this run's own menus -----------------------------------------------------------------


def walk(value: Any) -> Iterator[dict[str, Any]]:
    if isinstance(value, dict):
        yield value
        for v in value.values():
            yield from walk(v)
    elif isinstance(value, list):
        for v in value:
            yield from walk(v)


def slot_of(item: Any) -> int | None:
    entity = item.get("entity_id") if isinstance(item, dict) else None
    return entity.get("public_slot") if isinstance(entity, dict) else None


class Catalog:
    """Public facts this run's own menus showed: cards by (id, upgraded), relics and
    potions by id (with the potion's referent and answers), act names and bosses."""

    def __init__(self) -> None:
        self.cards: dict[tuple[str, bool], dict[str, Any]] = {}
        self.relics: dict[str, dict[str, Any]] = {}
        self.potions: dict[str, dict[str, Any]] = {}
        self.potion_referents: dict[str, dict[str, Any]] = {}
        self.potion_answers: dict[str, list[dict[str, Any]]] = {}
        self.acts: dict[str, str] = {}
        self.bosses: dict[str, str] = {}

    def add(self, public: dict[str, Any]) -> None:
        context = public["context"]
        player = context["persistent"]["player"]
        run = context["persistent"]["run"]
        self.acts.setdefault(str(run.get("act_definition_id")), str(run.get("act_name")))
        for boss in run.get("bosses") or []:
            self.bosses.setdefault(str(boss["definition_id"]), str(boss.get("name")))
        for relic in player.get("relics") or []:
            self.relics.setdefault(relic["definition_id"], relic)
        slots = {}
        for potion in player.get("potions") or []:
            self.potions.setdefault(potion["definition_id"], potion)
            slots[slot_of(potion)] = potion["definition_id"]
        for referent in context.get("referents") or []:
            name = slots.get(referent.get("public_slot"))
            if name is not None:
                self.potion_referents.setdefault(name, referent)
        for answer in public["candidates"]:
            name = slots.get((answer.get("subject") or {}).get("public_slot"))
            if name is not None:
                self.potion_answers.setdefault(name, []).append(answer)
        for read in context.get("reads") or []:
            for card in (read.get("content") or {}).get("cards") or []:
                self.cards.setdefault((card["definition_id"], bool(card["is_upgraded"])), card)


def load_templates(folder: Path) -> tuple[list[dict[str, Any]], Catalog]:
    """Every saved map menu (act, floor, public input) and the catalog they make."""
    templates: list[dict[str, Any]] = []
    catalog = Catalog()
    for path in sorted(folder.glob("r*.pkl")):
        with path.open("rb") as handle:
            for row in pickle.load(handle):
                public = unpack(row["public"])
                if public["context"]["persistent"]["player"].get("character_definition_id") != (
                    "IRONCLAD"
                ):
                    continue
                catalog.add(public)
                templates.append({"act": row["act"], "floor": row["floor"], "public": public})
    return templates, catalog


# --- writing a human state into a menu ----------------------------------------------------


def render(
    template: dict[str, Any],
    catalog: Catalog,
    state: dict[str, Any],
    missing: Counter[str],
) -> dict[str, Any] | None:
    """The template's map menu with the human state's deck, relics, potions, HP, gold,
    floor, act and boss. Items the catalog lacks are left out of the state, an act it
    lacks keeps the template's act, and each is counted in ``missing``."""
    public: dict[str, Any] = copy.deepcopy(template["public"])
    context = public["context"]
    player = context["persistent"]["player"]
    run = context["persistent"]["run"]
    # Leaving whole examples out when one item is unseen would favour short runs with
    # common cards (most of them losses), so an unseen item is left out of the state
    # instead (counted); a card seen only upgraded or only not is used as seen.
    cards = []
    for card_id, level in state["deck"]:
        name = strip(card_id)
        card = catalog.cards.get((name, level > 0))
        if card is None:
            card = catalog.cards.get((name, level <= 0))
            missing["card_other_upgrade" if card is not None else "card_dropped"] += 1
        if card is not None:
            cards.append(card)
    relics = []
    for relic_id in state["relics"]:
        relic = catalog.relics.get(strip(relic_id))
        if relic is None:
            missing["relic_dropped"] += 1
        else:
            relics.append(relic)
    act_id = strip(state["act_id"])
    if act_id not in catalog.acts:
        missing["act_kept_template"] += 1
        act_id = str(run.get("act_definition_id"))
    # The act's boss is shown from the act's start; when the human never reached it (or
    # this run never met it), the template's boss stays.
    boss = state["boss"]
    if boss is not None and boss not in catalog.bosses:
        missing["boss_kept_template"] += 1
        boss = None
    potions = [strip(p) for p in state["potions"] if strip(p) in catalog.potions]
    missing["potion_dropped"] += len(state["potions"]) - len(potions)
    # Old item slots go; the new items get fresh slots above every slot in the menu.
    gone = {slot_of(x) for x in [*player.get("potions", []), *player.get("relics", [])]}
    for read in context.get("reads") or []:
        gone |= {slot_of(c) for c in (read.get("content") or {}).get("cards") or []}
    gone.discard(None)
    top = max(
        (s for x in walk(public) for s in (x.get("public_slot"), slot_of(x)) if isinstance(s, int)),
        default=0,
    )
    fresh = iter(range(top + 1, top + 10_000))

    def placed(item: dict[str, Any]) -> dict[str, Any]:
        out = copy.deepcopy(item)
        out["entity_id"] = {"public_slot": next(fresh)}
        return out

    player["relics"] = [placed(r) for r in relics]
    player["potions"] = []
    referents = [r for r in context.get("referents") or [] if r.get("public_slot") not in gone]
    answers = [
        a for a in public["candidates"] if (a.get("subject") or {}).get("public_slot") not in gone
    ]
    for index, name in enumerate(potions):
        potion = placed(catalog.potions[name])
        potion["slot"] = index
        slot = slot_of(potion)
        player["potions"].append(potion)
        if name in catalog.potion_referents:
            referent = copy.deepcopy(catalog.potion_referents[name])
            referent["public_slot"] = slot
            referent["properties"] = {
                **referent.get("properties", {}),
                "entity_id": {"public_slot": slot},
                "slot": index,
            }
            referents.append(referent)
        for answer in catalog.potion_answers.get(name, []):
            answer = copy.deepcopy(answer)
            answer["subject"]["public_slot"] = slot
            answers.append(answer)
    context["referents"] = referents
    public["candidates"] = answers
    player["hp"], player["max_hp"], player["gold"] = state["hp"], state["max_hp"], state["gold"]
    player["max_potion_slots"] = state["slots"]
    run["floor"], run["act_definition_id"] = state["floor"], act_id
    run["act"] = state["act"]
    run["act_name"] = catalog.acts.get(act_id, run.get("act_name"))
    if boss is not None:
        run["bosses"] = [{"definition_id": boss, "name": catalog.bosses[boss], "order": 0}]
    run["ascension"] = state["ascension"]
    for read in context.get("reads") or []:
        content = read.get("content") or {}
        if content.get("kind") == "run_deck":
            content["cards"] = [placed(c) for c in cards]
            content["card_count"] = len(cards)
    return public


def nearest(templates: list[dict[str, Any]], act: int, floor: int, rng: random.Random) -> Any:
    """A template from the same act at the nearest floor (ties drawn at random)."""
    here = [t for t in templates if t["act"] == act] or templates
    best = min(abs(t["floor"] - floor) for t in here)
    return rng.choice([t for t in here if abs(t["floor"] - floor) == best])


# --- building the file --------------------------------------------------------------------


def runs_from(path: Path, only: set[int] | None = None) -> Iterator[tuple[int, dict[str, Any]]]:
    """(line number, run) for every eligible run, or only those lines in ``only``."""
    with gzip.open(path, "rt") as handle:
        for n, line in enumerate(handle):
            if (only is not None and n not in only) or CHARACTER not in line:
                continue  # cheap filters before parsing
            run = json.loads(line)
            if eligible(run):
                yield n, run


def build(
    runs_path: Path,
    templates_dir: Path,
    out: Path,
    encoder: str,
    gamma: float,
    per_run: int,
    limit: int,
    seed: str,
    with_next_big: bool = False,
) -> dict[str, Any]:
    """Write the examples file (``{"steps", "id", "report"}``) and return its report."""
    began = time.monotonic()
    templates, catalog = load_templates(templates_dir)
    if not templates:
        raise ValueError(f"No map menus saved in {templates_dir}")
    encode = encoder_for(encoder)
    rng = random.Random(seed)
    # Two passes keep memory small: the eligible runs' lines, then a random sample of
    # them (about 1.3x what ``limit`` needs), read one at a time; the examples are then
    # cut to ``limit`` at random, so no part of the file is favoured.
    eligible_lines = [n for n, _ in runs_from(runs_path)]
    wanted = min(len(eligible_lines), math.ceil(1.3 * limit / max(1, per_run)))
    sample = set(rng.sample(eligible_lines, wanted))
    missing: Counter[str] = Counter()
    made: list[tuple[Prepared, int, int]] = []  # (example, act, run line)
    won_lines: set[int] = set()
    for line, run in runs_from(runs_path, sample):
        path = rooms(run)
        results = returns(run, gamma)
        if len(path) < 2:
            continue
        slots = int(run["players"][0].get("max_potion_slot_count") or 3)
        acts = run.get("acts") or []
        chosen = sorted(rng.sample(range(len(results)), min(per_run, len(results))))
        for i in chosen:
            room = path[i]
            deck = deck_at(run, room["floor"])
            if deck is None:
                missing["deck_record"] += 1
                continue
            if room["act"] > len(acts):
                missing["act"] += 1
                continue
            state = {
                "deck": deck,
                "relics": relics_at(run, room["floor"]),
                "potions": potions_at(run, room["floor"], slots),
                "hp": int(room["stats"].get("current_hp") or 0),
                "max_hp": int(room["stats"].get("max_hp") or 0),
                "gold": int(room["stats"].get("current_gold") or 0),
                "floor": room["floor"],
                "act": room["act"],
                "act_id": acts[room["act"] - 1],
                "boss": boss_of(run, room["act"]),
                "slots": slots,
                "ascension": run["ascension"],
            }
            if state["hp"] <= 0 or state["max_hp"] <= 0:
                missing["hp"] += 1
                continue
            public = render(
                nearest(templates, room["act"], room["floor"], rng), catalog, state, missing
            )
            if public is None:
                continue
            target = results[i]
            if not math.isfinite(target):
                raise ValueError("A human target is not finite")
            floor = len(path) / MAX_FLOOR
            auxiliary = [0.0, 0.0, floor, 1.0 if run.get("win") else 0.0]
            auxiliary_mask = [0.0, 0.0, 1.0, 1.0]
            if with_next_big:
                # main-v27 (v2 examples): the next elite or boss fight's result.
                big = next_big(path, i, bool(run.get("win")))
                auxiliary += [0.0, *(big or (0.0, 0.0))]
                auxiliary_mask += [0.0, *((1.0, 1.0) if big else (0.0, 0.0))]
            example = Prepared(
                [(pack_encoded(encode(public)), 0)],
                0.0,
                target,
                target=target,
                big_picture=True,
                auxiliary=auxiliary,
                auxiliary_mask=auxiliary_mask,
            )
            made.append((example, room["act"], line))
        if run.get("win"):
            won_lines.add(line)
    if len(made) > limit:
        made = rng.sample(made, limit)
    steps = [m[0] for m in made]
    targets: dict[int, list[float]] = {}
    for example, act, _ in made:
        targets.setdefault(act, []).append(example.target)
    used = {m[2] for m in made}
    digest = hashlib.sha256()
    for s in steps:
        digest.update(repr((round(s.target, 9), s.auxiliary)).encode())
    schema = SCHEMA_V2 if with_next_big else SCHEMA
    report = {
        "schema": schema,
        "runs_eligible": len(eligible_lines),
        "runs_sampled": len(sample),
        "runs_used": len(used),
        "runs_used_won": len(used & won_lines),
        "examples": len(steps),
        "mean_target_by_act": {
            str(a): round(statistics.fmean(x), 5) for a, x in sorted(targets.items())
        },
        "left_out": dict(missing),
        "templates": len(templates),
        "catalog": {
            "cards": len(catalog.cards),
            "relics": len(catalog.relics),
            "potions": len(catalog.potions),
            "acts": len(catalog.acts),
            "bosses": len(catalog.bosses),
        },
        "encoder": encoder,
        "gamma": gamma,
        "choices_per_floor": CHOICES_PER_FLOOR,
        "seed": seed,
        "seconds": round(time.monotonic() - began, 1),
    }
    file_id = f"{schema}:{digest.hexdigest()[:16]}"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    with tmp.open("wb") as handle:
        pickle.dump(
            {"steps": steps, "id": file_id, "report": report},
            handle,
            protocol=pickle.HIGHEST_PROTOCOL,
        )
    tmp.replace(out)
    out.with_suffix(".json").write_text(json.dumps({**report, "id": file_id}, indent=1) + "\n")
    return {**report, "id": file_id}


def main(argv: list[str] | None = None) -> int:
    from spireshift.entity_ppo import Settings
    from spireshift.entity_training import HUMAN_EXAMPLES_V1, PLANS

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--plan", default="main-v19")
    parser.add_argument("--runs", default="artifacts/human-runs/runs-v0.111.0.jsonl.gz")
    parser.add_argument("--out", default=HUMAN_EXAMPLES_V1)
    parser.add_argument("--per-run", type=int, default=8)
    parser.add_argument("--limit", type=int, default=40_000)
    # main-v27: v2 examples (next elite/boss targets), e.g. every eligible run:
    #   --plan main-v26 --v2 --per-run 4 --limit 120000 --out <HUMAN_EXAMPLES_V2>
    parser.add_argument("--v2", action="store_true")
    args = parser.parse_args(argv)
    plan = PLANS[args.plan]
    settings = Settings(**plan["ppo"])
    report = build(
        Path(args.runs),
        Path(plan["area"]) / "templates",
        Path(args.out),
        plan["model"]["encoder"],
        settings.gamma,
        args.per_run,
        args.limit,
        f"entity-human-{args.plan}" + ("-v2" if args.v2 else ""),
        args.v2,
    )
    json.dump(report, sys.stdout, indent=1)
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
