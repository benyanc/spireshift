"""Training starts taken from the player's own recorded games (main-v9).

Two kinds of start come from the full training runs a round just played:

* Own practice fights: the first menu of an elite or boss fight the player reached
  itself, with its own deck. The fight is replayed from the recorded answers up to
  that menu, then the current player fights it several times.
* Branch points: a menu outside fights (a card reward, rest site, shop, event, map
  or reward screen). Two games replay the same recorded prefix, each lets the
  current player draw its own answer there from its own stream, and both then play
  on with shared draws to the end of the next boss fight. The two results give that
  one choice a paired score; nothing else from the branch games is trained on.

A start holds only digests of the recorded guarded menus and the answers given,
never a scripted game choice: the replay refuses any menu that differs from the
record, and every choice after the start belongs to the current player.

Which starts are used is chosen from public facts (act, fight type, menu kind)
with a declared random stream, never from how the fight or branch later went.
"""

from __future__ import annotations

import gzip
import json
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from spireshift.entity_policy import effective_digest, potion_answers, removal_answers, unpack

SOURCES_SCHEMA = "entity-own-sources-v1"
FIGHT_TYPES = ("boss", "elite")
# Branch points per round by menu kind (the interaction kinds the game sends), weighted
# toward deck choices. Reward claims and chests are left out: almost always one sensible
# answer. A kind that offers too few menus in a round is recorded, never refilled.
BRANCH_KINDS = {
    "card_reward_selection": 12,
    "rest_site": 6,
    "shop_inventory": 6,
    "event_option": 4,
    "map_navigation": 4,
}


def frame_offsets(episode: dict[str, Any]) -> list[int]:
    """Frame index (answer factor count) at which each recorded step begins."""
    offsets, total = [], 0
    for step in episode["steps"]:
        offsets.append(total)
        total += len(step["factors"])
    return offsets


def fight_starts(episode: dict[str, Any]) -> list[int]:
    """Steps that open an elite or boss fight the player reached in this game."""
    found = []
    previous = False
    for t, step in enumerate(episode["steps"]):
        facts = step["facts"]
        fighting = bool(facts.get("in_fight"))
        if fighting and not previous and facts.get("encounter") in FIGHT_TYPES:
            found.append(t)
        previous = fighting
    return found


def branch_points(episode: dict[str, Any], kinds: Sequence[str]) -> list[int]:
    """Steps outside fights, of a declared menu kind, that start a native decision."""
    return [
        t
        for t, step in enumerate(episode["steps"])
        if not step["facts"].get("in_fight") and step["facts"].get("kind") in kinds
    ]


def potion_pair_points(episode: dict[str, Any], potion: str) -> list[int]:
    """Candidate steps for a potion pair (main-v12): "drink", a combat turn menu inside
    a fight; "discard", a menu outside fights that offered a potion's Discard. Whether the
    menu offers the potion answer and something else is checked when it is drawn
    (``potion_menu``)."""
    if potion == "drink":
        return [
            t
            for t, step in enumerate(episode["steps"])
            if step["facts"].get("in_fight") and step["facts"].get("kind") == "combat_turn"
        ]
    # The player records each menu's Discard answers in its step facts (entity_policy).
    return [
        t
        for t, step in enumerate(episode["steps"])
        if not step["facts"].get("in_fight") and step["facts"].get("discard")
    ]


def potion_menu(episode: dict[str, Any], t: int, potion: str) -> bool:
    """The guarded menu at step t offers the pair's potion answer and another answer,
    and its answer was one native decision."""
    step = episode["steps"][t]
    if len(step["factors"]) != 1:
        return False
    public = unpack(step["factors"][0][0])
    use, discard = potion_answers(public)
    group = use if potion == "drink" else discard
    return bool(group) and len(group) < len(public["candidates"])


def removal_points(episode: dict[str, Any]) -> list[int]:
    """Candidate steps for a removal pair (main-v13): shop menus outside fights. Whether
    the menu offers the card removal and another answer is checked when it is drawn."""
    return [
        t
        for t, step in enumerate(episode["steps"])
        if not step["facts"].get("in_fight") and step["facts"].get("kind") == "shop_inventory"
    ]


def removal_menu(episode: dict[str, Any], t: int) -> bool:
    """The guarded menu at step t offers a card removal and another answer, and its
    answer was one native decision."""
    step = episode["steps"][t]
    if len(step["factors"]) != 1:
        return False
    public = unpack(step["factors"][0][0])
    group = removal_answers(public)
    return bool(group) and len(group) < len(public["candidates"])


def choices_at(episode: dict[str, Any], t: int) -> int:
    """How many answers the guarded menu at step t offered (its first factor)."""
    blob = episode["steps"][t]["factors"][0][0]
    return len(unpack(blob)["candidates"])


def make_start(episode: dict[str, Any], t: int, **extra: Any) -> dict[str, Any]:
    """A start at step t of a recorded game: its seed, frame index and recorded prefix."""
    offsets = frame_offsets(episode)
    recorded = [
        [effective_digest(blob), int(action)]
        for step in episode["steps"][:t]
        for blob, action in step["factors"]
    ]
    if len(recorded) != offsets[t]:
        raise ValueError("A recorded prefix does not end where its step begins")
    facts = episode["steps"][t]["facts"]
    return {
        "seed": episode["seed"],
        "index": offsets[t],
        "effective_digest": effective_digest(episode["steps"][t]["factors"][0][0]),
        "recorded": recorded,
        "source_tag": episode["tag"],
        "act": facts.get("act"),
        "floor": facts.get("floor"),
        "hp": facts.get("hp"),
        "max_hp": facts.get("max_hp"),
        "kind": facts.get("kind"),
        **extra,
    }


def usable(episode: dict[str, Any]) -> bool:
    return episode.get("kind") == "run" and episode["status"] in {"died", "victory", "capped"}


def select_sources(
    runs: Sequence[dict[str, Any]],
    plan: dict[str, Any],
    rng: random.Random,
    from_round: int,
) -> dict[str, Any]:
    """Choose this round's own practice starts and branch points from its full runs.

    Own fights: per fight type, the declared number of starts per act, drawn at
    random among every such fight the runs reached (a shortfall in one act is
    recorded, not refilled). Branch points: per declared menu kind, drawn at random
    among that kind's menus outside fights that offered at least two answers.
    """
    games = [e for e in runs if usable(e) and e.get("steps")]
    wanted = plan.get("own_fight_starts") or {}
    fights: list[dict[str, Any]] = []
    shortfall: dict[str, int] = {}
    for kind in FIGHT_TYPES:
        per_act = wanted.get(kind) or {}
        pool = [
            (g, t)
            for g in games
            for t in fight_starts(g)
            if g["steps"][t]["facts"].get("encounter") == kind
        ]
        for act, count in sorted(per_act.items()):
            here = [(g, t) for g, t in pool if str(g["steps"][t]["facts"].get("act")) == act]
            chosen = rng.sample(here, min(count, len(here)))
            if len(chosen) < count:
                shortfall[f"{kind}:act{act}"] = count - len(chosen)
            fights.extend(make_start(g, t, type=kind) for g, t in chosen)
    branches: list[dict[str, Any]] = []
    for kind, count in sorted((plan.get("branch_points") or {}).items()):
        eligible = [(g, t) for g in games for t in branch_points(g, (kind,))]
        rng.shuffle(eligible)
        picked: list[tuple[dict[str, Any], int]] = []
        for g, t in eligible:  # menus are only unpacked until enough are found
            if len(picked) == count:
                break
            if choices_at(g, t) >= 2:
                picked.append((g, t))
        if len(picked) < count:
            shortfall[f"branch:{kind}"] = count - len(picked)
        branches.extend(make_start(g, t, type="branch") for g, t in picked)
    for potion, count in sorted((plan.get("potion_pairs") or {}).items()):
        if potion not in ("drink", "discard"):
            raise ValueError(f"Unknown potion pair: {potion}")
        eligible = [(g, t) for g in games for t in potion_pair_points(g, potion)]
        rng.shuffle(eligible)
        picked = []
        for g, t in eligible:  # menus are only unpacked until enough are found
            if len(picked) == count:
                break
            if potion_menu(g, t, potion):
                picked.append((g, t))
        if len(picked) < count:
            shortfall[f"potion:{potion}"] = count - len(picked)
        branches.extend(make_start(g, t, type="branch", potion=potion) for g, t in picked)
    removals = int(plan.get("removal_pairs") or 0)
    if removals:
        eligible = [(g, t) for g in games for t in removal_points(g)]
        rng.shuffle(eligible)
        picked = []
        for g, t in eligible:  # menus are only unpacked until enough are found
            if len(picked) == removals:
                break
            if removal_menu(g, t):
                picked.append((g, t))
        if len(picked) < removals:
            shortfall["removal"] = removals - len(picked)
        branches.extend(make_start(g, t, type="branch", group="remove") for g, t in picked)
    return {
        "schema_version": SOURCES_SCHEMA,
        "from_round": from_round,
        "games": len(games),
        "own_fights": fights,
        "branches": branches,
        "shortfall": shortfall,
    }


def save_sources(directory: Path, sources: dict[str, Any]) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"r{sources['from_round']:04d}.json.gz"
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(gzip.compress(json.dumps(sources, separators=(",", ":")).encode()))
    tmp.replace(path)
    return path


def load_sources(directory: Path, before_round: int) -> dict[str, Any] | None:
    """The newest saved sources taken from a round before ``before_round``."""
    if not directory.exists():
        return None
    found = sorted(
        (int(p.name[1:5]), p)
        for p in directory.glob("r[0-9][0-9][0-9][0-9].json.gz")
        if int(p.name[1:5]) < before_round
    )
    if not found:
        return None
    value: dict[str, Any] = json.loads(gzip.decompress(found[-1][1].read_bytes()))
    if value.get("schema_version") != SOURCES_SCHEMA:
        raise ValueError("Unknown own-source file")
    return value


def summarize_own(results: Sequence[dict[str, Any]], kinds: Sequence[str]) -> dict[str, Any]:
    """Own practice fights by type and act: played, failed and won (reports only)."""
    out: dict[str, Any] = {}
    for result, kind in zip(results, kinds, strict=True):
        if not kind.startswith("own-"):
            continue
        fight_type, act = kind[4:].split(":")
        row = out.setdefault(fight_type, {}).setdefault(
            f"act{act}", {"fights": 0, "failed": 0, "won": 0}
        )
        row["fights"] += 1
        row["failed"] += result["status"] == "failed"
        row["won"] += result["status"] == "fight_won"
    return out
