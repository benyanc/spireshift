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
import re
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from spireshift.entity_policy import (
    cancel_answers,
    card_identity,
    distinct_cards,
    effective_digest,
    potion_answers,
    purchase_answers,
    removal_answers,
    rest_answers,
    skip_answers,
    unpack,
    upgrade_answers,
)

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
    if potion == "save":
        # main-v19: keep-for-the-boss pairs start on a combat turn outside boss fights.
        return [
            t
            for t, step in enumerate(episode["steps"])
            if step["facts"].get("in_fight")
            and step["facts"].get("kind") == "combat_turn"
            and step["facts"].get("encounter") != "boss"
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
    group = use if potion in ("drink", "save") else discard
    return bool(group) and len(group) < len(public["candidates"])


def rest_menu(episode: dict[str, Any], t: int) -> bool:
    """main-v19: the guarded menu at step t is a rest site offering both Rest and Smith,
    answered in one native decision. Read from its public answers only."""
    step = episode["steps"][t]
    if len(step["factors"]) != 1:
        return False
    public = unpack(step["factors"][0][0])
    group = rest_answers(public)
    return bool(group) and len(group) < len(public["candidates"])


def skip_menu(episode: dict[str, Any], t: int) -> bool:
    """main-v20: the guarded menu at step t is a card reward offering Skip and cards
    only (``skip_answers``), answered in one native decision. Read from its public
    answers only."""
    step = episode["steps"][t]
    if len(step["factors"]) != 1:
        return False
    return bool(skip_answers(unpack(step["factors"][0][0])))


def cancel_menu(episode: dict[str, Any], t: int) -> bool:
    """main-v28: the guarded menu at step t is the card menu of a campfire's Smith: a card
    selection right after a rest site, asking to upgrade a card, offering a cancel and at
    least one card (an answer that neither cancels nor uses a potion), answered in one
    native decision. Read from its public answers only."""
    if t < 1 or episode["steps"][t - 1]["facts"].get("kind") != "rest_site":
        return False
    step = episode["steps"][t]
    if len(step["factors"]) != 1:
        return False
    public = unpack(step["factors"][0][0])
    prompt = str(public["context"]["interaction"].get("prompt") or "")
    if re.search(r"\bUpgrade\b", prompt) is None:
        return False
    cancels = cancel_answers(public)
    use, discard = potion_answers(public)
    others = set(range(len(public["candidates"]))) - set(cancels) - set(use) - set(discard)
    return bool(cancels) and bool(others)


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


# main-v18 shop pairs, at shop menus that sell something (``purchase_answers``):
# "buy", an ordinary pair (both answers drawn from the policy) at a menu with at least two
# purchases; "buy_or_not", a grouped pair (side 0 buys something, side 1 does anything
# else: closes the shop, opens the card removal or discards a potion).
SHOP_PAIRS = ("buy", "buy_or_not")


def shop_menu(episode: dict[str, Any], t: int, kind: str) -> bool:
    """The guarded menu at step t sells something and suits a shop pair of ``kind``, and
    its answer was one native decision. Read from its public answers only."""
    step = episode["steps"][t]
    if len(step["factors"]) != 1:
        return False
    public = unpack(step["factors"][0][0])
    buys = purchase_answers(public)
    if kind == "buy":
        return len(buys) >= 2
    return bool(buys) and len(buys) < len(public["candidates"])


def shop_test(kind: str) -> Accept:
    if kind not in SHOP_PAIRS:
        raise ValueError(f"Unknown shop pair: {kind}")
    return lambda g, t: shop_menu(g, t, kind)


def ancient_menu(episode: dict[str, Any], t: int) -> bool:
    """main-v18: the guarded menu at step t is an Ancient's offer (Neow at the start of
    the run, another Ancient at the start of a later act: the event's public context says
    ``ancient``) with at least two answers, answered in one native decision."""
    step = episode["steps"][t]
    if len(step["factors"]) != 1:
        return False
    public = unpack(step["factors"][0][0])
    interaction = public["context"]["interaction"]
    context = (interaction.get("content") or {}).get("context") or {}
    return (
        interaction.get("kind") == "event_option"
        and context.get("ancient") is True
        and len(public["candidates"]) >= 2
    )


# main-v14 card-pick pairs: card selection menus outside fights whose public prompt asks
# to remove or to upgrade a card ("Choose a card to Remove.", "Choose a card to Upgrade.").
PICK_PROMPTS = {"remove": "Remove", "upgrade": "Upgrade"}


def pick_menu(episode: dict[str, Any], t: int, pick: str) -> bool:
    """The guarded menu at step t asks to pick a card to remove (or upgrade), with at
    least two answers. Read from its public prompt only."""
    step = episode["steps"][t]
    public = unpack(step["factors"][0][0])
    prompt = str(public["context"]["interaction"].get("prompt") or "")
    word = PICK_PROMPTS[pick]
    return re.search(rf"\b{word}\b", prompt) is not None and len(public["candidates"]) >= 2


def distinct_pick_menu(episode: dict[str, Any], t: int, pick: str) -> bool:
    """main-v15: a card-pick menu (``pick_menu``) that offers at least two different
    cards (``entity_policy.card_identity``), so its pair can compare two of them."""
    if not pick_menu(episode, t, pick):
        return False
    return distinct_cards(unpack(episode["steps"][t]["factors"][0][0])) >= 2


def real_card_menu(episode: dict[str, Any], t: int, pick: str | None = None) -> bool:
    """main-v25: a card menu (a ``pick_menu`` when ``pick`` is given) that offers at least
    two different cards among the answers that do not cancel it, so both sides of its
    pair can take a real card."""
    if len(episode["steps"][t]["factors"]) != 1:
        return False
    if pick is not None and not pick_menu(episode, t, pick):
        return False
    public = unpack(episode["steps"][t]["factors"][0][0])
    candidates = public["candidates"]
    keep = upgrade_answers(public)
    pool = range(len(candidates)) if keep is None else keep
    return len({card_identity(candidates[i]) for i in pool}) >= 2


def hp_fraction(episode: dict[str, Any], t: int) -> float | None:
    facts = episode["steps"][t]["facts"]
    hp, top = facts.get("hp"), facts.get("max_hp")
    if not isinstance(hp, int) or not isinstance(top, int) or top <= 0:
        return None
    return hp / top


def draw(
    eligible: list[tuple[dict[str, Any], int]],
    count: int,
    accept: Callable[[dict[str, Any], int], bool],
    rng: random.Random,
) -> list[tuple[dict[str, Any], int]]:
    """Up to ``count`` menus drawn at random from ``eligible``, keeping those ``accept``
    passes (menus are only unpacked until enough are found)."""
    pool = list(eligible)
    rng.shuffle(pool)
    picked: list[tuple[dict[str, Any], int]] = []
    for g, t in pool:
        if len(picked) == count:
            break
        if accept(g, t):
            picked.append((g, t))
    return picked


def draw_tiered(
    eligible: list[tuple[dict[str, Any], int]],
    preferred: Callable[[dict[str, Any], int], bool],
    share: float,
    count: int,
    accept: Callable[[dict[str, Any], int], bool],
    rng: random.Random,
) -> list[tuple[dict[str, Any], int]]:
    """``round(share * count)`` menus from the ``preferred`` ones, the rest from all the
    others; a tier that falls short is filled from the other. Public facts only."""
    first = [(g, t) for g, t in eligible if preferred(g, t)]
    picked = draw(first, round(share * count), accept, rng)
    chosen = {(id(g), t) for g, t in picked}
    others = [(g, t) for g, t in eligible if (id(g), t) not in chosen and not preferred(g, t)]
    picked += draw(others, count - len(picked), accept, rng)
    if len(picked) < count:
        chosen = {(id(g), t) for g, t in picked}
        rest = [(g, t) for g, t in first if (id(g), t) not in chosen]
        picked += draw(rest, count - len(picked), accept, rng)
    return picked


Accept = Callable[[dict[str, Any], int], bool]


def hp_at_least(fraction: float) -> Accept:
    return lambda g, t: (hp_fraction(g, t) or 0.0) >= fraction


def pick_test(pick: str, distinct: bool = False) -> Accept:
    if distinct:
        return lambda g, t: distinct_pick_menu(g, t, pick)
    return lambda g, t: pick_menu(g, t, pick)


def potion_test(potion: str) -> Accept:
    return lambda g, t: potion_menu(g, t, potion)


def boss_rates(games: Sequence[dict[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
    """Per act and boss (its public enemy ids), how often this round's runs reached it
    and lost to it, and the practice weight (lost + 1) / (reached + 2): the smoothed loss
    rate. A whole-round tally per boss, never one start's own outcome."""
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for g in games:
        for f in g.get("fights") or []:
            if f.get("type") != "boss" or f.get("won") is None:
                continue
            row = out.setdefault(boss_key(f), {"reached": 0, "lost": 0})
            row["reached"] += 1
            row["lost"] += not f["won"]
    for row in out.values():
        row["weight"] = (row["lost"] + 1) / (row["reached"] + 2)
    return out


def boss_key(fight: dict[str, Any]) -> tuple[str, str]:
    return str(fight.get("act")), "+".join(fight.get("enemies") or [])


def boss_at(episode: dict[str, Any], t: int) -> dict[str, Any] | None:
    """The run's recorded boss fight that step t opens (same floor)."""
    floor = episode["steps"][t]["facts"].get("floor")
    fights: list[dict[str, Any]] = episode.get("fights") or []
    for f in fights:
        if f.get("type") == "boss" and f.get("floor") == floor:
            return f
    return None


def weighted_sample(
    items: list[Any], weights: list[float], count: int, rng: random.Random
) -> list[Any]:
    """``count`` items without replacement, each draw in proportion to its weight
    (Efraimidis-Spirakis keys u ** (1 / w) from the declared stream)."""
    keyed = sorted(((rng.random() ** (1.0 / w), i) for i, w in enumerate(weights)), reverse=True)
    return [items[i] for _, i in keyed[:count]]


def choices_at(episode: dict[str, Any], t: int) -> int:
    """How many answers the guarded menu at step t offered (its first factor)."""
    blob = episode["steps"][t]["factors"][0][0]
    return len(unpack(blob)["candidates"])


# main-v30 (``no_potion_pairs``): menus whose ordinary pairs draw no potion answer.
NO_POTION_KINDS = frozenset({"map_navigation", "rest_site", "event_option", "card_selection"})


def plain_answers(public: dict[str, Any]) -> list[int]:
    """main-v30: the menu's answers that neither drink nor discard a potion."""
    use, discard = potion_answers(public)
    return [i for i in range(len(public["candidates"])) if i not in {*use, *discard}]


def plain_menu(episode: dict[str, Any], t: int) -> bool:
    """main-v30: the guarded menu at step t offers two answers that use no potion."""
    return len(plain_answers(unpack(episode["steps"][t]["factors"][0][0]))) >= 2


def plain_card_menu(episode: dict[str, Any], t: int, pick: str | None = None) -> bool:
    """main-v30: ``real_card_menu`` with two different cards besides the potion answers."""
    if not real_card_menu(episode, t, pick):
        return False
    public = unpack(episode["steps"][t]["factors"][0][0])
    keep = upgrade_answers(public)
    pool = [i for i in plain_answers(public) if keep is None or i in keep]
    return len({card_identity(public["candidates"][i]) for i in pool}) >= 2


def make_start(episode: dict[str, Any], t: int, **extra: Any) -> dict[str, Any]:
    """A start at step t of a recorded game: its seed, frame index and recorded prefix."""
    from spireshift.entity_save_start import map_row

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
        # Save starts (entity_save_start): the map screen before the room step t lies in.
        "map_row": map_row(episode, t),
        **extra,
    }


def usable(episode: dict[str, Any]) -> bool:
    return episode.get("kind") == "run" and episode["status"] in {"died", "victory", "capped"}


# main-v40 (``pairs_every``): the plan's counts of compared pairs, set aside in most rounds.
PAIR_COUNTS = frozenset(
    {
        "branch_points",
        "pick_pairs",
        "potion_pairs",
        "shop_pairs",
        "ancient_pairs",
        "rest_pairs",
        "skip_pairs",
        "cancel_pairs",
        "removal_pairs",
    }
)


def pairs_due(plan: dict[str, Any], r: int) -> bool:
    """Whether round ``r`` plays compared pairs: every round, or main-v40's every fifth
    (they only measure, ``pairs_teach`` false, so the other rounds go without)."""
    return r % int(plan.get("pairs_every") or 1) == 0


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
    report: dict[str, Any] = {}
    # main-v14: boss practice starts are drawn in proportion to each boss's smoothed loss
    # rate in this round's runs ("boss_practice": "loss_rate"); other plans draw uniformly.
    weighted = plan.get("boss_practice") == "loss_rate"
    rates = boss_rates(games) if weighted else {}
    if weighted:
        report["boss_practice"] = {
            f"act{act}:{boss}": row for (act, boss), row in sorted(rates.items())
        }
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
            if weighted and kind == "boss":
                focus = plan.get("boss_focus") or {}
                weights = [start_weight(rates, g, t, focus) for g, t in here]
                chosen = weighted_sample(here, weights, min(count, len(here)), rng)
            else:
                chosen = rng.sample(here, min(count, len(here)))
            if len(chosen) < count:
                shortfall[f"{kind}:act{act}"] = count - len(chosen)
            # main-v19: each start names its boss and how many tries it gets (by act).
            tries = (plan.get("boss_attempts") or {}).get(act) if kind == "boss" else None
            # main-v20: repeated boss tries draw at a declared sampling temperature.
            temperature = float(plan.get("boss_temperature") or 1.0)
            for g, t in chosen:
                extra: dict[str, Any] = {}
                if "boss_attempts" in plan and kind == "boss":
                    fight = boss_at(g, t)
                    extra["boss"] = None if fight is None else boss_key(fight)[1]
                    if tries:
                        extra["attempts"] = int(tries)
                    if tries and int(tries) > 1 and temperature != 1.0:
                        extra["temperature"] = temperature
                fights.append(make_start(g, t, type=kind, **extra))
    lent_starts = int(plan.get("lent_starts") or 0)
    if lent_starts:
        # main-v39: Act 3 boss starts to fight again with human decks, drawn as the boss
        # practice starts are, one per game.
        here = [
            (g, t)
            for g in games
            for t in fight_starts(g)
            if g["steps"][t]["facts"].get("encounter") == "boss"
            and g["steps"][t]["facts"].get("act") == 3
            and boss_at(g, t) is not None
        ]
        weights = [start_weight(rates, g, t, {}) if weighted else 1.0 for g, t in here]
        lent = [
            {**s, "boss": boss_key(fight)[1]}
            for g, t in weighted_sample(here, weights, min(lent_starts, len(here)), rng)
            if (s := make_start(g, t, type="boss"))["map_row"] is not None
            and (fight := boss_at(g, t)) is not None
        ]
        if len(lent) < lent_starts:
            shortfall["lent:act3"] = lent_starts - len(lent)
        report["lent_fights"] = lent
    branches: list[dict[str, Any]] = []
    if not pairs_due(plan, from_round + 1):
        plan = {k: v for k, v in plan.items() if k not in PAIR_COUNTS}
    rest_hp = plan.get("rest_site_hp")
    plain = bool(plan.get("no_potion_pairs"))
    card_menu = plain_card_menu if plain else real_card_menu
    for kind, count in sorted((plan.get("branch_points") or {}).items()):
        eligible = [(g, t) for g in games for t in branch_points(g, (kind,))]
        no_potions = plain and kind in NO_POTION_KINDS
        accept: Accept = plain_menu if no_potions else lambda g, t: choices_at(g, t) >= 2
        if kind == "rest_site" and rest_hp:
            # main-v14: rest-site pairs never start at full HP, and a declared share of
            # them start at or above a declared HP fraction.
            eligible = [(g, t) for g, t in eligible if (hp_fraction(g, t) or 0.0) < 1.0]
            picked = draw_tiered(
                eligible,
                hp_at_least(float(rest_hp["at_least"])),
                float(rest_hp["share"]),
                count,
                accept,
                rng,
            )
        elif kind == "card_selection" and plan.get("real_card_pairs"):
            # main-v25: two different real cards (no cancel side; PickPairChooser).
            picked = draw(eligible, count, card_menu, rng)
        else:
            picked = draw(eligible, count, accept, rng)
        if len(picked) < count:
            shortfall[f"branch:{kind}"] = count - len(picked)
        cards: dict[str, Any] = (
            {"card_pick": True, "distinct": True}
            if kind == "card_selection" and plan.get("real_card_pairs")
            else {}
        )
        if no_potions:
            cards["no_potions"] = True
        if kind == "card_reward_selection" and plan.get("no_reclaim_all"):
            cards["no_reclaim"] = True
        branches.extend(make_start(g, t, type="branch", **cards) for g, t in picked)
    for pick, count in sorted((plan.get("pick_pairs") or {}).items()):
        # main-v14: two different card picks, both drawn from the policy, at removal or
        # upgrade menus (an ordinary pair; card_selection pairs draw from every kind).
        # main-v15 ("pick_distinct"): the two picks are different cards, not two copies
        # of one card (entity_policy.PickPairChooser), at menus offering two cards.
        if pick not in PICK_PROMPTS:
            raise ValueError(f"Unknown card-pick pair: {pick}")
        distinct = bool(plan.get("pick_distinct"))
        eligible = [(g, t) for g in games for t in branch_points(g, ("card_selection",))]
        test = (
            (lambda g, t, p=pick: card_menu(g, t, p))
            if plan.get("real_card_pairs")
            else pick_test(pick, distinct)
        )
        picked = draw(eligible, count, test, rng)
        if len(picked) < count:
            shortfall[f"pick:{pick}"] = count - len(picked)
        extra = {"distinct": True} if distinct else {}
        if plain:
            extra["no_potions"] = True
        branches.extend(make_start(g, t, type="branch", pick=pick, **extra) for g, t in picked)
    for potion, count in sorted((plan.get("potion_pairs") or {}).items()):
        if potion not in ("drink", "discard", "save"):
            raise ValueError(f"Unknown potion pair: {potion}")
        eligible = [(g, t) for g in games for t in potion_pair_points(g, potion)]
        share = plan.get("drink_elite_boss_share")
        if potion == "drink" and share is not None:
            # main-v14: a declared share of drink pairs start in elite or boss fights.
            picked = draw_tiered(
                eligible,
                lambda g, t: g["steps"][t]["facts"].get("encounter") in ("elite", "boss"),
                float(share),
                count,
                potion_test("drink"),
                rng,
            )
        else:
            picked = draw(eligible, count, potion_test(potion), rng)
        if len(picked) < count:
            shortfall[f"potion:{potion}"] = count - len(picked)
        if potion == "save":
            # main-v19: side 0 drinks now, side 1 keeps that potion through the next boss.
            branches.extend(
                make_start(g, t, type="branch", potion="save", hold_until="boss") for g, t in picked
            )
            continue
        branches.extend(make_start(g, t, type="branch", potion=potion) for g, t in picked)
    for kind, count in sorted((plan.get("shop_pairs") or {}).items()):
        # main-v18: shop pairs at menus that sell something (``shop_menu``).
        eligible = [(g, t) for g in games for t in removal_points(g)]
        picked = draw(eligible, count, shop_test(kind), rng)
        if len(picked) < count:
            shortfall[f"shop:{kind}"] = count - len(picked)
        shop_extra: dict[str, Any] = {"group": "buy"} if kind == "buy_or_not" else {"shop": "buy"}
        branches.extend(make_start(g, t, type="branch", **shop_extra) for g, t in picked)
    ancients = int(plan.get("ancient_pairs") or 0)
    if ancients:
        # main-v18: ordinary pairs at Ancients' offers, apart from the other events.
        eligible = [(g, t) for g in games for t in branch_points(g, ("event_option",))]
        picked = draw(
            eligible,
            ancients,
            (lambda g, t: ancient_menu(g, t) and plain_menu(g, t)) if plain else ancient_menu,
            rng,
        )
        if len(picked) < ancients:
            shortfall["ancient"] = ancients - len(picked)
        ordinary = {"no_potions": True} if plain else {}
        branches.extend(
            make_start(g, t, type="branch", ancient=True, **ordinary) for g, t in picked
        )
    rests = int(plan.get("rest_pairs") or 0)
    if rests:
        # main-v19: rest or something else (Smith) at rest sites offering both, at a
        # declared HP fraction or more, below full HP (a grouped pair, group "rest").
        floor = float((plan.get("rest_site_hp") or {}).get("at_least", 0.7))
        # main-v25: rest pairs at their own HP floor (main-v24's came from 40% up).
        floor = float(plan.get("rest_pair_hp", floor))
        eligible = [
            (g, t)
            for g in games
            for t in branch_points(g, ("rest_site",))
            if floor <= (hp_fraction(g, t) or 0.0) < 1.0
        ]
        picked = draw(eligible, rests, rest_menu, rng)
        if len(picked) < rests:
            shortfall["rest"] = rests - len(picked)
        # main-v25 ("three_way"): rest, Smith with one card, Smith with another.
        three = {"triple": True} if "rest" in (plan.get("three_way") or ()) else {}
        branches.extend(make_start(g, t, type="branch", group="rest", **three) for g, t in picked)
    skips = int(plan.get("skip_pairs") or 0)
    if skips:
        # main-v20: skip or take at card rewards offering Skip and cards only (a grouped
        # pair, group "skip": side 0 skips, side 1 takes a card).
        eligible = [(g, t) for g in games for t in branch_points(g, ("card_reward_selection",))]
        picked = draw(eligible, skips, skip_menu, rng)
        if len(picked) < skips:
            shortfall["skip"] = skips - len(picked)
        branches.extend(make_start(g, t, type="branch", group="skip") for g, t in picked)
    cancels = int(plan.get("cancel_pairs") or 0)
    if cancels:
        # main-v28: cancel or upgrade at the card menu after a campfire's Smith (a grouped
        # pair, group "cancel": side 0 cancels, side 1 upgrades a card).
        eligible = [(g, t) for g in games for t in branch_points(g, ("card_selection",))]
        picked = draw(eligible, cancels, cancel_menu, rng)
        if len(picked) < cancels:
            shortfall["cancel"] = cancels - len(picked)
        branches.extend(make_start(g, t, type="branch", group="cancel") for g, t in picked)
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
        # main-v25 ("three_way"): no removal, removing one card, removing another.
        three = {"triple": True} if "remove" in (plan.get("three_way") or ()) else {}
        branches.extend(make_start(g, t, type="branch", group="remove", **three) for g, t in picked)
    return {
        "schema_version": SOURCES_SCHEMA,
        "from_round": from_round,
        "games": len(games),
        "own_fights": fights,
        "branches": branches,
        "shortfall": shortfall,
        **({"scored_pairs": sorted(plan["scored_pairs"])} if plan.get("scored_pairs") else {}),
        **({"act_end_pairs": sorted(plan["act_end_pairs"])} if plan.get("act_end_pairs") else {}),
        **(
            {"two_point_pairs": sorted(plan["two_point_pairs"])}
            if plan.get("two_point_pairs")
            else {}
        ),
        **report,
    }


def start_weight(
    rates: dict[tuple[str, str], dict[str, Any]],
    g: dict[str, Any],
    t: int,
    focus: dict[str, float] | None = None,
) -> float:
    """A boss practice start's weight: its boss's smoothed loss rate this round, times
    the plan's declared focus for that boss (main-v19 ``boss_focus``, "act2:BOSS"; 1 when
    not named). The focus is fixed in the plan, never read from one start's outcome."""
    fight = boss_at(g, t)
    row = None if fight is None else rates.get(boss_key(fight))
    weight = 0.5 if row is None else float(row["weight"])
    if focus and fight is not None:
        act, boss = boss_key(fight)
        weight *= float(focus.get(f"act{act}:{boss}", 1.0))
    return max(weight, 1e-6)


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
        if result.get("temperature"):
            # main-v20: tries drawn at a sampling temperature.
            row["tempered"] = row.get("tempered", 0) + 1
        row["fights"] += 1
        row["failed"] += result["status"] == "failed"
        row["won"] += result["status"] == "fight_won"
    return out
