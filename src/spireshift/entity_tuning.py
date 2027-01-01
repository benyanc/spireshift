"""Live settings for an entity-learning run (main-v16): read between rounds.

A run that declares ``live_tuning`` keeps a settings file in its area (``tuning.json``).
The trainer reads it once per round, after the round's games come back and before its
practice and pair starts are chosen and its update runs, so one round's sources, credit
and update all use one set of values. A change never applies in the middle of a round.

Only the settings listed in ``FIELDS`` can change, each within its bounds. The file is
checked field by field. A field that is missing, of the wrong kind or out of bounds
keeps its previous value, and the problem is recorded; an unreadable file keeps every
previous value. No setting or mistake in the file can stop the run. Every round records
the exact values it used, the file's digest and any problems, so a run's history stays
exact.

One field is not a setting: ``stop_after_round`` asks the run to stop cleanly once a
round's update (and that round's test, if it has one) is saved. ``true`` stops after
the round now playing and is then set back to ``false`` by the run, so a restart goes
on; a round number stops after exactly that round. The round whose games come back
with a stop request starts no next round, so nothing is left half played; a request
made later stops at the same point and keeps the next round's finished games (with
``game_journal``) for the restart. Anything else (``false``, missing, a wrong value)
asks for no stop.

Learning rates follow schedules: a cosine from a starting rate down to a floor over a
number of rounds, worked out by the run each round. Editing ``rounds`` or ``floor``
continues the new cosine from the current rate (no jump). Editing ``start`` jumps to
it on purpose. ``hold: true`` keeps the current rate; ``hold: <rate>`` sets that rate;
``hold: false`` continues the cosine from wherever the rate then is.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from spireshift.entity_policy import EXPLORED
from spireshift.entity_ppo import Settings

TUNING_SCHEMA = "entity-live-tuning-v1"
SCHEDULES = ("learning_rate", "critic_learning_rate")
RATE_BOUNDS = (1e-6, 5e-4)
ROUND_BOUNDS = (1, 1000)
# Settings fields (entity_ppo.Settings) and their bounds.
NUMBERS: dict[str, tuple[float, float]] = {
    "entropy": (0.0, 0.1),  # outside fights
    "fight_entropy": (0.0, 0.1),
    "discard_entropy": (0.0, 0.1),
    "branch_weight_cap": (1.0, 128.0),
    "group_weight_cap": (1.0, 128.0),
    "run_lam": (0.5, 1.0),  # credit range for choices outside fights
    "target_kl": (0.002, 0.2),  # update-size cap: the update stops past this KL
    "clip": (0.05, 0.5),  # update-size cap per step (PPO clip)
}
# Settings left unset take another's value: written out as that value.
UNSET = {
    "fight_entropy": "entropy",
    "discard_entropy": "entropy",
    "group_weight_cap": "branch_weight_cap",
}
# Plan fields: pair counts per kind, boss practice weighting and starts per act.
COUNT_BOUNDS = (0, 64)
PAIR_KINDS: dict[str, frozenset[str]] = {
    "branch_points": frozenset(
        {
            "card_reward_selection",
            "rest_site",
            "shop_inventory",
            "event_option",
            "card_selection",
            "map_navigation",
            "relic_choice",
            "reward_claim",
        }
    ),
    "pick_pairs": frozenset({"remove", "upgrade"}),
    "potion_pairs": frozenset({"drink", "discard", "save"}),
}
BOSS_PRACTICE = ("loss_rate", "uniform")
BOSS_ACTS = frozenset({"1", "2", "3"})
BOSS_BOUNDS = (0, 32)
STOP_FIELD = "stop_after_round"  # a request, not a setting (see the module notes)
FIELDS = (
    *SCHEDULES,
    *NUMBERS,
    *PAIR_KINDS,
    "removal_pairs",
    "boss_practice",
    "boss_starts",
)
# main-v17: the critic's own phase and the floor fallback (entity_ppo.Settings), live in
# runs whose settings declare a critic phase (``critic_epochs`` above 0).
V17_NUMBERS: dict[str, tuple[float, float]] = {
    "floor_fallback": (0.0, 10.0),  # critic error allowed, in floor-average errors
    "critic_holdout": (0.02, 0.3),  # share of each round's runs held back
}
V17_INTEGERS: dict[str, tuple[int, int]] = {
    "critic_rounds": (1, 12),  # rounds of choices outside fights the critic learns from
    "critic_epochs": (1, 4),  # most passes per round
    "critic_patience": (1, 8),  # checks without a new best before it stops
}
V17_FIELDS = (*V17_NUMBERS, *V17_INTEGERS)
# main-v18: shop pairs at menus that sell something and pairs at Ancients' offers, live in
# runs whose plan declares them (entity_sources.SHOP_PAIRS, ``ancient_pairs``).
SHOP_KINDS = frozenset({"buy", "buy_or_not"})
V18_FIELDS = ("shop_pairs", "ancient_pairs")
# main-v19 (docs/entity-learning-v19.md), live in runs whose plan declares them: boss
# practice tries per start by act and a fixed focus per boss; the practice-group mix and
# the human-game share (entity_ppo.Settings); the pair menus scored at the next elite or
# boss; rest-or-not campfire pairs; the removal exploration of training runs.
V19_SETTINGS: dict[str, tuple[float, float]] = {
    "practice_group_mix": (0.0, 1.0),
    "human_share": (0.0, 2.0),
}
V19_PLAN = ("boss_attempts", "boss_focus", "scored_pairs", "rest_pairs", "explore_removal")
V19_FIELDS = (*V19_SETTINGS, *V19_PLAN)
ATTEMPT_BOUNDS = (1, 8)
FOCUS_BOUNDS = (0.0, 10.0)
EXPLORE_BOUNDS = (0.0, 0.3)
SCORED_MENUS = frozenset(
    {
        "card_reward_selection",
        "card_selection",
        "pick_remove",
        "pick_upgrade",
        "removal",
        "shop_buy",
        "shop_buy_or_not",
        "shop_inventory",
        "relic_choice",
        "rest_site",
        "rest_or_smith",
        "event_option",
        "ancient_event",
        "reward_claim",
        "map_navigation",
        "skip_or_take",
        "upgrade_or_cancel",
    }
)
# main-v20 (docs/entity-learning-v20.md), live in runs whose plan declares them: the
# closeness credit of lost practice tries (entity_ppo.Settings.practice_close), the
# sampling temperature of repeated boss tries, skip-or-take card-reward pairs, and the
# pair menus followed to the end of the act.
V20_SETTINGS: dict[str, tuple[float, float]] = {"practice_close": (0.0, 3.0)}
V20_PLAN = ("boss_temperature", "skip_pairs", "act_end_pairs")
V20_FIELDS = (*V20_SETTINGS, *V20_PLAN)
TEMPERATURE_BOUNDS = (1.0, 3.0)
# main-v21 (docs/entity-learning-v21.md), live in runs whose plan declares two-point pairs:
# the death credit's weight (at most 1, so a death stays below a win), the share of a
# two-point pair's result taken at its next elite or boss fight, and those pairs' menus.
V21_SETTINGS: dict[str, tuple[float, float]] = {
    "death_credit": (0.0, 1.0),
    "two_point_split": (0.0, 1.0),
}
V21_PLAN = ("two_point_pairs",)
V21_FIELDS = (*V21_SETTINGS, *V21_PLAN)
# main-v24 (docs/entity-learning-v24.md), live in runs whose plan declares
# ``live_branch_share``: the share of a round's policy loss outside fights that goes to
# pair decisions (entity_ppo.Settings.branch_share). Below 1, so ordinary choices keep
# some weight; the weight caps stay separate live fields.
V24_SETTINGS: dict[str, tuple[float, float]] = {"branch_share": (0.0, 0.6)}
V24_FIELDS = (*V24_SETTINGS,)
# main-v27 (docs/entity-learning-v27.md), live in runs whose plan declares
# ``shadow_critic``: how the update's size is measured and the limit outside fights, which
# critic the credit outside fights uses, the which-is-better head's share of that credit,
# and the shadow critic's passes and patience (0 passes: it does not learn that round).
V27_NUMBERS: dict[str, tuple[float, float]] = {
    "big_picture_target_kl": (0.002, 0.5),
    "pair_head_mix": (0.0, 1.0),
}
V27_INTEGERS: dict[str, tuple[int, int]] = {
    "shadow_epochs": (0, 4),
    "shadow_patience": (1, 8),
}
V27_CHOICES: dict[str, tuple[str, ...]] = {
    "kl_measure": ("weighted", "levels"),
    "credit_critic": ("main", "shadow"),
}
V27_FIELDS = (*V27_NUMBERS, *V27_INTEGERS, *V27_CHOICES)
# main-v28 (docs/entity-learning-v28.md): the number of cancel-or-upgrade pairs at the
# Smith's card menu, live in runs whose plan declares it; and, in runs without a shadow
# critic that declare ``live_kl_levels``, the per-level update check of main-v27 (the
# shadow critic's own fields are left out: there is no shadow to switch to).
V28_PLAN = ("cancel_pairs",)
V28_KL = ("kl_measure", "big_picture_target_kl")
# main-v30 (docs/entity-learning-v30.md), live in runs whose plan declares
# ``live_pair_limits``: how many ordinary choices a directly compared pair counts for, and
# how hard near-certain and fast-moving answers outside fights are pushed back.
V30_SETTINGS: dict[str, tuple[float, float]] = {
    "pair_weight": (0.0, 64.0),
    "certainty_weight": (0.0, 0.5),
    "certainty_cap": (0.9, 0.9999),
    "move_weight": (0.0, 10.0),
    "move_limit": (0.1, 5.0),
}
V30_FIELDS = (*V30_SETTINGS,)
# main-v31 (docs/entity-learning-v31.md), live in runs whose plan declares
# ``live_near_credit``: the share of the credit outside fights that comes from what happens
# soon after a choice and how far that part reaches (entity_ppo.Settings), how many ordinary
# games a round plays, and the share of Smith choices backed out of above which, for several
# rounds and rising, the run stops itself (1: never; entity_training.drift_stop).
V31_SETTINGS: dict[str, tuple[float, float]] = {
    "near_share": (0.0, 1.0),
    "near_lam": (0.5, 1.0),
}
V31_PLAN = ("runs_per_round", "stop_smith_cancel")
V31_FIELDS = (*V31_SETTINGS, *V31_PLAN)
# main-v32 (docs/entity-learning-v32.md), live in runs whose plan declares
# ``live_faster_learning``: passes over each round's choices, the share of very sure fight
# choices read, how much a tried answer counts at least (entity_ppo.Settings), and how often
# training games try any answer outside fights (entity_policy.Chooser.explore_any).
V32_SETTINGS: dict[str, tuple[float, float]] = {
    "sure_share": (0.05, 1.0),
    "tried_weight": (0.0, 1.0),
}
V32_INTEGERS: dict[str, tuple[int, int]] = {"epochs": (1, 4), "policy_minibatch": (512, 8192)}
V32_PLAN = ("explore_any",)
V32_FIELDS = (*V32_SETTINGS, *V32_INTEGERS, *V32_PLAN)
TRY_BOUNDS = (0.0, 0.1)
# main-v33 (docs/entity-learning-v33.md), live in runs whose plan declares it: how often
# training games try any answer at single menus, in place of ``explore_any`` there
# (entity_policy.Chooser.explore_menus).
V33_PLAN = ("explore_menus",)
MENU_TRY_BOUNDS = (0.0, 0.25)
# main-v34 (docs/entity-learning-v34.md), live in runs whose plan declares
# ``live_odds_floor``: the odds under which an answer outside fights is no longer pushed
# down for a bad try, and how strongly it is lifted back (entity_ppo.Settings).
V34_SETTINGS: dict[str, tuple[float, float]] = {
    "odds_floor": (0.0, 0.01),
    "lift_weight": (0.0, 1.0),
    "hold_fights": (0.0, 10.0),
}
# main-v35 (docs/entity-learning-v35.md), live in runs whose plan declares ``themes``: the
# share of training games with a card theme, the coin's chance at a card reward showing it
# (entity_themes), and the near-term share of those rewards' credit (entity_ppo.Settings).
V35_PLAN: dict[str, tuple[float, float]] = {"theme_share": (0.0, 0.5), "theme_rate": (0.0, 0.75)}
V35_SETTINGS: dict[str, tuple[float, float]] = {"theme_near_share": (0.0, 1.0)}
V35_FIELDS = (*V35_PLAN, *V35_SETTINGS)
# main-v36 (docs/entity-learning-v36.md), live in runs whose plan declares ``card_scores``:
# how strongly card rewards are pulled toward the critic's favourites (0: off), the forecast
# gap worth a factor e in the odds, and the last act it is done in (entity_ppo.Settings).
V36_SETTINGS: dict[str, tuple[float, float]] = {
    "score_weight": (0.0, 100.0),
    "score_temperature": (0.005, 1.0),
}
V36_INTEGERS: dict[str, tuple[int, int]] = {"score_last_act": (1, 3)}
V36_FIELDS = (*V36_SETTINGS, *V36_INTEGERS)
# main-v37 (docs/entity-learning-v37.md), live in runs whose plan declares ``deck_lessons``:
# the lessons that show one card offer behind several decks (entity_ppo.Settings).
V37_SETTINGS: dict[str, tuple[float, float]] = {
    "deck_rate": (0.0, 1e-3),
    "deck_temperature": (0.002, 1.0),
    "deck_change_weight": (0.0, 10.0),
    "deck_anchor": (0.0, 10.0),
}
V37_INTEGERS: dict[str, tuple[int, int]] = {
    "deck_offers": (1, 5000),
    "deck_others": (1, 5),
    "deck_passes": (1, 5),
    "deck_last_act": (1, 3),
}
V37_FIELDS = (*V37_SETTINGS, *V37_INTEGERS)
# main-v38 (docs/entity-learning-v38.md), live in runs whose plan declares ``deck_steady``: the
# lessons keep the player's other choices as sure as they were.
V38_SETTINGS: dict[str, tuple[float, float]] = {"deck_steady": (0.0, 20.0)}
V38_INTEGERS: dict[str, tuple[int, int]] = {"deck_closing": (0, 200)}
V38_FIELDS = (*V38_SETTINGS, *V38_INTEGERS)
# main-v39 (docs/entity-learning-v39.md), live in runs whose plan declares it: how many of
# a round's Act 3 boss starts are fought again with human decks (0: none).
V39_PLAN = ("lent_starts",)
LENT_BOUNDS = (0, 200)
# main-v40 (docs/entity-learning-v40.md), live in runs whose plan declares it: compared pairs
# are played in every this-many-th round (1: every round).
V40_PLAN = ("pairs_every",)
PAIRS_EVERY_BOUNDS = (1, 50)
RUNS_BOUNDS = (8, 1536)
SHARE_BOUNDS = (0.0, 1.0)
ALL_FIELDS = (
    *FIELDS,
    *V17_FIELDS,
    *V18_FIELDS,
    *V19_FIELDS,
    *V20_FIELDS,
    *V21_FIELDS,
    *V24_FIELDS,
    *V27_FIELDS,
    *V28_PLAN,
    *V30_FIELDS,
    *V31_FIELDS,
    *V32_FIELDS,
    *V33_PLAN,
    *V34_SETTINGS,
    *V35_FIELDS,
    *V36_FIELDS,
    *V37_FIELDS,
    *V38_FIELDS,
    *V39_PLAN,
    *V40_PLAN,
)


def defaults(
    plan: dict[str, Any],
    settings: Settings,
    player_rate: float,
    critic_rate: float | None = None,
) -> dict[str, Any]:
    """The file a run writes when it first starts: the plan's values, with a schedule
    declared to start at "continue" starting at the rate the run it continues from had
    reached (``player_rate``; ``critic_rate`` for the critic's, main-v17)."""
    declared = plan["live_tuning"]
    out: dict[str, Any] = {"schema": TUNING_SCHEMA}
    for name in SCHEDULES:
        spec = dict(declared[name])
        if spec.get("start") == "continue":
            rate = player_rate if name == "learning_rate" else critic_rate
            if rate is None:
                raise ValueError(f"No earlier rate to continue {name} from")
            spec["start"] = rate
        out[name] = spec
    for name in NUMBERS:
        value = getattr(settings, name)
        # An unset value has the same effect as its fallback (entity_ppo.Settings).
        out[name] = value if value is not None else getattr(settings, UNSET[name])
    for name in PAIR_KINDS:
        out[name] = dict(plan.get(name) or {})
    out["removal_pairs"] = int(plan.get("removal_pairs") or 0)
    out["boss_practice"] = plan.get("boss_practice") or "uniform"
    out["boss_starts"] = dict((plan.get("own_fight_starts") or {}).get("boss") or {})
    if settings.critic_epochs > 0:
        for name in V17_FIELDS:
            out[name] = getattr(settings, name)
    if "shop_pairs" in plan:
        out["shop_pairs"] = dict(plan["shop_pairs"] or {})
    if "ancient_pairs" in plan:
        out["ancient_pairs"] = int(plan["ancient_pairs"] or 0)
    if "boss_attempts" in plan:
        for name in V19_SETTINGS:
            out[name] = getattr(settings, name)
        out["boss_attempts"] = dict(plan["boss_attempts"] or {})
        out["boss_focus"] = dict(plan.get("boss_focus") or {})
        out["scored_pairs"] = sorted(plan.get("scored_pairs") or [])
        out["rest_pairs"] = int(plan.get("rest_pairs") or 0)
        out["explore_removal"] = float(plan.get("explore_removal") or 0.0)
    if "boss_temperature" in plan:
        for name in V20_SETTINGS:
            out[name] = getattr(settings, name)
        out["boss_temperature"] = float(plan["boss_temperature"])
        out["skip_pairs"] = int(plan.get("skip_pairs") or 0)
        out["act_end_pairs"] = sorted(plan.get("act_end_pairs") or [])
    if "two_point_pairs" in plan:
        for name in V21_SETTINGS:
            out[name] = getattr(settings, name)
        out["two_point_pairs"] = sorted(plan.get("two_point_pairs") or [])
    if plan.get("live_branch_share"):
        for name in V24_SETTINGS:
            out[name] = getattr(settings, name)
    if plan.get("shadow_critic"):
        for name in V27_FIELDS:
            out[name] = getattr(settings, name)
    elif plan.get("live_kl_levels"):
        for name in V28_KL:
            out[name] = getattr(settings, name)
    if plan.get("live_pair_limits"):
        for name in V30_SETTINGS:
            out[name] = getattr(settings, name)
    if plan.get("live_near_credit"):
        for name in V31_SETTINGS:
            out[name] = getattr(settings, name)
        out["runs_per_round"] = int(plan["runs_per_round"])
        out["stop_smith_cancel"] = float(plan["stop_smith_cancel"])
    if plan.get("live_faster_learning"):
        for name in (*V32_SETTINGS, *V32_INTEGERS):
            out[name] = getattr(settings, name)
        out["explore_any"] = float(plan["explore_any"])
    if "explore_menus" in plan:
        out["explore_menus"] = dict(plan["explore_menus"])
    if plan.get("live_odds_floor"):
        for name in V34_SETTINGS:
            out[name] = getattr(settings, name)
    if plan.get("themes"):
        for name in V35_PLAN:
            out[name] = float(plan[name])
        for name in V35_SETTINGS:
            out[name] = getattr(settings, name)
    if plan.get("card_scores"):
        for name in V36_FIELDS:
            out[name] = getattr(settings, name)
    if plan.get("deck_lessons"):
        for name in V37_FIELDS:
            out[name] = getattr(settings, name)
    if plan.get("deck_steady"):
        for name in V38_FIELDS:
            out[name] = getattr(settings, name)
    if "cancel_pairs" in plan:
        out["cancel_pairs"] = int(plan["cancel_pairs"] or 0)
    if "lent_starts" in plan:
        out["lent_starts"] = int(plan["lent_starts"] or 0)
    if "pairs_every" in plan:
        out["pairs_every"] = int(plan["pairs_every"])
    problems = check(out, out)[1]
    if problems:
        raise ValueError(f"The declared live settings are out of bounds: {problems}")
    return out


def number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def within(value: Any, bounds: tuple[float, float]) -> bool:
    return number(value) and bounds[0] <= value <= bounds[1]


def check_schedule(spec: Any) -> str | None:
    """None when ``spec`` is a valid learning-rate schedule, else what is wrong."""
    if not isinstance(spec, dict):
        return "not an object"
    unknown = set(spec) - {"start", "rounds", "floor", "hold"}
    if unknown:
        return f"unknown keys {sorted(unknown)}"
    if not within(spec.get("start"), RATE_BOUNDS) or not within(spec.get("floor"), RATE_BOUNDS):
        return f"start and floor must be rates in {RATE_BOUNDS}"
    rounds = spec.get("rounds")
    if (
        not isinstance(rounds, int)
        or isinstance(rounds, bool)
        or not (ROUND_BOUNDS[0] <= rounds <= ROUND_BOUNDS[1])
    ):
        return f"rounds must be a whole number in {ROUND_BOUNDS}"
    hold = spec.get("hold", False)
    if not isinstance(hold, bool) and not within(hold, RATE_BOUNDS):
        return f"hold must be true, false or a rate in {RATE_BOUNDS}"
    return None


def check_counts(name: str, value: Any) -> str | None:
    if not isinstance(value, dict):
        return "not an object"
    unknown = set(value) - PAIR_KINDS[name]
    if unknown:
        return f"unknown kinds {sorted(unknown)}"
    bad = [k for k, v in value.items() if not isinstance(v, int) or not within(v, COUNT_BOUNDS)]
    return f"counts must be whole numbers in {COUNT_BOUNDS}: {sorted(bad)}" if bad else None


def check_field(name: str, value: Any) -> str | None:
    """None when ``value`` is valid for field ``name``, else what is wrong."""
    if name in SCHEDULES:
        return check_schedule(value)
    if name in NUMBERS:
        return None if within(value, NUMBERS[name]) else f"must be a number in {NUMBERS[name]}"
    if name in PAIR_KINDS:
        return check_counts(name, value)
    if name in V19_SETTINGS:
        ok = within(value, V19_SETTINGS[name])
        return None if ok else f"must be a number in {V19_SETTINGS[name]}"
    if name in V20_SETTINGS:
        ok = within(value, V20_SETTINGS[name])
        return None if ok else f"must be a number in {V20_SETTINGS[name]}"
    if name in V21_SETTINGS:
        ok = within(value, V21_SETTINGS[name])
        return None if ok else f"must be a number in {V21_SETTINGS[name]}"
    if name in V24_SETTINGS:
        ok = within(value, V24_SETTINGS[name])
        return None if ok else f"must be a number in {V24_SETTINGS[name]}"
    if name in V30_SETTINGS:
        ok = within(value, V30_SETTINGS[name])
        return None if ok else f"must be a number in {V30_SETTINGS[name]}"
    if name in V31_SETTINGS:
        ok = within(value, V31_SETTINGS[name])
        return None if ok else f"must be a number in {V31_SETTINGS[name]}"
    if name in V32_SETTINGS:
        ok = within(value, V32_SETTINGS[name])
        return None if ok else f"must be a number in {V32_SETTINGS[name]}"
    if name in V34_SETTINGS:
        ok = within(value, V34_SETTINGS[name])
        return None if ok else f"must be a number in {V34_SETTINGS[name]}"
    if name in V35_FIELDS:
        bounds = {**V35_PLAN, **V35_SETTINGS}[name]
        return None if within(value, bounds) else f"must be a number in {bounds}"
    if name in V36_SETTINGS:
        ok = within(value, V36_SETTINGS[name])
        return None if ok else f"must be a number in {V36_SETTINGS[name]}"
    if name in V36_INTEGERS:
        ok = isinstance(value, int) and within(value, V36_INTEGERS[name])
        return None if ok else f"must be a whole number in {V36_INTEGERS[name]}"
    if name in V37_SETTINGS:
        ok = within(value, V37_SETTINGS[name])
        return None if ok else f"must be a number in {V37_SETTINGS[name]}"
    if name in V37_INTEGERS:
        ok = isinstance(value, int) and within(value, V37_INTEGERS[name])
        return None if ok else f"must be a whole number in {V37_INTEGERS[name]}"
    if name in V38_SETTINGS:
        ok = within(value, V38_SETTINGS[name])
        return None if ok else f"must be a number in {V38_SETTINGS[name]}"
    if name in V38_INTEGERS:
        ok = isinstance(value, int) and within(value, V38_INTEGERS[name])
        return None if ok else f"must be a whole number in {V38_INTEGERS[name]}"
    if name in V32_INTEGERS:
        ok = isinstance(value, int) and within(value, V32_INTEGERS[name])
        return None if ok else f"must be a whole number in {V32_INTEGERS[name]}"
    if name == "lent_starts":
        ok = isinstance(value, int) and within(value, LENT_BOUNDS)
        return None if ok else f"must be a whole number in {LENT_BOUNDS}"
    if name == "pairs_every":
        ok = isinstance(value, int) and within(value, PAIRS_EVERY_BOUNDS)
        return None if ok else f"must be a whole number in {PAIRS_EVERY_BOUNDS}"
    if name == "explore_any":
        return None if within(value, TRY_BOUNDS) else f"must be a number in {TRY_BOUNDS}"
    if name == "explore_menus":
        if not isinstance(value, dict) or set(value) - EXPLORED:
            return f"must map menus {sorted(EXPLORED)} to shares"
        ok = all(within(v, MENU_TRY_BOUNDS) for v in value.values())
        return None if ok else f"shares must be numbers in {MENU_TRY_BOUNDS}"
    if name == "runs_per_round":
        ok = isinstance(value, int) and within(value, RUNS_BOUNDS)
        return None if ok else f"must be a whole number in {RUNS_BOUNDS}"
    if name == "stop_smith_cancel":
        return None if within(value, SHARE_BOUNDS) else f"must be a number in {SHARE_BOUNDS}"
    if name in V27_NUMBERS:
        ok = within(value, V27_NUMBERS[name])
        return None if ok else f"must be a number in {V27_NUMBERS[name]}"
    if name in V27_INTEGERS:
        ok = isinstance(value, int) and within(value, V27_INTEGERS[name])
        return None if ok else f"must be a whole number in {V27_INTEGERS[name]}"
    if name in V27_CHOICES:
        ok = value in V27_CHOICES[name]
        return None if ok else f"must be one of {list(V27_CHOICES[name])}"
    if name == "boss_temperature":
        ok = within(value, TEMPERATURE_BOUNDS)
        return None if ok else f"must be a number in {TEMPERATURE_BOUNDS}"
    if name == "explore_removal":
        return None if within(value, EXPLORE_BOUNDS) else f"must be a number in {EXPLORE_BOUNDS}"
    if name == "boss_attempts":
        if not isinstance(value, dict) or set(value) - BOSS_ACTS:
            return f"must map acts {sorted(BOSS_ACTS)} to tries"
        ok = all(isinstance(v, int) and within(v, ATTEMPT_BOUNDS) for v in value.values())
        return None if ok else f"tries must be whole numbers in {ATTEMPT_BOUNDS}"
    if name == "boss_focus":
        if not isinstance(value, dict):
            return "not an object"
        bad = [
            k
            for k, v in value.items()
            if not isinstance(k, str)
            or k[:4] not in ("act1", "act2", "act3")
            or k[4:5] != ":"
            or not within(v, FOCUS_BOUNDS)
        ]
        return f"keys must be act<N>:<BOSS> with numbers in {FOCUS_BOUNDS}: {bad}" if bad else None
    if name in ("scored_pairs", "act_end_pairs", "two_point_pairs"):
        if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
            return "must be a list of menu names"
        unknown = set(value) - SCORED_MENUS
        return f"unknown menus {sorted(unknown)}" if unknown else None
    if name in ("removal_pairs", "ancient_pairs", "rest_pairs", "skip_pairs", "cancel_pairs"):
        ok = isinstance(value, int) and within(value, COUNT_BOUNDS)
        return None if ok else f"must be a whole number in {COUNT_BOUNDS}"
    if name == "shop_pairs":
        if not isinstance(value, dict):
            return "not an object"
        unknown = set(value) - SHOP_KINDS
        if unknown:
            return f"unknown kinds {sorted(unknown)}"
        bad = [k for k, v in value.items() if not isinstance(v, int) or not within(v, COUNT_BOUNDS)]
        return f"counts must be whole numbers in {COUNT_BOUNDS}: {sorted(bad)}" if bad else None
    if name == "boss_practice":
        return None if value in BOSS_PRACTICE else f"must be one of {list(BOSS_PRACTICE)}"
    if name in V17_NUMBERS:
        ok = within(value, V17_NUMBERS[name])
        return None if ok else f"must be a number in {V17_NUMBERS[name]}"
    if name in V17_INTEGERS:
        ok = isinstance(value, int) and within(value, V17_INTEGERS[name])
        return None if ok else f"must be a whole number in {V17_INTEGERS[name]}"
    if name == "boss_starts":
        if not isinstance(value, dict) or set(value) - BOSS_ACTS:
            return f"must map acts {sorted(BOSS_ACTS)} to counts"
        ok = all(isinstance(v, int) and within(v, BOSS_BOUNDS) for v in value.values())
        return None if ok else f"counts must be whole numbers in {BOSS_BOUNDS}"
    return "not a live setting"


def check(raw: Any, previous: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """The values to use: each valid field of ``raw``, else its ``previous`` value."""
    if not isinstance(raw, dict):
        return copy.deepcopy(previous), ["the file is not a JSON object: every value kept"]
    values, problems = {}, []
    names = [name for name in ALL_FIELDS if name in previous]
    for name in names:
        if name not in raw:
            problems.append(f"{name}: missing, kept {previous[name]!r}")
            values[name] = copy.deepcopy(previous[name])
            continue
        wrong = check_field(name, raw[name])
        if wrong is not None:
            problems.append(f"{name}: {wrong}, kept {previous[name]!r}")
            values[name] = copy.deepcopy(previous[name])
        else:
            values[name] = copy.deepcopy(raw[name])
    for name in sorted(set(raw) - set(names) - {"schema", STOP_FIELD}):
        problems.append(f"{name}: not a live setting, ignored")
    return {"schema": TUNING_SCHEMA, **values}, problems


def read(path: Path, previous: dict[str, Any]) -> tuple[dict[str, Any], list[str], str | None]:
    """The settings file's values (checked against ``previous``), problems and digest."""
    try:
        data = path.read_bytes()
    except OSError as error:
        return copy.deepcopy(previous), [f"unreadable ({error}): every value kept"], None
    digest = "sha256:" + hashlib.sha256(data).hexdigest()
    try:
        raw = json.loads(data)
    except ValueError as error:
        return copy.deepcopy(previous), [f"not valid JSON ({error}): every value kept"], digest
    values, problems = check(raw, previous)
    return values, problems, digest


def stop_request(path: Path) -> tuple[bool | int | None, str | None]:
    """The file's stop request (``True``, a round number or None) and any problem."""
    try:
        raw = json.loads(path.read_bytes())
    except (OSError, ValueError) as error:
        return None, f"unreadable ({error})"
    value = raw.get(STOP_FIELD) if isinstance(raw, dict) else None
    if value is None or value is False:
        return None, None
    if value is True:
        return True, None
    if isinstance(value, int) and not isinstance(value, bool) and value >= 1:
        return value, None
    return None, f"{STOP_FIELD}: {value!r} is not true, false or a round number"


def cosine(anchor: float, floor: float, rounds: int, done: int) -> float:
    return floor + (anchor - floor) * 0.5 * (1 + math.cos(math.pi * min(done, rounds) / rounds))


def schedule_rate(
    spec: dict[str, Any], state: dict[str, Any] | None, r: int, current: float | None
) -> tuple[float, dict[str, Any]]:
    """Round r's learning rate under ``spec`` and the schedule's new state.

    ``state`` holds the spec last applied, the round it took effect and the rate it
    started from (None before the first round); ``current`` is the rate the last round
    used. A new spec starts its cosine from ``current``, unless its ``start`` changed
    (or there is no current rate yet): then from ``start``, a jump made on purpose."""
    if state is None or spec != state["spec"]:
        jump = state is None or current is None or spec["start"] != state["spec"]["start"]
        anchor = float(spec["start"]) if jump else float(current)  # type: ignore[arg-type]
        state = {"spec": copy.deepcopy(spec), "from_round": r, "from_rate": anchor}
    hold = spec.get("hold", False)
    if hold is True:
        rate = float(state["from_rate"])
    elif hold is not False:
        rate = float(hold)
    else:
        rate = cosine(
            float(state["from_rate"]),
            float(spec["floor"]),
            int(spec["rounds"]),
            r - state["from_round"],
        )
    return rate, state


def apply(
    settings: Settings, plan: dict[str, Any], values: dict[str, Any]
) -> tuple[Settings, dict[str, Any]]:
    """The run's settings and plan with the live values in place."""
    tuned = dataclasses.replace(
        settings,
        **{
            name: values[name]
            for name in (
                *NUMBERS,
                *V17_FIELDS,
                *V19_SETTINGS,
                *V20_SETTINGS,
                *V21_SETTINGS,
                *V24_SETTINGS,
                *V27_FIELDS,
                *V30_SETTINGS,
                *V31_SETTINGS,
                *V32_SETTINGS,
                *V32_INTEGERS,
                *V34_SETTINGS,
                *V35_SETTINGS,
                *V36_FIELDS,
                *V37_FIELDS,
                *V38_FIELDS,
            )
            if name in values
        },
    )
    out = dict(plan)
    for name in PAIR_KINDS:
        out[name] = dict(values[name])
    out["removal_pairs"] = values["removal_pairs"]
    out["boss_practice"] = values["boss_practice"]
    if "shop_pairs" in values:
        out["shop_pairs"] = dict(values["shop_pairs"])
    if "ancient_pairs" in values:
        out["ancient_pairs"] = values["ancient_pairs"]
    for name in (
        *V19_PLAN,
        *V20_PLAN,
        *V21_PLAN,
        *V28_PLAN,
        *V31_PLAN,
        *V32_PLAN,
        *V33_PLAN,
        *V35_PLAN,
        *V39_PLAN,
        *V40_PLAN,
    ):
        if name in values:
            out[name] = copy.deepcopy(values[name])
    starts = dict(plan.get("own_fight_starts") or {})
    starts["boss"] = dict(values["boss_starts"])
    out["own_fight_starts"] = starts
    return tuned, out


def changes(before: dict[str, Any] | None, after: dict[str, Any]) -> dict[str, list[Any]]:
    """The fields whose values differ from the last round's: name -> [before, after]."""
    if before is None:
        return {}
    return {
        name: [before.get(name), after[name]]
        for name in ALL_FIELDS
        if name in after and before.get(name) != after[name]
    }
