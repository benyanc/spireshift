"""The entity model as a full-menu game player, plus the experience it records.

The model samples over every candidate the effect-free cycle guard has not
proved to be a pure round trip. Sampling uses a declared per-game stream, so a
game can be reproduced from its seed, stream and weights. Delivered choices
alone advance the player's public memory (the guard), exactly like the
existing live policy. Multi-card answers are built factor by factor through
the existing answer planner and count as one native decision.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import random
import re
import zlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch

from spireshift.core.manifest import manifest_identifier
from spireshift.engine_neural import validate_public_input
from spireshift.entity_encoder import Encoded, encoder_for
from spireshift.entity_model import EntityPolicy, collate, model_identity
from spireshift.entity_themes import FORCED, OWN, reward_key, theme_answers
from spireshift.native_cycle_guard_v2 import CycleGuard
from spireshift.native_win4_plan import AnswerPolicy

CONTRACT = "entity_transformer_full_menu_guarded_v1"
SHARED_INPUT_CONTRACT = "official_cli_shared_public_graph_v1"


class Player:
    """Frozen weights for play; never updated while a game is running."""

    def __init__(self, module: EntityPolicy, greedy: bool = False) -> None:
        module.eval()
        self.module = module
        self.model_id = model_identity(module)
        self.greedy = greedy
        self.encode = encoder_for(module.config.encoder)

    def score(self, encoded: Encoded) -> tuple[list[float], list[float]]:
        with torch.inference_mode():
            logits, values = self.module(collate([encoded]))
        return logits[0].tolist(), values[0].tolist()

    def validate(self, public: dict[str, Any]) -> None:
        validate_public_input(public)


@dataclass
class Scored:
    effective: bytes  # compressed guarded public input, re-encoded exactly by the learner
    encoded: Encoded
    action: int  # index in the effective (guarded) menu
    log_probability: float
    value: float
    discard: tuple[int, ...] = ()  # potion Discard answers in the effective menu
    # main-v26: the situation a situated draw was keyed by (Chooser.situated), else "".
    draw: str = ""


def potion_answers(public: dict[str, Any]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Indices of the menu's potion answers: (drink, discard). A potion is drunk with the
    verb "use"; its discard is the potion's "activate" answer the game labels "Discard"."""
    use: list[int] = []
    discard: list[int] = []
    for i, candidate in enumerate(public["candidates"]):
        subject = candidate.get("subject") or {}
        if subject.get("role") != "potion":
            continue
        if candidate.get("verb") == "use":
            use.append(i)
        elif candidate.get("verb") == "activate" and str(candidate.get("label") or "").startswith(
            "Discard "
        ):
            discard.append(i)
    return tuple(use), tuple(discard)


def removal_answers(public: dict[str, Any]) -> tuple[int, ...]:
    """Indices of the menu's card-removal answers: a shop's removal service (subject role
    "card_removal"), which opens the card list of the deck."""
    return tuple(
        i
        for i, candidate in enumerate(public["candidates"])
        if (candidate.get("subject") or {}).get("role") == "card_removal"
    )


# main-v18: what a shop can sell (a purchase answer's subject role).
PURCHASE_ROLES = frozenset({"card", "relic", "potion"})


def purchase_answers(public: dict[str, Any]) -> tuple[int, ...]:
    """Indices of a shop menu's purchases (main-v18): answers that buy a card, a relic or
    a potion (subject role card, relic or potion, labelled "Buy ... for N gold"). A
    potion's Use or Discard, the card removal and closing the shop are not purchases."""
    if public["context"]["interaction"].get("kind") != "shop_inventory":
        return ()
    return tuple(
        i
        for i, candidate in enumerate(public["candidates"])
        if (candidate.get("subject") or {}).get("role") in PURCHASE_ROLES
        and str(candidate.get("label") or "").startswith("Buy ")
    )


def rest_answers(public: dict[str, Any]) -> tuple[int, ...]:
    """Indices of a rest site's Rest answers (main-v19), at a rest site that also offers
    Smith (an upgrade); empty anywhere else."""
    if public["context"]["interaction"].get("kind") != "rest_site":
        return ()
    labels = [str(c.get("label") or "") for c in public["candidates"]]
    if "Smith" not in labels:
        return ()
    return tuple(i for i, label in enumerate(labels) if label == "Rest")


def smith_answers(public: dict[str, Any]) -> tuple[int, ...]:
    """main-v27: indices of a rest site's Smith answers (at a rest site that also offers
    Rest); empty anywhere else."""
    if public["context"]["interaction"].get("kind") != "rest_site":
        return ()
    labels = [str(c.get("label") or "") for c in public["candidates"]]
    if "Rest" not in labels:
        return ()
    return tuple(i for i, label in enumerate(labels) if label == "Smith")


def card_claims(public: dict[str, Any]) -> tuple[int, ...]:
    """main-v27: indices of a reward list's card rewards (answers whose subject is a
    reward of kind "card", which open a card reward); empty anywhere else."""
    if public["context"]["interaction"].get("kind") != "reward_claim":
        return ()
    out = []
    for i, candidate in enumerate(public["candidates"]):
        subject = candidate.get("subject") or {}
        if (
            subject.get("role") == "reward"
            and (subject.get("properties") or {}).get("kind") == "card"
        ):
            out.append(i)
    return tuple(out)


def skip_answers(public: dict[str, Any]) -> tuple[int, ...]:
    """Indices of a card reward's Skip answer (main-v20), at a card-reward menu whose
    every other answer takes a card ("Take ..."); empty anywhere else, so the rest of
    such a menu is exactly its cards."""
    if public["context"]["interaction"].get("kind") != "card_reward_selection":
        return ()
    labels = [str(c.get("label") or "") for c in public["candidates"]]
    skips = tuple(i for i, label in enumerate(labels) if label == "Skip")
    takes = [i for i, label in enumerate(labels) if label.startswith("Take ")]
    if not skips or not takes or len(skips) + len(takes) != len(labels):
        return ()
    return skips


def tempered(logs: list[float], temperature: float) -> list[float]:
    """main-v20: log-probabilities of the policy at a sampling temperature (each
    log-probability divided by it, renormalized); answers with probability 0 keep 0."""
    scaled = [v / temperature for v in logs]
    top = max(scaled)
    total = math.log(math.fsum(math.exp(v - top) for v in scaled if v != -math.inf)) + top
    return [v - total if v != -math.inf else -math.inf for v in scaled]


# Answer groups a grouped pair can draw side 0 from (side 1 draws from the rest).
# main-v28: "cancel", the cancel of a card menu (side 1 draws among its cards only).
GROUPS = ("drink", "discard", "remove", "buy", "rest", "skip", "cancel")


def packed_digest(effective: dict[str, Any]) -> str:
    """A guarded menu's replay digest, computed from its packed bytes (the original)."""
    return effective_digest(pack(effective))


# main-v32: the menus ``Chooser.explore_any`` tries every answer of: the ones that decide the
# path and the deck. Collecting a fight's rewards and opening a chest are left out: leaving
# one behind teaches nothing.
EXPLORED = frozenset(
    {
        "card_reward_selection",
        "card_selection",
        "event_option",
        "map_navigation",
        "rest_site",
        "shop_inventory",
    }
)


@dataclass
class Chooser:
    model: Player
    seed: str
    navigation: CycleGuard = field(default_factory=CycleGuard)
    draws: int = 0
    last: Scored | None = None
    # The current menu's potion answers (drink, discard), set before each select.
    potions: tuple[tuple[int, ...], tuple[int, ...]] = ((), ())
    # The current menu's card-removal answers (main-v13), set before each select.
    removals: tuple[int, ...] = ()
    # The current menu's purchases (main-v18), set before each select.
    purchases: tuple[int, ...] = ()
    # main-v19: in training runs, at a shop menu offering the card removal, the draw
    # takes the removal with at least this probability (the rest of the time it is the
    # plain policy). The recorded probability is that of the mixture actually drawn
    # from, so the update weighs the step by policy / mixture like any other.
    explore_removal: float = 0.0
    # main-v25: a training run that takes the shop's card removal finishes it: until it
    # confirms a card, its card menus draw from the policy over the answers that do not
    # cancel (the card is still the policy's; the recorded probability is that of the
    # restricted draw, so the update weighs those steps by policy / restricted).
    finish_removal: bool = False
    removing: bool = False
    # main-v31, in place of ``finish_removal``: after a training run takes the shop's card
    # removal, its card menus draw an answer that does not back out with at least this
    # probability (the rest of the time the plain policy; the mixture is recorded). Forced
    # finishing taught that opening a removal pays, while the menu's own Cancel, which the
    # player always wants, was never drawn and so never learned about: tests opened
    # removals and backed out of every one. Now both ends are played and both teach.
    finish_rate: float = 0.0
    # main-v31 (game speedups v2): a menu with one possible answer is not scored: its
    # probability is 1 whatever the network says. Its recorded value is 0 (runs with a
    # separate critic value every menu anew).
    skip_single: bool = False
    # main-v32: outside fights (``fighting``, set by the game loop), at the menus named in
    # ``EXPLORED``, a training run's draw is with this probability an even pick among the
    # menu's answers other than using or discarding a potion, whatever the policy thinks of
    # them. The mixture is recorded. 0: off.
    explore_any: float = 0.0
    # main-v33: that probability at single menus of ``EXPLORED``, in place of
    # ``explore_any`` there (menu kind to share). Never changed in place. Empty: off.
    explore_menus: dict[str, float] = field(default_factory=dict)
    # main-v35 (entity_themes): this training game's card theme ("": none). At a card reward
    # outside fights showing cards of the theme, a coin with chance ``theme_rate`` decides
    # whether the game takes one of them (an even pick) or the player answers as always. One
    # toss per reward (``theme_seen``, replaced, never changed in place); the probability of
    # the whole mixture is recorded. ``theme_pick``: how this menu was answered ("": no toss).
    theme: str = ""
    theme_rate: float = 0.0
    theme_seen: frozenset[str] = frozenset()
    theme_pick: str = ""
    fighting: bool = True
    # The current menu's Rest answers at a rest site offering Smith (main-v19).
    rests: tuple[int, ...] = ()
    # The current menu's Skip answer at a card reward offering only cards (main-v20).
    skips: tuple[int, ...] = ()
    # The current menu's Smith answers at a rest site offering Rest (main-v27).
    smiths: tuple[int, ...] = ()
    # main-v20: a sampling temperature for repeated boss practice tries (1: the policy).
    # The recorded probability is that of the tempered draw, so the update weighs the
    # step by policy / tempered like any other off-policy step. Greedy play ignores it.
    temperature: float = 1.0
    # main-v26: a branch side's draws after its first answer are keyed by the situation
    # (act, floor, menu kind, combat round, and how many draws this side made in that
    # situation) instead of a running count, so the two sides of a pair use the same luck
    # again from the next floor or fight turn after one of them took an extra step
    # (entity_game.BranchAnswer sets it with the common stream). ``seen`` counts this
    # floor's draws by situation; it is replaced, never changed in place, so a shallow
    # copy of the chooser (entity_choice_fast.trial_copy) stays independent.
    situated: bool = False
    seen: dict[str, int] = field(default_factory=dict)
    seen_where: str = ""
    label: str = ""
    # main-v29 (reports only): what the policy itself wanted, whatever was then drawn: for
    # each answer group ``watched`` names, the menus offering it and the summed policy
    # probability. Training runs draw some answers more often than the policy would
    # (``explore_removal``), so counting what was chosen hid that the player had all but
    # stopped removing cards. Replaced, never changed in place (like ``seen``).
    shares: dict[str, tuple[int, float]] = field(default_factory=dict)
    # How a screen's id and a replayed menu's digest are computed. The defaults are
    # the original functions; entity_choice_fast passes exact, faster equivalents.
    identify: Callable[[Any], str] = manifest_identifier
    menu_digest: Callable[[dict[str, Any]], str] = packed_digest

    def __call__(self, public: dict[str, Any]) -> dict[str, Any]:
        effective, indices, forced = self.navigation.view(public)
        if forced or not effective["candidates"]:
            raise ValueError("The entity player owns every unforced, nonempty menu")
        encoded = self.model.encode(effective)
        if self.skip_single and len(effective["candidates"]) == 1:
            logs, values = [0.0], [0.0]
        else:
            logits, values = self.model.score(encoded)
            top = max(logits)
            total = math.log(math.fsum(math.exp(v - top) for v in logits)) + top
            logs = [v - total for v in logits]
        if self.situated:
            where, here = situation(effective)
            seen = self.seen if where == self.seen_where else {}
            n = seen.get(here, 0)
            self.seen, self.seen_where = {**seen, here: n + 1}, where
            self.label = f"{here}|{n}"
            key = f"{CONTRACT}|{self.seed}|{self.label}"
        else:
            key = f"{CONTRACT}|{self.seed}|{self.draws}"
        self.draws += 1
        self.potions = potion_answers(effective)
        self.removals = removal_answers(effective)
        self.purchases = purchase_answers(effective)
        self.rests = rest_answers(effective)
        self.skips = skip_answers(effective)
        self.smiths = smith_answers(effective)
        self.shares = self.watched(effective, logs)
        self.theme_pick = ""
        behavior = logs
        if self.explore_removal and self.removals and not self.model.greedy:
            behavior = removal_mixture(logs, self.removals, self.explore_removal)
            if tried := self.tried(effective):
                behavior = even_mixture(behavior, tried, self.try_share(effective))
            selected = sample(behavior, uniform(key))
        elif self.temperature != 1.0 and not self.model.greedy:
            behavior = tempered(logs, self.temperature)
            selected = sample(behavior, uniform(key))
        elif (allowed := self.restricted(effective)) is not None and not self.model.greedy:
            # main-v23: a branch side committed to finish an answer (``PairChooser``)
            # draws from the policy over the allowed answers; the recorded probability
            # is that of the restricted draw.
            if self.finish_rate:
                behavior = removal_mixture(logs, allowed, self.finish_rate)
                selected = sample(behavior, uniform(key))
            else:
                behavior = restricted_logs(logs, allowed)
                selected = sample_within(logs, allowed, uniform(key))
        elif themed := self.theme_offers(effective):
            if tried := self.tried(effective):
                behavior = even_mixture(logs, tried, self.try_share(effective))
            own = behavior
            behavior = even_mixture(own, themed, self.theme_rate)
            if uniform(f"{key}|theme") < self.theme_rate:
                selected = themed[int(uniform(f"{key}|theme-card") * len(themed))]
                self.theme_pick = FORCED
            else:
                selected = sample(own, uniform(key))
                self.theme_pick = OWN
        elif tried := self.tried(effective):
            behavior = even_mixture(logs, tried, self.try_share(effective))
            selected = sample(behavior, uniform(key))
        else:
            selected = self.select_menu(effective, logs, key)
        self.answered(effective, selected)
        self.last = Scored(
            pack(effective),
            encoded,
            selected,
            behavior[selected],
            values[0],
            self.potions[1],
            self.label if self.situated else "",
        )
        action = indices[selected]
        self.navigation.advance(public, action)
        return {
            "action_index": action,
            "effective_action_index": selected,
            "model_id": self.model.model_id,
            "public_input_id": self.identify(public),
            "effective_input_id": self.identify(effective),
            "withheld_effect_free_actions": len(public["candidates"]) - len(indices),
            "navigation_only": False,
            "policy_contract": CONTRACT,
            "behavior": "greedy" if self.model.greedy else "sampled_softmax",
            "log_probability": 0.0 if self.model.greedy else behavior[selected],
            "policy_log_probability": logs[selected],
            "value": values[0],
            "draw_key": key,
            "optimizer_updates": 0,
        }

    def theme_offers(self, effective: dict[str, Any]) -> tuple[int, ...]:
        """main-v35: the answers taking a card of this game's theme, at a card reward whose
        coin has not been tossed yet; none anywhere else, in fights or in tests."""
        if not self.theme or not self.theme_rate or self.fighting or self.model.greedy:
            return ()
        found = theme_answers(effective, self.theme)
        if not found or (reward := reward_key(effective)) in self.theme_seen:
            return ()
        self.theme_seen = self.theme_seen | {reward}
        return found

    def tried(self, effective: dict[str, Any]) -> tuple[int, ...]:
        """main-v32: the answers ``explore_any`` picks among at this menu (none: off)."""
        if self.fighting or self.model.greedy or not self.try_share(effective):
            return ()
        potions = {*self.potions[0], *self.potions[1]}
        group = tuple(i for i in range(len(effective["candidates"])) if i not in potions)
        return group if len(group) > 1 else ()

    def try_share(self, effective: dict[str, Any]) -> float:
        """How often this menu's draw is an even pick: ``explore_any``, or the menu's own
        share where ``explore_menus`` names it (main-v33); 0 at menus not explored."""
        kind = str(effective["context"]["interaction"].get("kind"))
        return self.explore_menus.get(kind, self.explore_any) if kind in EXPLORED else 0.0

    def watched(self, effective: dict[str, Any], logs: list[float]) -> dict[str, tuple[int, float]]:
        """``shares`` with this menu's watched answer groups added."""
        groups = {
            "removal": self.removals,
            "purchase": self.purchases,
            "rest": self.rests,
            "smith": self.smiths,
            "skip": self.skips,
        }
        found = {k: v for k, v in groups.items() if 0 < len(v) < len(effective["candidates"])}
        if not found:
            return self.shares
        out = dict(self.shares)
        for name, group in found.items():
            menus, total = out.get(name, (0, 0.0))
            out[name] = (menus + 1, total + math.fsum(math.exp(logs[i]) for i in group))
        return out

    def select_menu(self, effective: dict[str, Any], logs: list[float], key: str) -> int:
        """The answer for a guarded menu; choosers that look at the menu itself
        (``HoldPairChooser``) override this, the others only ``select``."""
        return self.select(logs, key)

    def restricted(self, effective: dict[str, Any]) -> tuple[int, ...] | None:
        """The answers this menu's draw is limited to, or None for the whole policy."""
        if not self.removing:
            return None
        allowed = upgrade_answers(effective)
        if allowed is None:
            self.removing = False  # the removal's card menus are over
        return allowed

    def answered(self, effective: dict[str, Any], selected: int) -> None:
        """Called with each menu's answer (``PairChooser`` follows a committed Smith;
        main-v25: a training run follows a removal it took to its confirm)."""
        if self.removing:
            if str(effective["candidates"][selected].get("verb")) in ("confirm", "cancel"):
                self.removing = False
        elif (self.finish_removal or self.finish_rate) and selected in self.removals:
            self.removing = True

    def select(self, logs: list[float], key: str) -> int:
        if self.model.greedy:
            return max(range(len(logs)), key=lambda i: (logs[i], -i))
        return sample(logs, uniform(key))


def removal_mixture(logs: list[float], group: Sequence[int], floor: float) -> list[float]:
    """main-v19: log-probabilities of drawing the removal ``group`` with probability at
    least ``floor``: (1 - floor) * policy + floor * policy restricted to the group (its
    answers in proportion to the policy, or evenly when the policy gives them 0).
    Answers the policy gives probability 0 outside the group (padded slots) keep 0."""
    probs = [math.exp(v) for v in logs]
    inside = math.fsum(probs[i] for i in group)
    if inside >= floor:
        return list(logs)
    members = set(group)
    out: list[float] = []
    for i, p in enumerate(probs):
        share = (p / inside if inside > 0.0 else 1.0 / len(members)) if i in members else 0.0
        q = (1 - floor) * p + floor * share
        out.append(math.log(q) if q > 0.0 else -math.inf)
    return out


def even_mixture(logs: list[float], group: Sequence[int], share: float) -> list[float]:
    """main-v32: log-probabilities of an even pick among ``group`` with probability
    ``share`` and a draw from ``logs`` the rest of the time."""
    members = set(group)
    out: list[float] = []
    for i, v in enumerate(logs):
        q = (1 - share) * math.exp(v) + (share / len(members) if i in members else 0.0)
        out.append(math.log(q) if q > 0.0 else -math.inf)
    return out


def restricted_logs(logs: list[float], allowed: Sequence[int]) -> list[float]:
    """Log-probabilities of the policy restricted to ``allowed`` (renormalized; the
    others -inf). When every allowed answer has probability 0, the one ``sample_within``
    takes gets probability 1."""
    scale = math.fsum(math.exp(logs[i]) for i in allowed)
    if not scale > 0.0:
        only = most_likely(logs, allowed)
        return [0.0 if i == only else -math.inf for i in range(len(logs))]
    members = set(allowed)
    total = math.log(scale)
    return [logs[i] - total if i in members else -math.inf for i in range(len(logs))]


def upgrade_answers(public: dict[str, Any]) -> tuple[int, ...] | None:
    """main-v23: at a card selection offering a cancel, the answers that do not cancel
    it (the cards to upgrade, or the confirm of a selected one); None anywhere else, or
    when only the cancel is offered."""
    if public["context"]["interaction"].get("kind") != "card_selection":
        return None
    verbs = [str(c.get("verb")) for c in public["candidates"]]
    if "cancel" not in verbs:
        return None
    keep = tuple(i for i, verb in enumerate(verbs) if verb != "cancel")
    return keep or None


def cancel_answers(public: dict[str, Any]) -> tuple[int, ...]:
    """main-v28: at a card selection offering a cancel and something else (the cards to
    upgrade or remove, or their confirms), the cancel answers; empty anywhere else."""
    if upgrade_answers(public) is None:
        return ()
    return tuple(i for i, c in enumerate(public["candidates"]) if str(c.get("verb")) == "cancel")


def situation(public: dict[str, Any]) -> tuple[str, str]:
    """main-v26: where a draw is made: (act and floor, that plus the menu kind and, in a
    fight, its combat round). Both sides of a pair reach the same floors and fight turns,
    so draws keyed by these line up again after one side took an extra step."""
    run = public["context"]["persistent"]["run"]
    interaction = public["context"]["interaction"]
    where = f"a{run['act']}|f{run['floor']}"
    context = (interaction.get("content") or {}).get("context") or {}
    turn = context.get("round") if isinstance(context, dict) else None
    here = f"{where}|{interaction['kind']}" + ("" if turn is None else f"|r{turn}")
    return where, here


def uniform(key: str) -> float:
    """The declared draw for one stream position (a fixed function of its key)."""
    return random.Random(int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big")).random()


def sample_within(logs: list[float], allowed: tuple[int, ...] | list[int], u: float) -> int:
    """Inverse-CDF sample from the policy restricted to ``allowed`` (renormalized).

    When every allowed answer has probability 0 in floating point (the policy is
    certain of an answer outside them), the allowed answer the policy rates highest is
    taken (ties: the first), instead of dividing by zero."""
    scale = math.fsum(math.exp(logs[i]) for i in allowed)
    if not scale > 0.0:
        return most_likely(logs, allowed)
    cumulative = 0.0
    for i in allowed:
        cumulative += math.exp(logs[i]) / scale
        if u < cumulative:
            return i
    return allowed[-1]


def sample(logs: list[float], u: float, excluded: int | None = None) -> int:
    """Inverse-CDF sample from a log-softmax; ``excluded`` removes one answer first.

    The policy can be certain of the excluded answer: its float32 log-probability is
    then exactly 0 (a confident Act 3 map choice), so the rest has probability
    ``1 - 1 = 0`` and the old division failed both games of the pair. When the rest's
    probability is below ``DEGENERATE`` it is summed directly instead (the
    renormalized policy over the other answers); when that is 0 too, the other answer
    the policy rates highest is taken (ties: the first). Draws with a usable remainder
    are unchanged. An answer with probability 0 (a padded slot) is never returned."""
    scale = 1.0 if excluded is None else 1.0 - math.exp(logs[excluded])
    candidates = [i for i in range(len(logs)) if i != excluded]
    if scale < DEGENERATE:
        scale = math.fsum(math.exp(logs[i]) for i in candidates)
        if not scale > 0.0:
            return most_likely(logs, candidates)
    cumulative = 0.0
    for i in candidates:
        cumulative += math.exp(logs[i]) / scale
        if u < cumulative:
            return i
    possible = [i for i in candidates if math.exp(logs[i]) > 0.0]
    return (possible or candidates)[-1]


# Below this, ``1 - p`` of the excluded answer has lost too many digits to renormalize by.
DEGENERATE = 1e-9


def most_likely(logs: list[float], allowed: Sequence[int]) -> int:
    """The allowed answer with the highest log-probability; ties go to the first."""
    return max(allowed, key=lambda i: (logs[i], -i))


def restricted_probs(logs: list[float], allowed: Sequence[int]) -> dict[int, float]:
    """main-v25: the policy's probabilities renormalized over ``allowed``. When every
    allowed answer has probability 0, the one ``sample_within`` takes gets 1."""
    scale = math.fsum(math.exp(logs[i]) for i in allowed)
    if not scale > 0.0:
        only = most_likely(logs, allowed)
        return {i: 1.0 if i == only else 0.0 for i in allowed}
    return {i: math.exp(logs[i]) / scale for i in allowed}


def closed_weight(pa: float, pb: float) -> float:
    """``pair_weight``'s closed form on two answers' probabilities."""
    return 1.0 / (1.0 / max(1e-12, 1.0 - pa) + 1.0 / max(1e-12, 1.0 - pb))


def pair_weight(logs: list[float], a: int, b: int) -> float:
    """Credit weight of two answers drawn from the policy without replacement.

    The unordered-set policy-gradient estimator with its built-in baseline (Kool, van
    Hoof and Welling, ICLR 2020) has, for a set of two, the closed form
    ``w * (R_a - R_b)`` on answer a's log-probability (and the negative on b's), with
    ``w = 1 / (1 / (1 - p_a) + 1 / (1 - p_b))``. It is an unbiased estimate of the
    policy gradient, whatever the pair's draw order.
    """
    pa, pb = math.exp(logs[a]), math.exp(logs[b])
    return 1.0 / (1.0 / max(1e-12, 1.0 - pa) + 1.0 / max(1e-12, 1.0 - pb))


@dataclass
class PairChooser(Chooser):
    """A paired branch's chooser: the pair's two first answers are drawn from the policy
    without replacement, so the two sides always differ. Side 0's answer is the
    ordinary draw from its own stream; side 1's is a draw from its own stream with side
    0's answer removed. Each side computes both draws (same menu, weights and keys, so
    the same answers) and records the pair's credit weight (``pair_weight``). Later
    draws are ordinary."""

    pair: tuple[str, str] | None = None
    side: int = 0
    weight: float | None = None
    # Grouped pairs: "drink" (main-v12: side 0 drinks a potion, side 1 does anything
    # else), "discard" (side 0 discards one, side 1 does anything else) or "remove"
    # (main-v13: side 0 opens a shop's card removal, side 1 does anything else) or "buy"
    # (main-v18: side 0 buys something, side 1 does anything else). Each side
    # draws from the policy restricted to its group; ``weight`` is then the policy's
    # probability of side 0's group (see entity_ppo.branch_credit). None: an ordinary pair.
    group: str | None = None
    # main-v23: at a campfire pair, a side whose first answer is Smith finishes its
    # upgrade: until it confirms one, its card menus draw from the policy over the
    # answers that do not cancel (the card is still the policy's). Without this, a side
    # made to Smith where the policy would rest cancelled and rested, and the pair
    # compared two rests under the label Smith.
    commit_upgrade: bool = False
    # ``upgrading``: the side is committed to finish what its first answer opened (a
    # Smith's upgrade; main-v25 also a removal, or a picked card's confirm).
    upgrading: bool = False
    first_answered: bool = False
    # main-v25 (docs/entity-learning-v25.md). ``commit_removal``: a removal pair's side
    # that opens the shop's card removal finishes it, as a Smith side finishes its
    # upgrade. ``no_cancel``: at a card menu offering a cancel (which card to remove,
    # upgrade or pick), both first draws come from the policy over the answers that do
    # not cancel, and each side then confirms its card. ``among`` "buy": a shop pair's
    # two first draws are two of the menu's purchases. In each case ``weight`` is
    # ``pair_weight``'s closed form on the two answers' probabilities renormalized over
    # the allowed answers: with opposite advantages, the normalizer's gradient cancels, so
    # the pair is an unbiased estimate of the gradient of the restricted policy (which of
    # the allowed answers to prefer). The recorded probability stays the policy's own.
    commit_removal: bool = False
    no_cancel: bool = False
    among: str | None = None
    # main-v25 three-way pairs: side 2 repeats side ``partner``'s first answer (the removal
    # or the Smith). Both then reach the same card menu; the partner draws its card from
    # the policy over the cards (the shared stream), side 2 a different card. The pick's
    # common-stream draw, answer, card label, weight and the partner's card probability
    # are kept for the credit (entity_ppo.branch_credit).
    partner: int | None = None
    pick_pending: bool = False
    pick_draw: int | None = None
    pick_answer: int | None = None
    pick_card: str | None = None
    pick_weight: float | None = None
    pick_prob: float | None = None
    # main-v25: None when the side never committed, else whether it finished: it confirmed,
    # or (a card menu's own pair, ``no_cancel``) its card answer closed the menu. A Smith, a
    # removal and a cancel pair's card side must confirm (main-v29's fix: a menu that closed
    # after a card was only selected, or after a potion was used there, was called finished).
    finished: bool | None = None
    carded: bool = False
    must_confirm: bool = False
    # main-v27 (docs/entity-learning-v27.md). ``smith_only``: a campfire (rest) pair's
    # other side draws among the Smith answers only, not every answer but Rest (main-v26's
    # other side sometimes drank or discarded a potion, then rested, or took a relic's
    # option); ``weight`` is then P(Rest) / (P(Rest) + P(Smith)) (entity_ppo.branch_credit).
    smith_only: bool = False
    # ``no_reclaim``: a skip pair's skip side, back at the reward list after its Skip,
    # cannot open the card reward it skipped again: on the reward lists that follow (until
    # it leaves them), a single card reward is withheld (the draw is the policy over the
    # other answers). Main-v26's skip sides often reopened it and took a card anyway, so
    # both sides played the same game. ``reclaiming`` is True while that holds;
    # ``withheld_claims`` counts the menus it changed (reports).
    no_reclaim: bool = False
    reclaiming: bool = False
    withheld_claims: int = 0
    # main-v28 (docs/entity-learning-v28.md). Group "cancel": at the card menu after a
    # campfire's Smith, side 0 draws among the cancel answers and side 1 among the cards
    # (every answer that neither cancels nor uses a potion), and side 1 then finishes its
    # upgrade. ``weight`` is P(cancel) / (P(cancel) + P(cards)): the two groups form a
    # two-answer policy, credited like a Smith-only campfire pair (entity_ppo). Since
    # main-v22 the campfire pairs' Smith sides could not cancel, so the card menu's own
    # Cancel was learned from ordinary games only, and it drifted to always (main-v26/v27).
    # ``pair_probs`` (reports): the policy's probabilities of the pair's two first answers
    # (or groups), in side order, so the credit can tell which one the policy preferred.
    pair_probs: tuple[float, float] | None = None
    # main-v30 (docs/entity-learning-v30.md): both first answers are drawn among the answers
    # that neither drink nor discard a potion, at a menu about something else.
    no_potions: bool = False

    def restricted(self, effective: dict[str, Any]) -> tuple[int, ...] | None:
        if self.reclaiming:
            kind = effective["context"]["interaction"].get("kind")
            if kind == "reward_claim":
                claims = card_claims(effective)
                count = len(effective["candidates"])
                if len(claims) == 1 and count > 1:
                    self.withheld_claims += 1
                    return tuple(i for i in range(count) if i not in claims)
                return None
            if kind != "card_reward_selection":
                self.reclaiming = False  # the reward screens are over
        if not self.upgrading or self.pick_pending:
            return None  # a three-way pair's card pick draws in ``select_menu``
        allowed = upgrade_answers(effective)
        if allowed is None:
            self.upgrading = False  # the upgrade menu is over (or was never offered)
            if self.carded and not self.must_confirm:
                self.finished = True
        return allowed

    def answered(self, effective: dict[str, Any], selected: int) -> None:
        candidate = effective["candidates"][selected]
        verb = str(candidate.get("verb"))
        if not self.first_answered:
            # Only the branch menu's own Smith commits; later campfires are ordinary.
            self.first_answered = True
            kind = effective["context"]["interaction"].get("kind")
            smith = kind == "rest_site" and candidate.get("label") == "Smith"
            removal = selected in self.removals
            card = (
                self.no_cancel
                and upgrade_answers(effective) is not None
                and verb not in ("cancel", "confirm")
            )
            opened = (self.commit_upgrade and smith) or (self.commit_removal and removal)
            # main-v28: a cancel pair's card side finishes its upgrade (a confirm ends it).
            carding = (
                self.group == "cancel"
                and verb != "cancel"
                and upgrade_answers(effective) is not None
            )
            self.upgrading = opened or card or (carding and verb != "confirm")
            if self.upgrading:
                self.finished = False
            elif carding:
                self.finished = True
            self.carded = card or carding
            self.must_confirm = opened or carding
            self.pick_pending = opened and self.partner is not None
            # main-v30: an ordinary card-reward pair's skip side too (sources declare it).
            skipped = kind == "card_reward_selection" and candidate.get("label") == "Skip"
            self.reclaiming = self.no_reclaim and (skipped or selected in self.skips)
        elif self.upgrading and verb == "confirm":
            self.upgrading = False
            self.finished = True
        elif self.upgrading and selected not in (*self.potions[0], *self.potions[1]):
            self.carded = True

    def select_menu(self, effective: dict[str, Any], logs: list[float], key: str) -> int:
        if self.pair is not None and self.group == "cancel" and not self.model.greedy:
            return self.cancel_or_card(effective, logs, key)
        if self.pick_pending and not self.model.greedy:
            self.pick_pending = False
            allowed = upgrade_answers(effective)
            if allowed is not None:
                return self.pick(effective, logs, key, allowed)
            self.upgrading = False  # no card menu followed (nothing to upgrade or remove)
        if self.pair is not None and not self.model.greedy:
            allowed = (
                self.purchases
                if self.among == "buy"
                else upgrade_answers(effective)
                if self.no_cancel
                else None
            )
            if self.no_potions:
                allowed = self.without_potions(effective, allowed)
            if allowed is not None:
                return self.draw_among(logs, key, allowed)
        return super().select_menu(effective, logs, key)

    def cancel_or_card(self, effective: dict[str, Any], logs: list[float], key: str) -> int:
        """main-v28: a cancel pair's first answers: side 0's drawn from the policy over the
        cancel answers, side 1's over the cards (the answers that neither cancel nor use
        a potion), each on its own pair stream. The recorded probability stays the
        policy's own, as in every grouped pair."""
        assert self.pair is not None
        if key != self.own_first_key():
            raise ValueError("A branch's first answer must be its stream's first draw")
        cancels = cancel_answers(effective)
        potions = set(self.potions[0]) | set(self.potions[1])
        cards = tuple(
            i for i in (upgrade_answers(effective) or ()) if i not in potions and i < len(logs)
        )
        if not cancels or not cards:
            raise ValueError("A cancel pair's menu must offer a cancel and a card")
        first = sample_within(logs, cancels, uniform(f"{CONTRACT}|{self.pair[0]}|0"))
        second = sample_within(logs, cards, uniform(f"{CONTRACT}|{self.pair[1]}|0"))
        pc = math.fsum(math.exp(logs[i]) for i in cancels)
        pk = math.fsum(math.exp(logs[i]) for i in cards)
        self.weight = pc / (pc + pk)
        self.pair_probs = (pc, pk)
        self.pair = None
        return (first, second)[self.side]

    def without_potions(
        self, effective: dict[str, Any], allowed: Sequence[int] | None
    ) -> tuple[int, ...]:
        """main-v30: ``allowed`` (None: the whole menu) without the potion answers."""
        potions = {*self.potions[0], *self.potions[1]}
        pool = range(len(effective["candidates"])) if allowed is None else allowed
        return tuple(i for i in pool if i not in potions)

    def own_first_key(self) -> str:
        """The first draw's key: side 0 and 1 draw on their pair streams, side 2 (a
        three-way pair's) on its own stream."""
        assert self.pair is not None
        own = self.pair[self.side] if self.side < 2 else self.seed
        return f"{CONTRACT}|{own}|0"

    def draw_among(self, logs: list[float], key: str, allowed: Sequence[int]) -> int:
        """main-v25: the pair's two first answers, drawn without replacement from the
        policy restricted to ``allowed``."""
        assert self.pair is not None
        if key != self.own_first_key():
            raise ValueError("A branch's first answer must be its stream's first draw")
        if len(allowed) < 2:
            raise ValueError("A pair's menu must offer two answers it may draw")
        first = sample_within(logs, tuple(allowed), uniform(f"{CONTRACT}|{self.pair[0]}|0"))
        rest = tuple(i for i in allowed if i != first)
        second = sample_within(logs, rest, uniform(f"{CONTRACT}|{self.pair[1]}|0"))
        probs = restricted_probs(logs, allowed)
        self.weight = closed_weight(probs[first], probs[second])
        self.pair_probs = (probs[first], probs[second])
        self.pair = None
        return (first, second)[self.side]

    def pick(
        self, effective: dict[str, Any], logs: list[float], key: str, allowed: Sequence[int]
    ) -> int:
        """main-v25: a three-way pair's card pick (after the removal or the Smith). The
        partner's card is its policy's draw over the cards on the shared stream; side 2
        computes that draw too and takes a different card (``card_identity``), drawn from
        the policy over the other cards. Without a different card, side 2 takes the
        partner's (the two games are then the same; no card pair is formed)."""
        candidates = effective["candidates"]
        cards = {i: card_identity(candidates[i]) for i in allowed}
        first = sample_within(logs, tuple(allowed), uniform(key))
        others = tuple(i for i in allowed if cards[i] != cards[first])
        probs = restricted_probs(logs, allowed)
        pa = math.fsum(probs[i] for i in allowed if cards[i] == cards[first])
        chosen = first
        if others:
            second = sample_within(logs, others, uniform(f"{key}|twin"))
            pb = math.fsum(probs[i] for i in allowed if cards[i] == cards[second])
            self.pick_weight = closed_weight(pa, pb)
            self.pick_prob = pa
            if self.side == 2:
                chosen = second
        self.pick_draw = self.draws - 1
        self.pick_answer = chosen
        self.pick_card = str(candidates[chosen].get("label") or "")
        return chosen

    def select(self, logs: list[float], key: str) -> int:
        if self.pair is None or self.model.greedy or len(logs) < 2:
            if self.pair is not None and self.group is not None:
                raise ValueError("A grouped pair's menu must offer two groups of answers")
            return super().select(logs, key)
        if key != self.own_first_key():
            raise ValueError("A branch's first answer must be its stream's first draw")
        if self.group is not None:
            use, discard = self.potions
            group = {
                "drink": use,
                "discard": discard,
                "remove": self.removals,
                "buy": self.purchases,
                "rest": self.rests,
                "skip": self.skips,
            }[self.group]
            others = tuple(i for i in range(len(logs)) if i not in group)
            if self.smith_only and self.group == "rest":
                others = self.smiths  # main-v27: Rest against Smith only
            if not group or not others:
                raise ValueError("A grouped pair's menu must offer two groups of answers")
            first = sample_within(logs, group, uniform(f"{CONTRACT}|{self.pair[0]}|0"))
            second = sample_within(logs, others, uniform(f"{CONTRACT}|{self.pair[1]}|0"))
            self.weight = math.fsum(math.exp(logs[i]) for i in group)
            rest_of = math.fsum(math.exp(logs[i]) for i in others)
            self.pair_probs = (self.weight, rest_of)
            if self.smith_only and self.group == "rest":
                self.weight /= self.weight + rest_of
            self.pair = None
            # main-v25: side 2 of a three-way pair repeats its partner's answer.
            return (first, second)[self.side if self.side < 2 else int(self.partner or 0)]
        first = sample(logs, uniform(f"{CONTRACT}|{self.pair[0]}|0"))
        second = sample(logs, uniform(f"{CONTRACT}|{self.pair[1]}|0"), excluded=first)
        self.weight = pair_weight(logs, first, second)
        self.pair_probs = (math.exp(logs[first]), math.exp(logs[second]))
        self.pair = None
        return (first, second)[self.side]


def potion_definition(candidate: dict[str, Any]) -> str | None:
    """The potion an answer drinks or discards (its public definition id), else None."""
    subject = candidate.get("subject") or {}
    if subject.get("role") != "potion":
        return None
    value = (subject.get("properties") or {}).get("definition_id")
    return None if value is None else str(value)


@dataclass
class HoldPairChooser(PairChooser):
    """A drink pair whose side 1 keeps the potion side 0 drinks (main-v14).

    Both sides compute both first draws, so side 1 knows which potion side 0 drinks:
    side 0 draws from the policy restricted to the drink answers, side 1 from the
    policy restricted to every other answer except those on that potion (its discard).
    From then on side 1 is never offered that potion (its drink, discard or any other
    answer on it, matched by the potion's public definition id, so a second copy is kept
    too) until the end of its next elite or boss fight: the fight the pair is scored at
    (``potion_score`` "elite_boss"). The hold ends at the first menu outside that fight;
    after it, every answer is the plain policy again. The pair then compares "drink it
    now" with "keep it through the scored fight", not with drinking it a turn later.

    The hold picks which answers side 1 may take, never which one: on each menu it
    samples from its own policy over the rest, with the shared stream. A menu whose
    every answer is on the held potion is answered unchanged (it cannot happen on a
    combat turn, which offers End turn). ``weight`` stays the policy's probability of
    the drink answers, as in an ordinary drink pair; side 1's result is that of the
    held policy, a declared comparison (docs/entity-learning-v14.md).
    """

    held: str | None = None
    kept: str | None = None  # the potion side 1 kept (reports only)
    withheld: int = 0  # side 1's menus that offered the held potion (reports only)
    fought: bool = False  # the hold has been inside an elite or boss fight
    # main-v19: "boss" holds the potion through the next boss fight (a keep-for-the-boss
    # pair), "elite_boss" (main-v14) through the next elite or boss fight.
    until: str = "elite_boss"
    inside: bool = True  # the pair starts on a combat turn
    here: tuple[int, int, str] | None = None
    fight_rule: str | None = None  # main-v29: which choices count as in a fight (entity_fight)

    def select_menu(self, effective: dict[str, Any], logs: list[float], key: str) -> int:
        from spireshift.entity_fight import fight_rule

        if self.group != "drink":
            raise ValueError("Only a drink pair holds a potion")
        self.inside, self.here = fight_rule(self.fight_rule)(effective, self.inside, self.here)
        candidates = effective["candidates"]
        # ``logs`` may be longer than the menu (the model's padded answer slots, which
        # have probability 0); only the menu's own answers are counted here.
        n = len(candidates)
        if self.pair is not None and not self.model.greedy and n >= 2:
            if key != f"{CONTRACT}|{self.pair[self.side]}|0":
                raise ValueError("A branch's first answer must be its stream's first draw")
            use = self.potions[0]
            others = [i for i in range(n) if i not in use]
            if not use or not others:
                raise ValueError("A grouped pair's menu must offer two groups of answers")
            drunk = sample_within(logs, use, uniform(f"{CONTRACT}|{self.pair[0]}|0"))
            kept = potion_definition(candidates[drunk])
            keeping = [
                i for i in others if kept is None or potion_definition(candidates[i]) != kept
            ] or others
            other = sample_within(logs, keeping, uniform(f"{CONTRACT}|{self.pair[1]}|0"))
            self.weight = math.fsum(math.exp(logs[i]) for i in use)
            self.pair = None
            if self.side == 1:
                self.held = self.kept = kept
                self.note(effective)
            return (drunk, other)[self.side]
        self.note(effective)
        if self.held is None:
            return super().select_menu(effective, logs, key)
        allowed = [i for i, c in enumerate(candidates) if potion_definition(c) != self.held]
        if not allowed or len(allowed) == n:
            return super().select_menu(effective, logs, key)
        self.withheld += 1
        if self.model.greedy:
            return max(allowed, key=lambda i: (logs[i], -i))
        return sample_within(logs, allowed, uniform(key))

    def note(self, effective: dict[str, Any]) -> None:
        """Mark the scored fight and end the hold at the first menu after it."""
        if self.held is None:
            return
        if self.inside:
            scored = ("boss",) if self.until == "boss" else ("elite", "boss")
            if public_facts(effective)["encounter"] in scored:
                self.fought = True
        elif self.fought:
            self.held = None


# A card's public facts that tell one card from another; its slot and selection state
# only say which copy it is.
COPY_FIELDS = frozenset({"entity_id", "is_selected"})


def card_identity(candidate: dict[str, Any]) -> str:
    """What an answer does to the deck, read from its public facts: the cards it picks
    (each card's public properties without its slot or selection state, as a multiset),
    or, for an answer that picks no card, its verb and label. Two copies of the same
    card (same definition, upgrade, cost, description, enchantment...) are the same
    answer; Strike and Strike+ are not."""
    cards = sorted(
        json.dumps(
            {k: v for k, v in (entity.get("properties") or {}).items() if k not in COPY_FIELDS},
            sort_keys=True,
            separators=(",", ":"),
        )
        for argument in candidate.get("arguments") or []
        if isinstance(entity := argument.get("entity"), dict) and entity.get("role") == "card"
    )
    if not cards:
        return json.dumps(["answer", candidate.get("verb"), candidate.get("label")])
    return json.dumps(["cards", cards])


def distinct_cards(public: dict[str, Any]) -> int:
    """How many different answers (``card_identity``) a menu offers."""
    return len({card_identity(c) for c in public["candidates"]})


@dataclass
class PickPairChooser(PairChooser):
    """A card-pick pair whose two sides pick different cards (main-v15).

    main-v14's pick pairs drew side 1's answer with only side 0's own answer removed,
    so at a removal menu side 1 mostly removed another copy of the same card (another
    Defend): 44 of 49 removal pairs tied. Here side 0's draw is unchanged (the plain
    policy, its own stream) and side 1 draws from the policy restricted to the answers
    that pick a different card (``card_identity``). Sampling the card rather than the
    copy, the pair is two cards drawn from the policy without replacement, so its
    weight is ``pair_weight``'s closed form on the two cards' probabilities (each the
    sum over its copies). The step learns on the copy each side took: with copies drawn
    in proportion to their probability, that is an unbiased estimate of the card's
    gradient. A menu offering one card only is refused (sources never start one).
    """

    def select_menu(self, effective: dict[str, Any], logs: list[float], key: str) -> int:
        candidates = effective["candidates"]
        n = len(candidates)
        if self.pair is None or self.model.greedy or n < 2:
            return super().select_menu(effective, logs, key)
        if key != f"{CONTRACT}|{self.pair[self.side]}|0":
            raise ValueError("A branch's first answer must be its stream's first draw")
        cards = [card_identity(c) for c in candidates]
        keep = upgrade_answers(effective) if self.no_cancel else None
        if self.no_potions:
            keep = self.without_potions(effective, keep)
        if keep is not None:
            # main-v25: both cards come from the answers that do not cancel; their
            # probabilities are renormalized over those answers.
            first = sample_within(logs, keep, uniform(f"{CONTRACT}|{self.pair[0]}|0"))
            others = [i for i in keep if cards[i] != cards[first]]
            if not others:
                raise ValueError("A card-pick pair's menu must offer two different cards")
            second = sample_within(logs, others, uniform(f"{CONTRACT}|{self.pair[1]}|0"))
            probs = restricted_probs(logs, keep)
            pa = math.fsum(probs[i] for i in keep if cards[i] == cards[first])
            pb = math.fsum(probs[i] for i in keep if cards[i] == cards[second])
            self.weight = closed_weight(pa, pb)
            self.pair = None
            return (first, second)[self.side]
        first = sample(logs[:n], uniform(f"{CONTRACT}|{self.pair[0]}|0"))
        others = [i for i in range(n) if cards[i] != cards[first]]
        if not others:
            raise ValueError("A card-pick pair's menu must offer two different cards")
        second = sample_within(logs, others, uniform(f"{CONTRACT}|{self.pair[1]}|0"))
        pa = math.fsum(math.exp(logs[i]) for i in range(n) if cards[i] == cards[first])
        pb = math.fsum(math.exp(logs[i]) for i in range(n) if cards[i] == cards[second])
        self.weight = 1.0 / (1.0 / max(1e-12, 1.0 - pa) + 1.0 / max(1e-12, 1.0 - pb))
        self.pair_probs = (pa, pb)
        self.pair = None
        return (first, second)[self.side]


def pair_chooser(
    model: Player, job: dict[str, Any], navigation: CycleGuard, **extra: Any
) -> PairChooser:
    """A branch game's chooser: a ``HoldPairChooser`` for a held drink pair (main-v14),
    a ``PickPairChooser`` for a card-pick pair of different cards (main-v15), else a
    ``PairChooser``. ``extra`` passes the fast path's id and digest functions."""
    branch = job["branch"]
    first, second = job["pair_streams"]
    kind = (
        HoldPairChooser
        if branch.get("hold")
        else PickPairChooser
        if (branch.get("pick") or branch.get("card_pick")) and branch.get("distinct")
        else PairChooser
    )
    if branch.get("hold_until"):
        extra = {**extra, "until": branch["hold_until"]}
    if branch.get("hold") and job.get("fight_rule"):
        extra = {**extra, "fight_rule": job["fight_rule"]}
    group = branch.get("group") or branch.get("potion")
    if branch.get("commit_upgrade"):
        extra = {**extra, "commit_upgrade": True}
    # main-v25: committed removals, no-cancel card pairs, buy-vs-buy shop pairs and the
    # three-way pairs' partner side.
    for flag in ("commit_removal", "no_cancel"):
        if branch.get(flag):
            extra = {**extra, flag: True}
    if branch.get("among"):
        extra = {**extra, "among": str(branch["among"])}
    if branch.get("partner") is not None:
        extra = {**extra, "partner": int(branch["partner"])}
    # main-v27: Smith-only campfire pairs and skip sides that cannot reopen the skipped reward.
    # main-v30: pairs that draw no potion answer.
    for flag in ("smith_only", "no_reclaim", "no_potions"):
        if branch.get(flag):
            extra = {**extra, flag: True}
    return kind(
        model,
        job["stream"],
        navigation,
        pair=(first, second),
        side=branch["side"],
        # main-v19: a keep-for-the-boss pair ("save") draws side 0 among the drinks.
        group="drink" if group == "save" else group,
        **extra,
    )


# The Trial event numbers its entrant from the game's clock-seeded cosmetic random
# source (Trial.CalculateVars: Rng.Chaotic, seeded with the current time), so the same
# recorded game shows another number when replayed. The number only decorates the text
# (the verdicts use the seeded event random source). A replay identity masks it in Trial
# menus; the player's input is unchanged.
TRIAL_EVENT = b'"event_id":"TRIAL"'
ENTRANT = re.compile(r"Entrant \d+")


def mask_entrant(value: Any) -> Any:
    """A Trial menu with its entrant number replaced, in texts and option numbers."""
    if isinstance(value, str):
        return ENTRANT.sub("Entrant #", value)
    if isinstance(value, list):
        return [mask_entrant(item) for item in value]
    if isinstance(value, dict):
        masked = {key: mask_entrant(item) for key, item in value.items()}
        numbers = masked.get("variables")
        if isinstance(numbers, dict) and "EntrantNumber" in numbers:
            masked["variables"] = {**numbers, "EntrantNumber": "#"}
        return masked
    return value


def replay_identity(raw: bytes) -> bytes:
    """The bytes a replay compares: the menu itself, or a Trial menu with its entrant
    number masked. Every other menu's bytes are returned unchanged."""
    if TRIAL_EVENT not in raw:
        return raw
    return json.dumps(mask_entrant(json.loads(raw)), separators=(",", ":")).encode()


def effective_digest(blob: bytes) -> str:
    """Short identity of one recorded guarded menu (its packed public input), with a
    Trial menu's cosmetic entrant number masked (see replay_identity)."""
    return hashlib.sha256(replay_identity(zlib.decompress(blob))).hexdigest()[:24]


@dataclass
class ReplayChooser(Chooser):
    """Replays a recorded game's own answers, factor by factor, with no model call.

    Each recorded factor names its guarded menu by ``effective_digest`` and the
    answer's index in it. The guard sees and advances on exactly the same menus and
    answers as in the recorded game, so its memory at the end of the prefix is the
    recorded game's. Any menu that differs from the record stops the replay.
    """

    recorded: tuple[tuple[str, int], ...] = ()
    position: int = 0

    def __call__(self, public: dict[str, Any]) -> dict[str, Any]:
        effective, indices, forced = self.navigation.view(public)
        if forced or not effective["candidates"]:
            raise ValueError("A replayed menu must be an unforced, nonempty menu")
        if self.position >= len(self.recorded):
            raise ValueError("The replay ran past its recorded answers")
        digest, selected = self.recorded[self.position]
        if self.menu_digest(effective) != digest:
            raise ValueError("The replayed prefix differs from the recorded game")
        self.position += 1
        action = indices[selected]
        self.navigation.advance(public, action)
        return {
            "action_index": action,
            "effective_action_index": selected,
            "public_input_id": self.identify(public),
            "policy_contract": "entity_recorded_replay_v1",
            "behavior": "recorded_replay",
            "log_probability": 0.0,
            "optimizer_updates": 0,
        }


def replay_core(model: Player, navigation: CycleGuard, recorded: list[tuple[str, int]]) -> Core:
    """A core that answers from a recorded game's factors (see ReplayChooser)."""
    core = Core(model, "recorded-replay", navigation)
    core.chooser = ReplayChooser(model, "recorded-replay", navigation, recorded=tuple(recorded))
    return core


class Core:
    """Same delivery contract as the live policy: commit only after a native receipt."""

    def __init__(self, model: Player, seed: str, navigation: CycleGuard | None = None) -> None:
        self.model = model
        self.score = None
        self.chooser = Chooser(model, seed, navigation or CycleGuard())
        self.pending: tuple[dict[str, Any], dict[str, Any], Chooser] | None = None
        self.failed = False
        self.decisions = 0

    def choose(self, frame: dict[str, Any]) -> dict[str, Any]:
        if self.failed or self.pending is not None:
            raise ValueError("An uncertain or unacknowledged choice cannot be retried")
        public = frame["public_input"]
        self.model.validate(public)
        actions = frame["actions"]
        if (
            frame.get("schema_version") != "shared-public-decision-v1"
            or frame.get("contract") != SHARED_INPUT_CONTRACT
            or frame.get("terminal") is not False
            or not frame.get("binding_id")
            or not actions
            or len(actions) != len(public["candidates"])
            or len({a["bound_action_id"] for a in actions}) != len(actions)
            or len({a["raw_index"] for a in actions}) != len(actions)
        ):
            raise ValueError("Incomplete shared decision or ambiguous current action binding")
        trial = self.trial_chooser()
        choice = trial(public)
        result = {
            **choice,
            "binding_id": frame["binding_id"],
            "bound_action_id": actions[choice["action_index"]]["bound_action_id"],
        }
        self.pending = frame, result, trial
        return result

    def trial_chooser(self) -> Chooser:
        """An independent copy of the chooser, so an unconfirmed choice can be dropped."""
        return copy.deepcopy(self.chooser, {id(self.model): self.model})

    def acknowledge(self, receipt: dict[str, Any]) -> None:
        if self.failed or self.pending is None:
            raise ValueError("No pending delivered choice; duplicate acknowledgement rejected")
        frame, choice, trial = self.pending
        if (
            receipt.get("binding_id") != frame["binding_id"]
            or receipt.get("delivery") != "delivered"
            or receipt.get("bound_action_id") != choice["bound_action_id"]
            or receipt.get("runtime_instance_id") != frame["observation"]["runtime_instance_id"]
            or receipt.get("before_snapshot_id") != frame["observation"]["snapshot_id"]
            or not receipt.get("successor_snapshot_id")
        ):
            self.failed = True
            raise ValueError("Uncertain or wrong-runtime action delivery; preserve, no retry")
        self.chooser, self.pending = trial, None
        self.decisions += 1


@dataclass
class Step:
    """One native decision: its answer factors, behavior log-probability and public facts."""

    factors: list[tuple[bytes, int]]
    log_probability: float
    value: float
    facts: dict[str, Any]
    # The encoding the player scored for each factor's menu, shipped so the learner
    # need not rebuild it (it re-encodes a fixed sample to prove they are identical).
    encoded: list[Encoded] = field(default_factory=list)


class EntityAnswer(AnswerPolicy):
    """The answer planner over the entity core, recording one step per native delivery."""

    def __init__(self, core: Core) -> None:
        super().__init__(core)  # type: ignore[arg-type]
        self.steps: list[Step] = []
        self.factors: list[tuple[bytes, int]] = []
        self.encodings: list[Encoded] = []
        self.logp = 0.0
        self.first_value = 0.0
        self.facts: dict[str, Any] = {}
        self.last: Scored | None = None

    def scored(self) -> Chooser:
        owner = self.trial if self.trial is not None else self.core
        pending = owner.pending
        if pending is None:
            raise ValueError("A choice has no scored trial")
        chooser = pending[2]
        assert isinstance(chooser, Chooser)
        return chooser

    def choose(self, frame: dict[str, Any]) -> dict[str, Any]:
        choice = super().choose(frame)
        last = self.scored().last
        assert last is not None
        if not self.factors:
            self.first_value = last.value
            self.facts = public_facts(frame["public_input"])
            if last.discard:
                # Potion Discard answers in this step's (first) guarded menu: the learner
                # gives them their own entropy weight (Settings.discard_entropy).
                self.facts["discard"] = list(last.discard)
            if last.draw:
                # main-v26: the situation this step's draw was keyed by (reports only).
                self.facts["draw"] = last.draw
            if themed := self.scored().theme_pick:
                # main-v35: a themed game's card reward showing its theme, and who answered
                # it: the coin ("forced") or the player ("own").
                self.facts["theme"] = themed
        self.last = last
        return choice

    def acknowledge(self, receipt: dict[str, Any]) -> None:
        super().acknowledge(receipt)
        last, self.last = self.last, None
        assert last is not None
        self.factors.append((last.effective, last.action))
        self.encodings.append(last.encoded)
        self.logp += last.log_probability
        if receipt["delivery_domain"] == "native":
            self.steps.append(
                Step(self.factors, self.logp, self.first_value, self.facts, self.encodings)
            )
            self.factors, self.encodings, self.logp = [], [], 0.0

    @property
    def unfinished(self) -> bool:
        return bool(self.factors) or self.planning


def public_facts(public: dict[str, Any]) -> dict[str, Any]:
    """Public progress facts used for declared rewards and side-prediction targets."""
    persistent = public["context"]["persistent"]
    interaction = public["context"]["interaction"]
    context = interaction.get("content", {}).get("context", {})
    player = persistent["player"]
    return {
        "kind": interaction["kind"],
        "combat": context.get("kind") == "combat" or interaction["kind"] == "combat_turn",
        "encounter": context.get("encounter_type"),
        "act": persistent["run"]["act"],
        "floor": persistent["run"]["floor"],
        "hp": player["hp"],
        "max_hp": player["max_hp"],
    }


def pack(public: dict[str, Any]) -> bytes:
    return zlib.compress(json.dumps(public, separators=(",", ":")).encode(), 6)


def unpack(blob: bytes) -> dict[str, Any]:
    value: dict[str, Any] = json.loads(zlib.decompress(blob))
    return value
