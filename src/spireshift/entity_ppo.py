"""Per-decision credit (GAE) and clipped PPO for the entity player.

Rewards are a declared public-progress training score, never a victory
probability: +0.01 per floor gained, +0.03 for an elite won, +0.15 for a boss
won, +1 for a run victory, plus potential-based HP shaping 0.1 * hp / max_hp
(shaping that cannot change which policy is best). A practice fight stops when
the fight ends; its last step then bootstraps from the learned value of the
public state after the fight, so practice and full runs share one credit
scale. A capped episode bootstraps the same way; a death or a victory ends it.

The learned value (the "judge") gives every decision its own advantage. Side
predictions (fight win, HP kept after the fight, floor reached, run win) train
the shared representation from public outcomes only.

Two credit layouts are declared. "flat" (v1) runs one GAE chain over every
decision, so credit for a boss result fades across every card play on its way
back to the map, rest-site, reward, event and shop choices. "two_level" splits
the chain. Each fight is its own short chain over its card plays, ending at the
learned value of the state right after the fight (how the fight ended). The
big-picture choices form a second chain in which a whole fight between two of
them counts as one step: its rewards add up and nothing fades per card play.
Training then gives each level a declared share of every minibatch, so the
rare big-picture choices are not crowded out by card plays. Rewards are the
same either way, and no rule ever makes a game choice.

Speed without changing results: game workers ship the encoding they already
computed for each menu, and the learner re-encodes a fixed sample of them from
the recorded menus to prove they are identical. Minibatches are padded in a
background thread while the accelerator works, and losses are read back once
per epoch instead of after every update; the updates and their order are the
same.

Overlapped rounds ("decoupled"): when the next round's games start before this
round's update, they play with weights one update older. The clip then uses
the weights at the start of this update (the proximal policy), and each step is
weighted by proximal over behavior probability, capped (decoupled PPO, Hilton
et al. 2021). Without overlap this equals ordinary PPO.
"""

from __future__ import annotations

import math
import queue
import random
import statistics
import threading
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from spireshift import entity_direct, entity_scores
from spireshift.entity_encoder import Encoded, Packed, encode, pack_encoded
from spireshift.entity_model import (
    LENGTH_STEP,
    PASS_BUDGET,
    SIDE_TARGETS,
    Batch,
    EntityPolicy,
    chunks,
    collate,
    forward_all,
    step_up,
)
from spireshift.entity_policy import public_facts, unpack

REWARD_ID = "entity-progress-reward-v1"
FLOOR_REWARD = 0.01
FIGHT_REWARD = {"elite": 0.03, "boss": 0.15}
VICTORY_REWARD = 1.0
HP_POTENTIAL = 0.1
MAX_FLOOR = 60.0


DRAIN_EVERY = 8  # Settings.drain_every: how often the learner empties the GPU's cache


@dataclass(frozen=True)
class Settings:
    learning_rate: float = 3e-4
    gamma: float = 0.999
    lam: float = 0.95
    clip: float = 0.2
    epochs: int = 2
    minibatch_steps: int = 256
    entropy: float = 0.01
    value_coefficient: float = 0.5
    auxiliary_coefficient: float = 0.25
    gradient_clip: float = 1.0
    target_kl: float = 0.03
    weight_decay: float = 0.01
    ema_decay: float = 0.995
    # "potential": HP shaping every step (v1); "fight_end": HP change counted when a fight ends.
    hp_reward: str = "potential"
    # main-v26: a reward per point of max HP gained or lost (HP_POTENTIAL / 80: one max
    # HP is worth one HP at 80 max HP). The HP share alone scores a max-HP change at full
    # HP as nothing. 0: off (main-v25 and before).
    max_hp_reward: float = 0.0
    # "flat": one GAE chain over every decision (v1). "two_level": fight chains and a
    # big-picture chain (see two_level_advantages); ``lam`` is then the in-fight lambda.
    credit: str = "flat"
    run_lam: float = 0.99  # two_level: lambda per big-picture choice
    fight_gamma: float = 1.0  # two_level: discount per in-fight decision (fights are short)
    run_share: float = 0.5  # two_level: share of each minibatch's loss for big-picture choices
    # Decoupled PPO for overlapped rounds: clip against the weights at the start of the
    # update; weight each step by proximal / behavior probability, capped at this value.
    decoupled: bool = False
    stale_weight_cap: float = 2.0
    # Value units: every reward is multiplied by this before credit, so the run value is
    # learned on this scale (main-v9: 10). Advantages are normalized per level either way,
    # so it changes how hard the value term pulls on the shared layers, not the policy's
    # direction. A run continuing with a new scale rescales the value output once.
    value_scale: float = 1.0
    # Paired branches (main-v9): this share of a round's big-picture policy loss goes to
    # branch decisions, each credited by its own result minus its pair's (never by the
    # judge), with at most ``branch_weight_cap`` times an ordinary big-picture step.
    branch_share: float = 0.0
    branch_weight_cap: float = 64.0
    # main-v11: the entropy weight for in-fight steps (two-level credit); big-picture
    # steps keep ``entropy``. None gives every step ``entropy``.
    fight_entropy: float | None = None
    # main-v11: values come from a separate network of the same shape (the critic),
    # with its own optimizer: the policy network learns only the policy and entropy
    # terms, the critic only the value and auxiliary terms. Step values for credit are
    # recomputed with the critic when a round is prepared.
    separate_critic: bool = False
    # main-v12: the entropy weight for the part of a big-picture menu's entropy that
    # concerns its potion Discard answers (whether to discard, and which), so the raised
    # ``entropy`` outside fights does not make discards more likely. None: no split.
    discard_entropy: float | None = None
    # main-v13: the weight cap for grouped pairs' steps (potion and removal pairs), in
    # place of ``branch_weight_cap``; a start's replays share its weight. None: the same
    # cap as every pair.
    group_weight_cap: float | None = None
    # main-v17 (docs/entity-learning-v17.md). The critic's targets outside fights use
    # ``critic_lam`` (None: ``run_lam``), so the policy's credit range (``run_lam``) can
    # change without changing what the critic learns.
    critic_lam: float | None = None
    # main-v17: per act, the policy's credit outside fights uses each floor's average
    # result over recent rounds in place of the critic's values when the critic's error on
    # this round's games (unseen: read before its update) is more than this many times
    # the floor average's. None: the critic's values always.
    floor_fallback: float | None = None
    # main-v17: the critic learns in its own phase after the policy's update
    # (``fit_critic``): this round's fights and an equal sample of choices outside fights
    # from each of the last ``critic_rounds`` rounds, for at most ``critic_epochs``
    # passes, stopping when its error on held-back games (``critic_holdout`` of this
    # round's runs) has not improved for ``critic_patience`` checks; it keeps its best
    # weights. 0 epochs: the critic learns alongside the policy (main-v11 to main-v16).
    critic_epochs: int = 0
    critic_rounds: int = 1
    critic_holdout: float = 0.1
    critic_patience: int = 2
    # main-v19 (docs/entity-learning-v19.md). Practice fights replayed several times from
    # one saved start: each try's in-fight advantages mix the critic's advantage with
    # the try's fight result minus the mean of the other tries from the same start (a
    # leave-one-out baseline), with this share. 0: the critic's advantage alone.
    practice_group_mix: float = 0.0
    # main-v19: ordinary pairs whose two results are equal (to rounding) are left out of
    # the learning (they carry no direction and only dilute the pair weights).
    drop_tied_pairs: bool = False
    # main-v19: the critic's own phase also learns from human games (Spire Codex export,
    # entity_human), this many per choice outside fights of its own data (0: none). Its
    # held-back check stays on this round's own games.
    human_share: float = 0.0
    # main-v20 (docs/entity-learning-v20.md). A practice try that loses its fight is also
    # credited, in its practice group only, with this many times the fight's declared
    # reward (FIGHT_REWARD by type) in proportion to the share of the enemies' HP it
    # removed, so a loss that nearly kills the boss counts as better than a quick loss
    # while every win still counts as better than every loss. 0: wins and losses only.
    practice_close: float = 0.0
    # main-v20: whether human examples (``human_share``) teach the critic's main value.
    # False: they teach only its side predictions (how far the run gets, whether it is
    # won); the value is learned from this run's own games alone.
    human_value: bool = True
    # main-v21 (docs/entity-learning-v21.md). A death inside a fight is credited with this
    # many times the fight's declared reward (``fight_reward``) times how close the fight
    # came (``closeness``: the share of the enemies' HP removed, then turns survived to
    # break ties), on every game: runs, practice fights and both sides of every pair. The
    # weight is at most 1, so every death stays below a win. 0: a death scores nothing.
    death_credit: float = 0.0
    # main-v21: pairs scored at two points (branch "score" "two_point": deck choices) get
    # this share of their result at the menu after their next elite or boss fight and the
    # rest at the end of their game.
    two_point_split: float = 0.5
    # main-v25: each pair type (its menu, and a three-way pair's card pick) gets its own
    # weight in the pair loss: an equal share of the pairs' budget split over its steps
    # (at most the weight caps), with advantages scaled within the type. False: the
    # grouped/ordinary multipliers of main-v13.
    type_weights: bool = False
    # main-v27 (docs/entity-learning-v27.md). How the update's size is measured against
    # ``target_kl`` after each pass: "weighted" (main-v16 to main-v26) is the KL over the
    # minibatch with each step's loss weight, where a pair step counts up to 64 times; it
    # stopped most main-v26 updates after one pass. "levels": the plain mean KL of the
    # fight steps against ``target_kl`` and of the choices outside fights against
    # ``big_picture_target_kl`` (None: ``target_kl``); the update stops when either is past.
    kl_measure: str = "weighted"
    big_picture_target_kl: float | None = None
    # main-v27: which critic's values the credit outside fights uses: "main" (the critic
    # as before) or "shadow" (the shadow critic, which learns beside it). Bootstraps and
    # pair scoring menus keep the main critic's values either way.
    credit_critic: str = "main"
    # main-v27: the shadow critic's which-is-better head (its answer scores, trained on
    # pair results) mixed into the credit of ordinary choices outside fights: advantage =
    # (1 - mix) * the usual credit + mix * (the chosen answer's score minus the policy's
    # average score on that menu). 0: report only.
    pair_head_mix: float = 0.0
    # main-v27: the shadow critic's own phase (``fit_critic`` on choices outside fights):
    # its passes and patience (held-back checks without a new best before it stops).
    shadow_epochs: int = 1
    shadow_patience: int = 4
    # main-v29 (docs/entity-learning-v29.md): a pair teaches only when every side that had to
    # finish what its first answer opened (a Smith's upgrade, a removal, a picked card)
    # recorded that it did. Before, a pair with an unfinished side, or with no record of it,
    # was still learned from: it compared something other than its two answers.
    finished_pairs_only: bool = False
    # main-v30 (docs/entity-learning-v30.md, entity_direct). ``direct_pairs``: a pair pushes
    # the margin between its two answers toward the one that did better, on one scale for
    # all pairs, each counting ``pair_weight`` ordinary choices outside fights and never
    # pushing harder than ``pair_gap_clip`` times that. False: the policy-gradient credit
    # and the per-type scaling of main-v9 to main-v29.
    direct_pairs: bool = False
    pair_weight: float = 8.0
    pair_gap_clip: float = 3.0
    # main-v30: outside fights, how hard an answer likelier than ``certainty_cap`` is pushed
    # back, and how hard an answer that moved by more than a factor exp(``move_limit``) in
    # one round is (0: off, as before).
    certainty_weight: float = 0.0
    certainty_cap: float = 0.99
    move_weight: float = 0.0
    move_limit: float = 1.0
    # main-v30: an answer more than this many times likelier than at the update's start keeps
    # the push it had at that point (``entity_direct.bounded_ratio``). None: main-v29's rule,
    # whose push grows with the ratio without end, and overflows.
    ratio_cap: float | None = None
    # main-v31 (docs/entity-learning-v31.md). A share of the policy's credit for each choice
    # outside fights comes from what happens soon after it: the same credit chain with
    # ``near_lam`` in place of ``run_lam`` (0.97: half of it within about 22 choices, 4 to 5
    # floors), the rest from the whole run as before. The critic's targets and the credit
    # inside fights do not change. 0: the whole-run credit alone (main-v30 and before).
    near_share: float = 0.0
    near_lam: float = 0.97
    # main-v31: False: compared pairs are measured (every report, the credit check) but
    # nothing is learned from them.
    pairs_teach: bool = True
    # main-v31: the policy's update leaves out decisions with a single possible answer.
    # Their probability is always 1, so they carry no gradient; credit, the critic and
    # the advantages' scale still read them.
    skip_forced: bool = False
    # main-v32 (docs/entity-learning-v32.md). Of the fight choices the player was more than
    # ``sure_cap`` certain of when it made them, the policy's update reads only this share,
    # drawn at random, and counts each for 1 / share: the same update on average, for less
    # work. A rare answer to such a menu was not likely itself, so it is always read.
    # 1: every choice (main-v31 and before). Credit and the critic read all of them.
    sure_share: float = 1.0
    sure_cap: float = 0.99
    # main-v32: outside fights, a choice counts for at least this much when it was drawn more
    # often than the player itself would have (the removal and ``explore_any`` mixtures).
    # Without it a tried answer counts for its small policy probability over the mixture's,
    # so trying an answer the player has given up taught it next to nothing. 0: off.
    tried_weight: float = 0.0
    # main-v34 (docs/entity-learning-v34.md): outside fights, an answer less likely than
    # this is not pushed down in full for a bad try (``tried_weight``), and is lifted back
    # toward it with strength ``lift_weight`` (entity_direct.lift_terms). 0: off.
    odds_floor: float = 0.0
    lift_weight: float = 0.0
    # The lift moves the network a long way while many answers are far under the floor, and
    # fights share that network. In a round that starts so (entity_direct.collapsed), a
    # fight choice's drift from its odds at the round's start costs this much. 0: off.
    hold_fights: float = 0.0
    # main-v35 (docs/entity-learning-v35.md): a themed training game's card rewards that show
    # its theme (entity_themes) get this share of the near-term credit in place of
    # ``near_share``; the rest is the whole run's. The critic does not see matching cards, so
    # near-term credit, which leans on its forecast, would miss what they are worth.
    theme_near_share: float = 0.0
    # main-v36 (docs/entity-learning-v36.md, entity_scores): at a card reward up to act
    # ``score_last_act`` the critic forecasts the run after every offered answer, and the
    # update pulls the player's odds toward the answers it prefers, with this weight against
    # an ordinary choice. ``score_temperature``: the forecast gap (0.01: one floor) worth a
    # factor e in the odds. The choice keeps its usual credit too. 0: off (main-v35).
    score_weight: float = 0.0
    score_temperature: float = 0.05
    score_last_act: int = 2
    # main-v37 (docs/entity-learning-v37.md, entity_decks): after the round's own update,
    # ``deck_offers`` of its card rewards up to act ``deck_last_act`` are taught behind their
    # own deck and ``deck_others`` decks of other games, ``deck_passes`` times over: odds in
    # proportion to e to the forecast / ``deck_temperature``, and between decks
    # (``deck_change_weight``) the change in the odds the forecasts ask for.
    # ``deck_anchor`` holds the round's other choices where they are; ``deck_rate`` is this
    # step's own learning rate (0: off, main-v36).
    deck_rate: float = 0.0
    deck_temperature: float = 0.005
    deck_change_weight: float = 0.3
    deck_anchor: float = 5.0
    deck_offers: int = 1000
    deck_others: int = 2
    deck_passes: int = 2
    deck_last_act: int = 1
    # main-v38 (docs/entity-learning-v38.md): the lessons may not make any kind of other choice
    # less sure (``deck_steady``, beside ``deck_anchor``; 0: main-v37's step), and close with
    # ``deck_closing`` updates that only put the other choices back.
    deck_steady: float = 0.0
    deck_closing: int = 0
    # main-v32: the choices in one update of the policy (0: ``minibatch_steps``, which the
    # critic's own phase keeps). One pass in halves teaches each choice as much as two
    # passes in wholes, for half the work.
    policy_minibatch: int = 0
    # main-v40: every this-many updates the learner waits for the Mac GPU and gives back the
    # free buffers it holds (``drain``). No arithmetic changes; fewer free buffers pile up.
    drain_every: int = DRAIN_EVERY


def reward_id(settings: Settings) -> str:
    base = REWARD_ID if settings.hp_reward == "potential" else "entity-progress-reward-v2"
    # main-v21: deaths in fights credited by closeness (the weight itself is live).
    out = f"{base}+death-closeness-v1" if settings.death_credit else base
    # main-v26: max HP changes are paid.
    return f"{out}+max-hp-{settings.max_hp_reward:g}" if settings.max_hp_reward else out


@dataclass
class Prepared:
    factors: list[tuple[Packed, int]]  # compact; unpacked per minibatch
    old_log_probability: float
    behavior_value: float
    advantage: float = 0.0
    target: float = 0.0
    big_picture: bool = False  # not inside a fight (map, rest site, rewards, events, shop)
    auxiliary: list[float] = field(default_factory=lambda: [0.0] * SIDE_TARGETS)
    auxiliary_mask: list[float] = field(default_factory=lambda: [0.0] * SIDE_TARGETS)
    proximal_log_probability: float | None = None  # decoupled: under the weights at fit start
    branch: bool = False  # a paired branch decision (credited by its pair, not the judge)
    weight: float = 1.0  # loss weight relative to an ordinary step of its level
    value_mask: float = 1.0  # 0: no value target (branch decisions)
    discard: tuple[int, ...] = ()  # potion Discard answers in the first menu (main-v12)
    potion: bool = False  # a potion pair's decision (credited against the critic)
    removal: bool = False  # a removal pair's decision (main-v13; against the critic)
    purchase: bool = False  # a buy-or-not shop pair's decision (main-v18; against the critic)
    rest: bool = False  # a rest-or-not campfire pair's decision (main-v19; against the critic)
    skip: bool = False  # a skip-or-take card-reward pair's decision (main-v20; against the critic)
    cancel: bool = False  # a cancel-or-upgrade Smith card pair's decision (main-v28)
    replays: int = 1  # pairs played from this decision's start (they share its weight)
    in_fight: bool = False  # a branch decision made inside a fight (fight entropy)
    episode: int = -1  # main-v17: its episode's index in the round (-1: a branch step)
    pair_type: str = ""  # main-v25 (``type_weights``): the pair's menu, "<menu>:card" for picks
    # main-v30 (``direct_pairs``): the pair's other answer, on the same menu, and this
    # answer's result minus the other's.
    versus: Prepared | None = None
    gap: float = 0.0
    themed: bool = False  # main-v35: a themed game's card reward showing its theme
    # main-v36: the critic's forecast after each Take or Skip answer (answer, value).
    scores: tuple[tuple[int, float], ...] = ()


# Every this-many shipped encodings, the learner re-encodes the recorded menu and
# requires an identical result (the workers' encodings are otherwise used as sent).
ENCODING_CHECK_EVERY = 64

# Every this-many updates the learner waits for the Mac GPU and, when the GPU
# allocator's cache has grown past GPU_CACHE_LIMIT GiB, gives the cached free buffers
# back. Minibatches are padded to different shapes, so the cache keeps buffers of many
# sizes: main-v6's GPU memory reached 10.3 GB during learning while tensors in use
# stayed far smaller, and the learner peaked at 18-21 GB on a 24 GB Mac. Neither the
# wait nor the release changes any arithmetic: the same operations run in the same order.
GPU_CACHE_LIMIT = 3.0

# Each update learns from its minibatch in pieces of about one forward pass, running
# each piece's backward pass before the next piece's forward pass and adding the
# gradients up before the optimizer step. The loss is a sum over steps with
# whole-minibatch normalizers, so the gradient is the same sum taken in a different
# order (equal up to float rounding), while only one piece's activations are held at
# a time: main-v6 held about 5.9 GB of activations for a whole minibatch on the Mac
# GPU. Steps are sorted by size before cutting, as ``chunks`` sorts decisions, so the
# forward passes are padded about as much as before.
PIECE_BUDGET = PASS_BUDGET


def step_length(step: Prepared) -> int:
    """Padded positions of a step's largest decision, as ``padded_length`` counts them."""
    longest = 0
    for packed, _ in step.factors:
        shape = packed.raw if packed.raw is not None else packed
        longest = max(longest, step_up(2 + shape.state_tokens + shape.action_tokens, LENGTH_STEP))
    return longest


def pieces(chunk: Sequence[Prepared], budget: int = PIECE_BUDGET) -> list[list[int]]:
    """Positions in the minibatch, split into pieces of similar size within the budget.

    Every position appears in exactly one piece.
    """
    order = sorted(range(len(chunk)), key=lambda i: step_length(chunk[i]))
    out: list[list[int]] = []
    current: list[int] = []
    decisions = 0
    for i in order:
        length = step_length(chunk[i])
        more = len(chunk[i].factors)
        if current and (decisions + more) * length * max(length, 256) > budget:
            out.append(current)
            current, decisions = [], 0
        current.append(i)
        decisions += more
    if current:
        out.append(current)
    return out


def note_forward(device: torch.device, seen: dict[str, float]) -> None:
    """GPU memory in tensors right after a forward pass, when the update holds the most.

    Only a counter is read; nothing waits for the GPU.
    """
    if device.type == "mps":
        held = torch.mps.current_allocated_memory() / 1024**3
        seen["gpu_in_use_after_forward_peak"] = max(
            seen.get("gpu_in_use_after_forward_peak", 0.0), held
        )


def drain(device: torch.device, seen: dict[str, float]) -> None:
    """Wait for the queued GPU work; release the GPU cache when it has grown too big."""
    if device.type != "mps":
        return
    gib = 1024**3
    torch.mps.synchronize()
    driver = torch.mps.driver_allocated_memory() / gib
    seen["gpu_memory_peak"] = max(seen.get("gpu_memory_peak", 0.0), driver)
    seen["gpu_in_use_peak"] = max(
        seen.get("gpu_in_use_peak", 0.0), torch.mps.current_allocated_memory() / gib
    )
    if driver > GPU_CACHE_LIMIT:
        torch.mps.empty_cache()
        seen["gpu_cache_releases"] = seen.get("gpu_cache_releases", 0) + 1


class EncodingCheck:
    def __init__(self, encoder: Callable[[dict[str, Any]], Encoded] = encode) -> None:
        self.shipped = 0
        self.checked = 0
        self.encode = encoder

    def factors(self, step: dict[str, Any]) -> list[tuple[Packed, int]]:
        shipped = step.get("encoded")
        if not shipped:
            return [
                (pack_encoded(self.encode(unpack(blob))), action)
                for blob, action in step["factors"]
            ]
        if len(shipped) != len(step["factors"]):
            raise ValueError("Shipped encodings do not match the recorded menus")
        out = []
        for (blob, action), encoded in zip(step["factors"], shipped, strict=True):
            if self.shipped % ENCODING_CHECK_EVERY == 0:
                if not pack_encoded(encoded).same(self.encode(unpack(blob))):
                    raise ValueError("A shipped encoding differs from its recorded menu")
                self.checked += 1
            self.shipped += 1
            out.append((pack_encoded(encoded), action))
        return out


def potential(facts: dict[str, Any] | None) -> float:
    if facts is None:
        return 0.0
    return float(HP_POTENTIAL * facts["hp"] / max(1, facts["max_hp"]))


# main-v21: a lost fight's turns survived (up to DEATH_TURN_CAP) count as at most this
# many enemy HP removed, less than one: with equal enemy HP left the loss that lasted
# longer counts as closer, and one more enemy HP removed always counts for more.
DEATH_TURN_HP = 0.5
DEATH_TURN_CAP = 20
CLOSENESS_MAX = 0.999  # a death never counts as a whole win


def fatal_fight(episode: dict[str, Any]) -> dict[str, Any] | None:
    """The fight a lost game died in (its last recorded fight, not won), or None for a
    death outside fights or a game without a fight record."""
    if episode.get("status") != "died":
        return None
    steps = episode.get("steps") or []
    if steps and not steps[-1]["facts"].get("in_fight"):
        return None
    fights = episode.get("fights") or []
    if not fights or fights[-1].get("won") is not False:
        return None
    fight: dict[str, Any] = fights[-1]
    return fight


def enemy_left_share(fight: dict[str, Any]) -> float | None:
    """The share of the enemies' total HP (as the fight began) still standing at the
    fight's latest turn, between 0 and 1; HP an enemy regains or a revived enemy has
    simply counts as standing. None without a record."""
    if fight.get("enemy_hp_start") is None or fight.get("enemy_hp_left") is None:
        return None
    start = max(1, int(fight["enemy_hp_start"]))
    return min(1.0, max(0.0, int(fight["enemy_hp_left"]) / start))


def closeness(fight: dict[str, Any]) -> float | None:
    """How close a lost fight came to a win, in [0, CLOSENESS_MAX]: the share of the
    enemies' HP removed, with turns survived worth less than one more HP removed."""
    left = enemy_left_share(fight)
    if left is None:
        return None
    start = max(1, int(fight["enemy_hp_start"]))
    turns = min(max(0, int(fight.get("rounds") or 0)), DEATH_TURN_CAP) / DEATH_TURN_CAP
    return min(CLOSENESS_MAX, (1.0 - left) + DEATH_TURN_HP * turns / start)


def fight_reward(fight_type: Any) -> float:
    """What a fight of this type declares for its win: FIGHT_REWARD (elite, boss), else
    one floor's reward (a normal fight)."""
    return FIGHT_REWARD.get(str(fight_type), FLOOR_REWARD)


def death_reward(episode: dict[str, Any], weight: float) -> float:
    """main-v21: a lost game's credit for how close its fatal fight came (unscaled)."""
    if not weight:
        return 0.0
    fight = fatal_fight(episode)
    close = None if fight is None else closeness(fight)
    if fight is None or close is None:
        return 0.0
    return weight * fight_reward(fight.get("type")) * close


def episode_rewards(
    episode: dict[str, Any],
    next_facts: dict[str, Any] | None,
    hp_reward: str = "potential",
    death_credit: float = 0.0,
    max_hp_reward: float = 0.0,
) -> list[float]:
    """Declared per-decision rewards; ``next_facts`` describes the state after the last step.

    With ``hp_reward="fight_end"`` HP counts only when a fight ends (HP kept from the
    fight's start, or all of it lost on a death in the fight), so healing outside a
    fight is never paid at once; its worth must come through the learned value.

    main-v21 (``death_credit`` above 0): a death inside a fight also gets
    ``death_reward`` on its last decision.
    """
    if hp_reward not in {"potential", "fight_end"}:
        raise ValueError("Declare a known HP reward")
    facts = [s["facts"] for s in episode["steps"]]
    terminal = episode["status"] in {"died", "victory"}
    rewards = []
    fight_start: float | None = None
    for t, here in enumerate(facts):
        after = facts[t + 1] if t + 1 < len(facts) else (None if terminal else next_facts)
        if here.get("in_fight") and fight_start is None:
            fight_start = here["hp"] / max(1, here["max_hp"])
        reward = 0.0
        ends_fight = False
        if after is not None:
            reward += FLOOR_REWARD * max(0, after["floor"] - here["floor"])
            if here.get("in_fight") and not after.get("in_fight"):
                reward += FIGHT_REWARD.get(str(here.get("encounter")), 0.0)
                ends_fight = True
        elif episode["status"] == "victory":
            reward += VICTORY_REWARD
        if max_hp_reward and after is not None:
            # main-v26: a max-HP change is paid as it happens (never on a death).
            reward += max_hp_reward * (after["max_hp"] - here["max_hp"])
        if hp_reward == "potential":
            reward += potential(after) - potential(here)
        else:
            died_here = after is None and episode["status"] == "died"
            if fight_start is not None and (ends_fight or (died_here and here.get("in_fight"))):
                kept = 0.0 if died_here else after["hp"] / max(1, after["max_hp"])  # type: ignore[index]
                reward += HP_POTENTIAL * (kept - fight_start)
            if not here.get("in_fight") or ends_fight:
                fight_start = None
        rewards.append(reward)
    if rewards and death_credit:
        rewards[-1] += death_reward(episode, death_credit)
    return rewards


def auxiliary_targets(episode: dict[str, Any], next_facts: dict[str, Any] | None) -> list[Any]:
    """Per step: ([fight_win, fight_hp, run_floor, run_win, fight_enemy_left], mask) from
    public outcomes. main-v21: ``fight_enemy_left`` is the share of the enemies' HP left
    when the step's fight ended (0 for a win; for the fight a game died in, from its
    record; unknown otherwise)."""
    steps = [s["facts"] for s in episode["steps"]]
    status = episode["status"]
    out = []
    # Fight segments: runs of consecutive in-fight decisions.
    segment_result: dict[int, tuple[float, float] | None] = {}
    t = 0
    while t < len(steps):
        if not steps[t].get("in_fight"):
            t += 1
            continue
        end = t
        while end + 1 < len(steps) and steps[end + 1].get("in_fight"):
            end += 1
        if end + 1 < len(steps):
            after = steps[end + 1]
            result: tuple[float, float] | None = (1.0, after["hp"] / max(1, after["max_hp"]))
        elif status in {"died"}:
            result = (0.0, 0.0)
        elif status == "fight_won" and next_facts is not None:
            result = (1.0, next_facts["hp"] / max(1, next_facts["max_hp"]))
        else:
            result = None
        for i in range(t, end + 1):
            segment_result[i] = result
        t = end + 1
    full = episode["kind"] == "run" and status in {"died", "victory"}
    floor = (episode.get("maximum_floor") or 0) / MAX_FLOOR
    fatal = fatal_fight(episode)
    fatal_left = None if fatal is None else enemy_left_share(fatal)
    following = next_big_results(steps, segment_result)
    for i in range(len(steps)):
        fight = segment_result.get(i)
        targets = [0.0, 0.0, floor if full else 0.0, 1.0 if status == "victory" else 0.0, 0.0]
        mask = [0.0, 0.0, 1.0 if full else 0.0, 1.0 if full else 0.0, 0.0]
        if fight is not None:
            targets[0], targets[1] = fight
            mask[0] = mask[1] = 1.0
            if fight[0] == 1.0:
                mask[4] = 1.0  # won: no enemy HP left
            elif fatal_left is not None:
                targets[4], mask[4] = fatal_left, 1.0
        # main-v27: outside fights, the next elite or boss fight's result (shadow critic).
        big = following[i]
        targets += [0.0, 0.0] if big is None else list(big)
        mask += [0.0, 0.0] if big is None else [1.0, 1.0]
        out.append((targets, mask))
    return out


NEXT_BIG = frozenset({"elite", "boss"})


def next_big_results(
    steps: Sequence[dict[str, Any]], segment_result: dict[int, tuple[float, float] | None]
) -> list[tuple[float, float] | None]:
    """main-v27: per step outside fights, (won, HP share after) of the run's next elite
    or boss fight, from that fight's own result (``auxiliary_targets``' fight segments: a
    death is (0, 0)); None in fights, when the game ends before such a fight, or when that
    fight's result is unknown (a game stopped inside it)."""
    out: list[tuple[float, float] | None] = [None] * len(steps)
    upcoming: tuple[float, float] | None = None
    for i in reversed(range(len(steps))):
        facts = steps[i]
        if facts.get("in_fight"):
            if facts.get("encounter") in NEXT_BIG:
                upcoming = segment_result.get(i)
            continue
        out[i] = upcoming
    return out


def two_level_advantages(
    rewards: Sequence[float],
    values: Sequence[float],
    last: float,
    fighting: Sequence[bool],
    settings: Settings,
    big_values: Sequence[float] | None = None,
) -> list[float]:
    """Advantages from separate fight chains and one big-picture chain.

    ``values[t]`` is the behavior value of step t and ``last`` the value after the
    final step (0 after a death or a victory). A fight's chain ends at the value
    of the first state after the fight, so card plays are judged by how the fight
    ended. A big-picture step's transition runs to the next big-picture step: the
    rewards of everything in between (a whole fight) add up, then one discount
    and one lambda apply, however many card plays the fight took.

    ``big_values`` (main-v17), when given, replaces ``values`` in the big-picture chain
    only (its baseline and bootstraps); fight chains always use ``values``.
    """
    n = len(rewards)
    following = [*values[1:], last]
    advantage = [0.0] * n
    running = 0.0
    for t in reversed(range(n)):
        if not fighting[t]:
            running = 0.0  # a fight's chain never reaches past its own first card play
            continue
        delta = rewards[t] + settings.fight_gamma * following[t] - values[t]
        running = delta + settings.fight_gamma * settings.lam * running
        advantage[t] = running
    big = [t for t in range(n) if not fighting[t]]
    chain = values if big_values is None else big_values
    running = 0.0
    for k in reversed(range(len(big))):
        t = big[k]
        end = big[k + 1] if k + 1 < len(big) else n
        after = chain[end] if end < n else last
        delta = math.fsum(rewards[t:end]) + settings.gamma * after - chain[t]
        running = delta + settings.gamma * settings.run_lam * running
        advantage[t] = running
    return advantage


BOOTSTRAPPED = frozenset({"fight_won", "capped", "horizon"})


def prepare(
    episodes: Sequence[dict[str, Any]],
    value_of: Callable[[list[Encoded]], list[float]],
    settings: Settings,
    encoder: Callable[[dict[str, Any]], Encoded] = encode,
    report: dict[str, Any] | None = None,
    accuracy: list[tuple[Any, Any, Any, float, float]] | None = None,
    floor_value: Callable[[Any, Any], float | None] | None = None,
    starts: dict[tuple[str, int], str] | None = None,
    credits: dict[str, Any] | None = None,
    credit_report: dict[str, Any] | None = None,
    pair_results: list[dict[str, Any]] | None = None,
    shadow: Scorer | None = None,
    policy_scores: Scorer | None = None,
    library: dict[str, Any] | None = None,
) -> list[Prepared]:
    """Take each recorded menu's exact encoding, then compute GAE advantages and returns.

    main-v17 (``settings.critic_lam`` set): see ``credit_v17``; ``floor_value`` gives a
    floor's average result over recent rounds, ``starts`` names this round's pair starts
    (seed and frame index) whose candidate credits go to ``credits``, ``credit_report``
    receives the fallback decision per act and ``pair_results`` every compared pair.

    main-v36 (``settings.score_weight``): card rewards get the critic's forecast for each of
    their answers (``entity_scores.score_rewards``). ``library`` holds the cards' texts as
    decks show them, by name; this round's decks are added to it.

    ``accuracy`` (main-v16, reports only) receives, for every choice outside fights of
    an ordinary game, its act, floor, menu kind, target and the critic's value read
    before this round's update (``critic_accuracy``).

    ``encoder`` is the playing model's declared encoder (entity_encoder.encoder_for).
    Paired branch games (kind "branch") give only their first decision a step, credited
    by its own result minus its pair's (see ``branch_credit``); ``report`` receives the
    pairing counts."""
    if settings.credit not in {"flat", "two_level"}:
        raise ValueError("Declare a known credit layout")
    if settings.branch_share and settings.credit != "two_level":
        raise ValueError("Paired branches need two-level credit")
    from spireshift.entity_policy import public_facts

    check = EncodingCheck(encoder)
    prepared: list[Prepared] = []
    finals: list[Encoded] = []
    final_index: list[int] = []
    per_episode: list[tuple[list[Prepared], dict[str, Any], dict[str, Any] | None, int]] = []
    branches: list[tuple[list[Prepared], dict[str, Any], dict[str, Any] | None, int]] = []
    marks: list[Encoded] = []
    mark_index: list[int] = []
    for i, episode in enumerate(episodes):
        branch = episode.get("kind") == "branch"
        recorded = episode["steps"][:1] if branch else episode["steps"]
        pick = episode.get("pick") or {}
        if branch and pick.get("step") is not None:
            # main-v25: a three-way pair's card pick, its second learned step.
            recorded = [episode["steps"][0], episode["steps"][int(pick["step"])]]
        steps = [
            Prepared(
                check.factors(s),
                s["log_probability"],
                s["value"],
                discard=tuple(s["facts"].get("discard") or ()),
            )
            for s in recorded
        ]
        if not steps:
            continue
        final = episode.get("final_public")
        next_facts = None
        if final is not None and episode["status"] in BOOTSTRAPPED:
            public = unpack(final)
            next_facts = {**public_facts(public), "in_fight": bool(episode.get("final_in_fight"))}
            finals.append(encoder(public))
            final_index.append(i)
        if branch and episode.get("checkpoint"):
            # main-v13: the menu after the branch's next elite or boss fight, valued below.
            marks.append(encoder(unpack(episode["checkpoint"]["public"])))
            mark_index.append(i)
        (branches if branch else per_episode).append((steps, episode, next_facts, i))
    bootstrap = dict(zip(final_index, value_of(finals) if finals else [], strict=True))
    marked = dict(zip(mark_index, value_of(marks) if marks else [], strict=True))
    if settings.separate_critic:
        # The playing network's value outputs are not trained with a separate critic:
        # every step's value is the critic's, read now on its recorded menu.
        revalue([s for entries in (per_episode, branches) for e in entries for s in e[0]], value_of)
    compared = branch_credit(branches, bootstrap, settings, report, marked, pair_results)
    if settings.pairs_teach:
        prepared.extend(compared)
    if settings.score_weight:
        from spireshift.entity_scores import score_rewards

        scored = score_rewards(
            [(steps, e) for steps, e, _, _ in per_episode if e.get("kind") == "run"],
            value_of,
            encoder,
            {} if library is None else library,
            settings.score_last_act,
        )
        if credit_report is not None:
            credit_report["scores"] = scored
    if settings.critic_lam is not None:
        if settings.credit != "two_level":
            raise ValueError("main-v17 credit needs two-level credit")
        prepared.extend(
            credit_v17(
                per_episode,
                bootstrap,
                settings,
                accuracy,
                floor_value,
                starts,
                credits,
                credit_report,
                shadow,
                policy_scores,
            )
        )
        return prepared
    for steps, episode, next_facts, index in per_episode:
        rewards = episode_rewards(
            episode, next_facts, settings.hp_reward, settings.death_credit, settings.max_hp_reward
        )
        if settings.value_scale != 1.0:
            rewards = [settings.value_scale * x for x in rewards]
        auxiliary = auxiliary_targets(episode, next_facts)
        values = [s.behavior_value for s in steps]
        last = bootstrap.get(index, 0.0) if episode["status"] in BOOTSTRAPPED else 0.0
        if settings.credit == "two_level":
            fighting = [bool(s["facts"].get("in_fight")) for s in episode["steps"]]
            split = two_level_advantages(rewards, values, last, fighting, settings)
            for t, step in enumerate(steps):
                step.advantage = split[t]
                step.target = split[t] + values[t]
                step.big_picture = not fighting[t]
                step.auxiliary, step.auxiliary_mask = auxiliary[t]
                if accuracy is not None and step.big_picture and step.value_mask:
                    facts = episode["steps"][t]["facts"]
                    accuracy.append(
                        (
                            facts.get("act"),
                            facts.get("floor"),
                            facts.get("kind"),
                            step.target,
                            step.behavior_value,
                        )
                    )
            prepared.extend(steps)
            continue
        advantage = 0.0
        for t in reversed(range(len(steps))):
            following = values[t + 1] if t + 1 < len(steps) else last
            delta = rewards[t] + settings.gamma * following - values[t]
            advantage = delta + settings.gamma * settings.lam * advantage
            steps[t].advantage = advantage
            steps[t].target = advantage + values[t]
            steps[t].auxiliary, steps[t].auxiliary_mask = auxiliary[t]
        prepared.extend(steps)
    return prepared


# main-v17: the credit ranges (lambda) and baselines whose credit for a pair start's
# original answer is compared with that start's pair results one round later.
CREDIT_LAMS = (0.8, 0.9, 0.95, 0.98, 0.998)
CREDIT_BASES = ("critic", "floor")
BLEND = "blend/critic"  # main-v31: the near-term and whole-run mix the policy learns from
FALLBACK_MINIMUM = 50  # choices an act needs this round before it may fall back


def credit_name(lam: float, base: str) -> str:
    return f"{lam:g}/{base}"


def blended_advantages(
    rewards: Sequence[float],
    values: Sequence[float],
    last: float,
    fighting: Sequence[bool],
    settings: Settings,
    big_values: Sequence[float],
) -> list[float]:
    """The policy's advantages: the ``run_lam`` credit, and (main-v31) outside fights a
    share ``near_share`` of the ``near_lam`` credit in its place."""
    whole = two_level_advantages(rewards, values, last, fighting, settings, big_values=big_values)
    if not settings.near_share:
        return whole
    near = two_level_advantages(
        rewards,
        values,
        last,
        fighting,
        replace(settings, run_lam=settings.near_lam),
        big_values=big_values,
    )
    share = settings.near_share
    return [
        w if fight else (1 - share) * w + share * n
        for w, n, fight in zip(whole, near, fighting, strict=True)
    ]


def credit_v17(
    per_episode: Sequence[tuple[list[Prepared], dict[str, Any], dict[str, Any] | None, int]],
    bootstrap: dict[int, float],
    settings: Settings,
    accuracy: list[tuple[Any, Any, Any, float, float]] | None = None,
    floor_value: Callable[[Any, Any], float | None] | None = None,
    starts: dict[tuple[str, int], str] | None = None,
    credits: dict[str, Any] | None = None,
    credit_report: dict[str, Any] | None = None,
    shadow: Scorer | None = None,
    policy_scores: Scorer | None = None,
) -> list[Prepared]:
    """main-v17 credit for ordinary episodes (two-level).

    The critic's targets: in fights as before; outside fights the ``critic_lam``-return
    on the critic's values (close to the run's actual result at 0.998).

    The policy's advantages outside fights: the ``run_lam``-return, on the critic's
    values, except in acts where the critic forecast this round's results worse than
    each floor's average result over recent rounds (``floor_value``) by more than
    ``floor_fallback`` (mean squared error, on this round's games, which the critic
    has not been fitted on); there the floor averages stand in for the critic's values
    in the chain outside fights. In-fight advantages are unchanged.

    Every candidate credit (``CREDIT_LAMS`` x critic or floor values) is also worked out
    for the original answer at each of this round's pair starts (``starts``), to be
    compared with those pairs' results next round (``credits``; reports only).

    main-v27: ``shadow`` reads the shadow critic's values and answer scores at the
    choices outside fights of this round's runs. Its candidate credits join the check
    (base "shadow"); with ``credit_critic`` "shadow" its values replace the critic's (and
    the floor fallback) in the policy's credit outside fights; with ``pair_head_mix`` above
    0 its which-is-better head is mixed in (``policy_scores`` reads the playing network's
    answer probabilities for the head's baseline)."""
    critic_settings = replace(settings, run_lam=float(settings.critic_lam))  # type: ignore[arg-type]
    rows: list[dict[str, Any]] = []
    errors: dict[Any, list[tuple[float, float | None]]] = {}
    totals: dict[str, list[float]] = {}  # "act:floor" -> [choices, sum of targets] (runs)
    for steps, episode, next_facts, index in per_episode:
        # main-v35: themed games stay out of the floor averages and the critic-or-floor choice.
        run = episode.get("kind") == "run" and not episode.get("theme")
        rewards = episode_rewards(
            episode, next_facts, settings.hp_reward, settings.death_credit, settings.max_hp_reward
        )
        if settings.value_scale != 1.0:
            rewards = [settings.value_scale * x for x in rewards]
        values = [s.behavior_value for s in steps]
        last = bootstrap.get(index, 0.0) if episode["status"] in BOOTSTRAPPED else 0.0
        fighting = [bool(s["facts"].get("in_fight")) for s in episode["steps"]]
        facts = [s["facts"] for s in episode["steps"]]
        split = two_level_advantages(rewards, values, last, fighting, critic_settings)
        floors: list[float | None] = [
            None
            if fighting[t] or floor_value is None
            else floor_value(facts[t].get("act"), facts[t].get("floor"))
            for t in range(len(steps))
        ]
        for t, step in enumerate(steps):
            step.target = split[t] + values[t]
            step.big_picture = not fighting[t]
            step.episode = index
            if run and step.big_picture and step.value_mask:
                key = f"{facts[t].get('act')}:{facts[t].get('floor')}"
                total = totals.setdefault(key, [0.0, 0.0])
                total[0] += 1
                total[1] += step.target
            if run and step.big_picture and step.value_mask:
                floor = floors[t]
                errors.setdefault(facts[t].get("act"), []).append(
                    (
                        (step.target - values[t]) ** 2,
                        None if floor is None else (step.target - floor) ** 2,
                    )
                )
        rows.append(
            {
                "steps": steps,
                "episode": episode,
                "rewards": rewards,
                "values": values,
                "last": last,
                "fighting": fighting,
                "floors": floors,
                "next_facts": next_facts,
            }
        )
    use_floor: dict[Any, bool] = {}
    acts: dict[str, Any] = {}
    for act, found in sorted(errors.items(), key=lambda kv: str(kv[0])):
        # Both errors on the same choices: those with a floor average (all, or none).
        both = [(a, b) for a, b in found if b is not None]
        critic_mse = math.fsum(a for a, _ in found) / len(found)
        floor_mse = math.fsum(b for _, b in both) / len(both) if both else None
        paired_mse = math.fsum(a for a, _ in both) / len(both) if both else None
        use = (
            settings.floor_fallback is not None
            and floor_mse is not None
            and paired_mse is not None
            and len(both) >= FALLBACK_MINIMUM
            and paired_mse > settings.floor_fallback * floor_mse
        )
        use_floor[act] = use
        acts[str(act)] = {
            "steps": len(found),
            "with_floor_average": len(both),
            "critic_mse": round(critic_mse, 6),
            "critic_mse_where_floor": None if paired_mse is None else round(paired_mse, 6),
            "floor_mse": None if floor_mse is None else round(floor_mse, 6),
            "uses": "floor" if use else "critic",
        }
    if credit_report is not None:
        credit_report.update(
            run_lam=settings.run_lam,
            critic_lam=settings.critic_lam,
            floor_fallback=settings.floor_fallback,
            **(
                {"near_share": settings.near_share, "near_lam": settings.near_lam}
                if settings.near_share
                else {}
            ),
            acts=acts,
            floor_targets={k: [int(n), round(x, 6)] for k, (n, x) in sorted(totals.items())},
        )
    if credit_report is not None and settings.death_credit:
        credit_report["death_credit"] = death_report([row["episode"] for row in rows], settings)
    loo = practice_baselines(rows, settings, credit_report)
    shadow_work = read_shadow(rows, settings, shadow, policy_scores)
    if credit_report is not None and shadow_work is not None:
        credit_report["shadow"] = shadow_work
    use_shadow = shadow is not None and settings.credit_critic == "shadow"
    out: list[Prepared] = []
    themes = ThemeCredit(settings)
    for n, row in enumerate(rows):
        steps, episode, values, floors = row["steps"], row["episode"], row["values"], row["floors"]
        fighting = row["fighting"]
        facts = [s["facts"] for s in episode["steps"]]
        if use_shadow and row.get("shadow") is not None:
            chosen = list(row["shadow"])  # main-v27: the shadow's values outside fights
        else:
            chosen = [
                float(floors[t])  # type: ignore[arg-type,unused-ignore]
                if not fighting[t]
                and floors[t] is not None
                and use_floor.get(facts[t].get("act"), False)
                else values[t]
                for t in range(len(steps))
            ]
        split = blended_advantages(row["rewards"], values, row["last"], fighting, settings, chosen)
        head = row.get("head")
        if head is not None and settings.pair_head_mix > 0.0:
            mix = settings.pair_head_mix
            split = [
                split[t] if head[t] is None else (1 - mix) * split[t] + mix * head[t]
                for t in range(len(split))
            ]
        if episode.get("theme"):
            split = themes.picks(row, split, chosen)
        auxiliary = auxiliary_targets(episode, row["next_facts"])
        for t, step in enumerate(steps):
            # Fight chains do not depend on ``run_lam`` or the values outside fights, so
            # in fights this equals the critic's own advantage, as before.
            step.advantage = split[t]
            if n in loo and fighting[t]:
                # main-v19: a practice try's fight steps also learn from how this try's
                # fight went compared with the other tries from the same start.
                mix = settings.practice_group_mix
                step.advantage = (1 - mix) * split[t] + mix * loo[n]
            step.auxiliary, step.auxiliary_mask = auxiliary[t]
            if accuracy is not None and step.big_picture and step.value_mask:
                accuracy.append(
                    (
                        facts[t].get("act"),
                        facts[t].get("floor"),
                        facts[t].get("kind"),
                        step.target,
                        step.behavior_value,
                    )
                )
        if episode.get("kind") == "run":
            themes.add(episode, steps)
        if starts and credits is not None:
            record_credits(row, settings, starts, credits)
        out.extend(steps)
    settled = themes.settle()
    if credit_report is not None and settled:
        credit_report["themes"] = settled
    return out


THEME_MINIMUM = 20  # themed choices an act needs for its own average


class ThemeCredit:
    """main-v35: credit in themed games.

    Their card rewards showing the theme are judged mainly by the whole run
    (``Settings.theme_near_share``). And a themed game is expected to go worse than the
    critic forecasts, because later rewards will force cards on it too. That is no fault of
    the choice at hand, so in each act the themed games' choices are measured against their
    own average (the theme rewards against theirs), moved to the ordinary games' average.
    Forced and own answers share one average: what is left is whether taking the theme's
    card went better or worse than the player's own answer."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.groups: dict[str, dict[Any, list[Prepared]]] = {"theme": {}, "other": {}}
        self.ordinary: dict[Any, list[float]] = {}
        self.forced: list[Prepared] = []

    def picks(
        self, row: dict[str, Any], split: list[float], big_values: Sequence[float]
    ) -> list[float]:
        """The game's advantages with its theme rewards' credit in place."""
        facts = [s["facts"] for s in row["episode"]["steps"]]
        if not any(f.get("theme") for f in facts):
            return split
        own = blended_advantages(
            row["rewards"],
            row["values"],
            row["last"],
            row["fighting"],
            replace(self.settings, near_share=self.settings.theme_near_share),
            big_values,
        )
        return [own[t] if f.get("theme") else split[t] for t, f in enumerate(facts)]

    def add(self, episode: dict[str, Any], steps: Sequence[Prepared]) -> None:
        for step, recorded in zip(steps, episode["steps"], strict=True):
            if not step.big_picture:
                continue
            facts = recorded["facts"]
            if not episode.get("theme"):
                self.ordinary.setdefault(facts.get("act"), []).append(step.advantage)
                continue
            step.themed = bool(facts.get("theme"))
            group = self.groups["theme" if step.themed else "other"]
            group.setdefault(facts.get("act"), []).append(step)
            if facts.get("theme") == "forced":
                self.forced.append(step)

    def settle(self) -> dict[str, Any]:
        """Move every group to the ordinary games' average; what was moved, for the record."""
        if not any(self.groups.values()):
            return {}
        everything = [x for found in self.ordinary.values() for x in found]
        report: dict[str, Any] = {"near_share": self.settings.theme_near_share}
        for name, acts in self.groups.items():
            whole = mean_or_zero([s.advantage for found in acts.values() for s in found])
            moved: dict[str, Any] = {}
            for act, found in sorted(acts.items(), key=lambda kv: str(kv[0])):
                enough = len(found) >= THEME_MINIMUM
                here = mean_or_zero([s.advantage for s in found]) if enough else whole
                base = self.ordinary.get(act) or []
                usual = mean_or_zero(base if len(base) >= THEME_MINIMUM else everything)
                for s in found:
                    s.advantage += usual - here
                moved[str(act)] = {"choices": len(found), "moved": round(usual - here, 5)}
            report[name] = moved
        report["forced"] = {
            "choices": len(self.forced),
            "mean_credit": round(mean_or_zero([s.advantage for s in self.forced]), 5),
        }
        return report


def mean_or_zero(values: Sequence[float]) -> float:
    return math.fsum(values) / len(values) if values else 0.0


def death_report(episodes: Sequence[dict[str, Any]], settings: Settings) -> dict[str, Any]:
    """main-v21 (reports only): deaths in fights credited by closeness, per game kind and
    fight type, with the mean closeness and the mean credit (in value units)."""
    rows: dict[str, list[tuple[float, float]]] = {}
    deaths: Counter[str] = Counter()
    for episode in episodes:
        if episode.get("status") != "died":
            continue
        kind = str(episode.get("kind"))
        deaths[kind] += 1
        fight = fatal_fight(episode)
        close = None if fight is None else closeness(fight)
        if fight is None or close is None:
            continue
        credit = settings.value_scale * death_reward(episode, settings.death_credit)
        rows.setdefault(f"{kind}:{fight.get('type')}", []).append((close, credit))
    return {
        "weight": settings.death_credit,
        "deaths": dict(sorted(deaths.items())),
        "credited": {
            k: {
                "deaths": len(v),
                "mean_closeness": round(statistics.fmean(c for c, _ in v), 4),
                "mean_credit": round(statistics.fmean(x for _, x in v), 5),
            }
            for k, v in sorted(rows.items())
        },
    }


def practice_baselines(
    rows: Sequence[dict[str, Any]],
    settings: Settings,
    credit_report: dict[str, Any] | None = None,
) -> dict[int, float]:
    """main-v19: per practice try (row index), its fight result minus the mean result of
    the other tries from the same saved start (``practice_group_mix`` above 0).

    A try's result is the sum of its declared rewards plus the critic's value after the
    fight (0 after a death), the same return its fight chain uses (``fight_gamma`` is 1).
    main-v20 (``practice_close``): a lost try also gets ``close_credit``, its closeness
    to winning. The baseline uses only the other tries' results, never this try's own,
    so it is an unbiased baseline; starts with one finished try are left alone."""
    if not settings.practice_group_mix:
        return {}
    groups: dict[str, list[tuple[int, float]]] = {}
    closeness: list[float] = []
    for n, row in enumerate(rows):
        episode = row["episode"]
        if episode.get("kind") != "own_fight" or not episode.get("start"):
            continue
        result = math.fsum(row["rewards"]) + row["last"]
        if settings.practice_close and episode.get("status") == "died":
            share = removed_share(episode)
            if share is not None:
                closeness.append(share)
                result += close_credit(episode, share, settings)
        groups.setdefault(str(episode["start"]), []).append((n, result))
    out: dict[int, float] = {}
    spreads: list[float] = []
    for tries in groups.values():
        if len(tries) < 2:
            continue
        total = math.fsum(r for _, r in tries)
        for n, r in tries:
            out[n] = r - (total - r) / (len(tries) - 1)
        spreads.append(max(r for _, r in tries) - min(r for _, r in tries))
    if credit_report is not None:
        credit_report["practice_groups"] = {
            "mix": settings.practice_group_mix,
            "starts": len(spreads),
            "tries": len(out),
            "mean_result_spread": round(statistics.fmean(spreads), 5) if spreads else None,
            "starts_with_different_results": sum(x > 1e-9 for x in spreads),
            **(
                {
                    "close": settings.practice_close,
                    "losses_credited": len(closeness),
                    "mean_enemy_hp_removed": round(statistics.fmean(closeness), 4)
                    if closeness
                    else None,
                }
                if settings.practice_close
                else {}
            ),
        }
    return out


def removed_share(episode: dict[str, Any]) -> float | None:
    """main-v20: the share of the enemies' HP a practice try removed before it ended,
    from the public enemy HP its fight record kept (at its first menu and at its last
    combat turn), between 0 and 1; None without a record."""
    fight = (episode.get("fights") or [None])[0]
    if not fight or fight.get("enemy_hp_start") is None or fight.get("enemy_hp_left") is None:
        return None
    start = max(1, int(fight["enemy_hp_start"]))
    return min(1.0, max(0.0, 1.0 - int(fight["enemy_hp_left"]) / start))


def close_credit(episode: dict[str, Any], share: float, settings: Settings) -> float:
    """main-v20: a lost practice try's closeness credit, in value units: ``practice_close``
    times its fight's declared reward times the share of the enemies' HP it removed. It
    never reaches the fight's reward, which a win earns in full with the HP it keeps and
    the critic's value after it, so every win stays above every loss."""
    fight = (episode.get("fights") or [{}])[0] or {}
    reward = FIGHT_REWARD.get(str(fight.get("type")), 0.0)
    return settings.practice_close * settings.value_scale * reward * share


Scorer = Callable[[list[Encoded]], tuple[list[float], list[list[float]]]]


def read_shadow(
    rows: list[dict[str, Any]],
    settings: Settings,
    shadow: Scorer | None,
    policy_scores: Scorer | None,
) -> dict[str, Any] | None:
    """main-v27: the shadow critic's values at the choices outside fights of this round's
    runs (``row["shadow"]``: the critic's values elsewhere) and, at single-menu choices,
    its which-is-better head's advantage for the chosen answer (``row["head"]``, None
    elsewhere; only when ``pair_head_mix`` is above 0, which needs ``policy_scores``)."""
    if shadow is None:
        return None
    began = time.monotonic()
    at: list[tuple[int, int]] = []
    for n, row in enumerate(rows):
        if row["episode"].get("kind") != "run":
            continue
        at.extend((n, t) for t in range(len(row["steps"])) if not row["fighting"][t])
    items = [rows[n]["steps"][t].factors[0][0].encoded() for n, t in at]
    values, logits = shadow(items) if items else ([], [])
    head_on = settings.pair_head_mix > 0.0 and policy_scores is not None
    policy = policy_scores(items)[1] if policy_scores is not None and head_on and items else []
    gaps = []
    for k, (n, t) in enumerate(at):
        row = rows[n]
        if row.get("shadow") is None:
            row["shadow"] = list(row["values"])
            row["head"] = [None] * len(row["steps"])
        row["shadow"][t] = values[k]
        gaps.append(values[k] - row["values"][t])
        step = row["steps"][t]
        if head_on and len(step.factors) == 1:
            from spireshift.entity_shadow import head_advantages

            row["head"][t] = head_advantages([logits[k]], [policy[k]], [step.factors[0][1]])[0]
    return {
        "choices_read": len(at),
        "mean_shadow_minus_critic": round(statistics.fmean(gaps), 5) if gaps else None,
        "mean_abs_shadow_minus_critic": round(statistics.fmean(abs(x) for x in gaps), 5)
        if gaps
        else None,
        "credit_critic": settings.credit_critic,
        "pair_head_mix": settings.pair_head_mix if head_on else 0.0,
        "seconds": round(time.monotonic() - began, 1),
    }


def record_credits(
    row: dict[str, Any],
    settings: Settings,
    starts: dict[tuple[str, int], str],
    credits: dict[str, Any],
) -> None:
    """The candidate credits for the original answer at each pair start in this episode."""
    episode = row["episode"]
    offsets: list[int] = []
    total = 0
    for step in episode["steps"]:
        offsets.append(total)
        total += len(step["factors"])
    here = [
        (t, starts[(episode["seed"], offsets[t])])
        for t in range(len(offsets))
        if (episode["seed"], offsets[t]) in starts and not row["fighting"][t]
    ]
    if not here:
        return
    candidates: dict[str, list[float]] = {}
    bases = (*CREDIT_BASES, "shadow") if row.get("shadow") is not None else CREDIT_BASES
    for lam in CREDIT_LAMS:
        for base in bases:
            if base == "shadow":
                chain = row["shadow"]  # main-v27: the shadow critic's values outside fights
            elif base == "floor":
                if any(f is None for t, f in enumerate(row["floors"]) if not row["fighting"][t]):
                    continue
                chain = [
                    float(f) if f is not None else v
                    for f, v in zip(row["floors"], row["values"], strict=True)
                ]
            else:
                chain = row["values"]
            candidates[credit_name(lam, base)] = two_level_advantages(
                row["rewards"],
                row["values"],
                row["last"],
                row["fighting"],
                replace(settings, run_lam=lam),
                big_values=chain,
            )
    if settings.near_share:
        # main-v31: the blend the policy learns from.
        candidates[BLEND] = blended_advantages(
            row["rewards"], row["values"], row["last"], row["fighting"], settings, row["values"]
        )
    for t, key in here:
        credits[key] = {
            "answer": [int(action) for _, action in episode["steps"][t]["factors"]],
            "act": episode["steps"][t]["facts"].get("act"),
            "credits": {name: round(values[t], 6) for name, values in candidates.items()},
        }


def credit_check(
    credits: dict[str, Any], pair_results: Sequence[dict[str, Any]]
) -> dict[str, list[float]]:
    """Per candidate credit, sums over this round's matched pair starts (main-v17).

    A start matches when its original game's answer is one of its pair's two answers:
    y is that answer's pair result minus the other's (averaged over a start's replays),
    x the candidate credit the original game gave that answer. The pair plays both
    answers on from the same menu with shared draws, so y is a separate, independent
    measure of the answer's worth. Sums: [n, x, y, xx, yy, xy, signs agree, y nonzero]."""
    gaps: dict[str, list[float]] = {}
    for pair in pair_results:
        known = credits.get(str(pair.get("start")))
        if known is None:
            continue
        answer = tuple(known["answer"])
        (xa, xb), (ra, rb) = pair["answers"], pair["results"]
        if answer == tuple(xa):
            gaps.setdefault(str(pair["start"]), []).append(ra - rb)
        elif answer == tuple(xb):
            gaps.setdefault(str(pair["start"]), []).append(rb - ra)
    sums: dict[str, list[float]] = {}
    for start, found in gaps.items():
        y = math.fsum(found) / len(found)
        for name, x in credits[start]["credits"].items():
            row = sums.setdefault(name, [0.0] * 8)
            row[0] += 1
            row[1] += x
            row[2] += y
            row[3] += x * x
            row[4] += y * y
            row[5] += x * y
            if y != 0:
                row[6] += (x > 0) == (y > 0)
                row[7] += 1
    return sums


def credit_summary(sums: dict[str, list[float]]) -> dict[str, Any]:
    """Correlation and sign agreement per candidate credit from accumulated sums."""
    out: dict[str, Any] = {}
    for name, (n, sx, sy, sxx, syy, sxy, agree, nonzero) in sorted(sums.items()):
        corr = None
        if n >= 3:
            vx, vy = n * sxx - sx * sx, n * syy - sy * sy
            if vx > 0 and vy > 0:
                corr = round((n * sxy - sx * sy) / math.sqrt(vx * vy), 4)
        out[name] = {
            "starts": int(n),
            "correlation": corr,
            "sign_agreement": round(agree / nonzero, 4) if nonzero else None,
        }
    return out


# Steps whose recorded menus are decoded and valued at once when a round is revalued.
REVALUE_CHUNK = 2048


def revalue(steps: Sequence[Prepared], value_of: Callable[[list[Encoded]], list[float]]) -> None:
    """Set each step's value from ``value_of`` on its first recorded menu."""
    for lo in range(0, len(steps), REVALUE_CHUNK):
        chunk = steps[lo : lo + REVALUE_CHUNK]
        values = value_of([s.factors[0][0].encoded() for s in chunk])
        for step, value in zip(chunk, values, strict=True):
            step.behavior_value = value


def branch_credit(
    branches: Sequence[tuple[list[Prepared], dict[str, Any], dict[str, Any] | None, int]],
    bootstrap: dict[int, float],
    settings: Settings,
    report: dict[str, Any] | None = None,
    marked: dict[int, float] | None = None,
    pair_results: list[dict[str, Any]] | None = None,
) -> list[Prepared]:
    """One step per branch decision, credited by its pair.

    Both games of a pair start from the same recorded game at the same menu. Their two
    answers there were drawn from the policy without replacement (so they differ), then
    both played on with shared draws to the end of the next boss fight (status
    "horizon", which bootstraps from the judge, like a capped game), a death or a
    victory. A side's result is the sum of its declared rewards plus that bootstrap.
    Answer a's advantage is ``w * (R_a - R_b)`` and b's the negative, with the pair's
    recorded weight ``w`` (``entity_policy.pair_weight``): an unbiased policy-gradient
    estimate for two answers drawn without replacement. Nothing else is learned from
    branch games. Only a single-menu answer drawn as a pair is credited; a pair missing
    a side (a failed game) is skipped.

    Grouped pairs (potion pairs, main-v12; removal pairs, main-v13) are credited against
    the critic instead (see below). A potion pair declared with ``score: "elite_boss"``
    (main-v13) is scored at the menu after its next elite or boss fight: its rewards up
    to there plus the critic's value of that menu (``marked``, by episode index), or its
    whole result when the game ended first. A side still played to the end of the game
    also reports its whole result, to check that score (reports only).
    """
    sides: dict[str, dict[int, tuple[Prepared, float, tuple[int, ...], float, dict[str, Any]]]] = {}
    # main-v25: a three-way pair's card-pick steps, by pair and side.
    card_steps: dict[str, dict[int, Prepared]] = {}
    whole: dict[str, dict[int, float]] = {}
    unweighted = 0
    for steps, episode, next_facts, index in branches:
        weight = episode["branch"].get("weight")
        # main-v30: a direct pair does not use the weight, so one of 0 (an answer the player
        # had given up) still compares its two answers.
        drawn = weight is not None if settings.direct_pairs else bool(weight)
        if not drawn or len(episode["steps"][0]["factors"]) != 1:
            unweighted += 1  # only single-menu answers drawn as a pair are credited
            continue
        rewards = episode_rewards(
            episode, next_facts, settings.hp_reward, settings.death_credit, settings.max_hp_reward
        )
        last = bootstrap.get(index, 0.0) if episode["status"] in BOOTSTRAPPED else 0.0
        result = settings.value_scale * math.fsum(rewards) + last
        mark = episode.get("checkpoint")
        score = episode["branch"].get("score")
        if score in SCORED_AT_MARK and episode["status"] != "horizon":
            # Played on to the game's end: keep the whole result for the check.
            whole.setdefault(episode["branch"]["pair"], {})[episode["branch"]["side"]] = result
        if score in SCORED_AT_MARK and mark and episode["status"] != "horizon":
            # Played on past its scoring menu: score it there.
            k = int(mark["decisions"])
            if not 1 <= k <= len(episode["steps"]) or marked is None or index not in marked:
                raise ValueError("A branch's scoring menu is not in its recorded game")
            upto = {**episode, "steps": episode["steps"][:k], "status": "horizon"}
            facts = {**public_facts(unpack(mark["public"])), "in_fight": False}
            early = episode_rewards(
                upto, facts, settings.hp_reward, max_hp_reward=settings.max_hp_reward
            )
            at_mark = settings.value_scale * math.fsum(early) + marked[index]
            # main-v21: a two-point pair (deck choices) keeps ``1 - two_point_split`` of
            # its result at the game's end; a game that ended before its scoring menu
            # (no mark) is scored at its end alone, as before.
            split = settings.two_point_split if score == "two_point" else 1.0
            result = split * at_mark + (1.0 - split) * result
        answer = tuple(int(action) for _, action in episode["steps"][0]["factors"])
        if len(steps) > 1:
            card_steps.setdefault(episode["branch"]["pair"], {})[episode["branch"]["side"]] = steps[
                1
            ]
        sides.setdefault(episode["branch"]["pair"], {})[episode["branch"]["side"]] = (
            steps[0],
            result,
            answer,
            float(weight),
            episode,
        )
    out: list[Prepared] = []
    by_menu: dict[str, dict[str, Any]] = {}
    detail: list[dict[str, Any]] = []
    same = unpaired = mismatched = 0
    ties: dict[str, int] = {}
    # main-v21 (reports only): every tied pair by menu and kind, and the signed result
    # gaps of grouped pairs (the group's answer minus the other side's).
    tie_kinds: dict[str, Counter[str]] = {}
    signed: dict[str, list[float]] = {}
    gaps: list[float] = []
    checks: list[tuple[float, float]] = []
    triples = 0
    card_pairs: list[tuple[Prepared, Prepared, str]] = []
    follow: dict[str, Counter[str]] = {}
    incomplete: Counter[str] = Counter()
    luck: dict[str, list[tuple[float, float]]] = {}
    reclaim: Counter[str] = Counter()
    favourites: dict[str, Counter[str]] = {}
    for key, pair in sides.items():
        twin = pair.get(2)
        if sorted(pair) not in ([0, 1], [0, 1, 2]):
            unpaired += 1
            continue
        (a, ra, xa, wa, ea), (b, rb, xb, wb, eb) = pair[0], pair[1]
        potion = ea["branch"].get("potion")
        group = ea["branch"].get("group") or potion
        if (
            xa == xb
            or not math.isclose(wa, wb, rel_tol=1e-9)
            or group != (eb["branch"].get("group") or eb["branch"].get("potion"))
        ):
            same += xa == xb  # neither happens when both sides drew as a pair
            mismatched += xa != xb
            continue
        menu = ea["branch"].get("menu")
        aligned = luck_alignment(ea["steps"], eb["steps"])
        if aligned is not None:
            luck.setdefault(str(menu), []).append(aligned)
        ended = [follow_state(e) for e in (ea, eb, *([] if twin is None else [twin[4]]))]
        for state in ended:
            if state is not None:
                follow.setdefault(str(menu), Counter())[state] += 1
        if settings.finished_pairs_only and {"unfinished", "missing"} & set(ended):
            incomplete[str(menu)] += 1  # its sides did not play the two answers out
            continue
        for e in (ea, eb, *([] if twin is None else [twin[4]])):
            if "withheld_claims" in e:
                # main-v27: skip sides, and the reward lists where the skipped card reward
                # was withheld (reports only).
                reclaim["skip_sides"] += 1
                reclaim["withheld_menus"] += int(e["withheld_claims"])
                reclaim["sides_withheld"] += int(e["withheld_claims"] > 0)
        # main-v25: a three-way pair. Side 2 repeated side ``partner``'s first answer and
        # then took a different card than the partner (``PairChooser.pick``). For two
        # cards drawn without replacement, p_A R_A + (1 - p_A) R_B (p_A: the partner's
        # card probability) is an unbiased estimate of that answer's result: the
        # partner's step takes the p_A part of its credit and side 2's the rest, on the
        # same answer. The two card picks then form an ordinary pair of their own.
        share, twin_credit = 1.0, None
        partner = int(ea["branch"].get("partner", -1))
        if twin is not None:
            t, rt, xt, wt, et = twin
            px, pe = (xa, ea) if partner == 0 else (xb, eb)
            ok = (
                group is not None
                and partner in (0, 1)
                and xt == px
                and math.isclose(wt, wa, rel_tol=1e-9)
            )
            picks = [(pe.get("pick") or {}), (et.get("pick") or {})]
            cards = card_steps.get(key) or {}
            if not ok:
                mismatched += 1
            elif (
                all(p.get("step") is not None and p.get("weight") for p in picks)
                and partner in cards
                and 2 in cards
                and math.isclose(picks[0]["weight"], picks[1]["weight"], rel_tol=1e-9)
                and pe["steps"][picks[0]["step"]]["factors"]
                != et["steps"][picks[1]["step"]]["factors"]
            ):
                triples += 1
                share = float(picks[0]["prob"])
                rp = ra if partner == 0 else rb
                twin_credit = (t, rt, share)
                estimate = share * rp + (1.0 - share) * rt
                ra, rb = (estimate, rb) if partner == 0 else (ra, estimate)
                cp, ct = cards[partner], cards[2]
                w = float(picks[0]["weight"])
                cp.advantage, ct.advantage = w * (rp - rt), w * (rt - rp)
                cp.gap = rp - rt
                card_tied = abs(rp - rt) <= PAIR_TIE
                card_menu = f"{menu}:card"
                if not (settings.drop_tied_pairs and card_tied):
                    card_pairs.append((cp, ct, card_menu))
                    row = by_menu.setdefault(card_menu, {"compared": 0, "gaps": []})
                    row["compared"] += 1
                    row["gaps"].append(abs(rp - rt))
                    better, worse = (picks[0], picks[1]) if rp > rt else (picks[1], picks[0])
                    detail.append(
                        {
                            "menu": card_menu,
                            **(
                                {"tie": "card", "answers": [picks[0]["card"], picks[1]["card"]]}
                                if card_tied
                                else {"better": better["card"], "worse": worse["card"]}
                            ),
                            "gap": round(abs(rp - rt), 4),
                        }
                    )
                else:
                    ties[card_menu] = ties.get(card_menu, 0) + 1
        tied = abs(ra - rb) <= PAIR_TIE
        probs = ea.get("pair_probs")
        if probs is not None and probs == eb.get("pair_probs") and probs[0] != probs[1]:
            # main-v28 (reports only): did the answer the policy preferred win its pair?
            name = favourite_kind(str(menu), ea, eb)
            row_f = favourites.setdefault(name, Counter())
            liked = 0 if probs[0] > probs[1] else 1
            row_f["tied" if tied else "won" if (ra > rb) == (liked == 0) else "lost"] += 1
        if tied:
            kind = tie_kind(ea, eb)
            tie_kinds.setdefault(str(ea["branch"].get("menu")), Counter())[kind] += 1
        if not group and settings.drop_tied_pairs and tied:
            # main-v19: an ordinary pair with equal results says nothing about its answers.
            ties[str(ea["branch"].get("menu"))] = ties.get(str(ea["branch"].get("menu")), 0) + 1
            continue
        a.replays = b.replays = int(ea["branch"].get("replays", 1))
        if sorted(whole.get(key, {})) == [0, 1]:
            checks.append((ra - rb, whole[key][0] - whole[key][1]))
        if group:
            # A potion pair (main-v12): side a drew from the policy restricted to the
            # potion answers G (drink, or discard), side b from the rest; w = P(G). For any
            # baseline c fixed before the draws, P(G) (R_a - c) on a's log-probability
            # plus (1 - P(G)) (R_b - c) on b's is an unbiased policy-gradient estimate
            # (each side's draw reweighted to the full policy; the baseline terms sum to
            # c * sum_x grad pi(x) = 0). c is the critic's value of the shared menu. The
            # other side's result is not a valid baseline here: it would add
            # grad P(G) (E[R | G] - E[R | not G]) a second time.
            # Removal pairs (main-v13) are credited the same way, with G the card-removal
            # answers.
            baseline = 0.5 * (a.behavior_value + b.behavior_value)
            if ea["branch"].get("smith_only") or group == "cancel":
                # main-v27: a campfire pair whose other side drew among the Smith answers
                # only (entity_policy.PairChooser.smith_only). Rest and Smith then form a
                # two-answer policy: w = P(Rest) / (P(Rest) + P(Smith)), and the
                # baseline w R_a + (1 - w) R_b gives a and b opposite advantages
                # (w (1 - w) (R_a - R_b)), so the gradient of P(Rest) + P(Smith) cancels:
                # an unbiased estimate of which of the two the policy should prefer, as
                # in main-v25's ``among`` pairs. Other campfire answers are not credited.
                # main-v28: a cancel pair the same way, with w = P(cancel) / (P(cancel) +
                # P(cards)) at the Smith's card menu (entity_policy.PairChooser).
                baseline = wa * ra + (1 - wa) * rb
            a.advantage, b.advantage = wa * (ra - baseline), (1 - wa) * (rb - baseline)
            if twin_credit is not None:
                t, rt, share = twin_credit
                g = wa if partner == 0 else 1 - wa
                p_step, p_result = (a, pair[0][1]) if partner == 0 else (b, pair[1][1])
                p_step.advantage = g * share * (p_result - baseline)
                t.advantage = g * (1 - share) * (rt - baseline)
            a.potion = b.potion = bool(potion)
            a.removal = b.removal = group == "remove"
            # main-v18: buy-or-not shop pairs, with G the menu's purchases.
            a.purchase = b.purchase = group == "buy"
            # main-v19: rest-or-not campfire pairs, with G the menu's Rest answers.
            a.rest = b.rest = group == "rest"
            # main-v20: skip-or-take card-reward pairs, with G the menu's Skip answer.
            a.skip = b.skip = group == "skip"
            # main-v28: cancel-or-upgrade pairs at the Smith's card menu.
            a.cancel = b.cancel = group == "cancel"
            a.in_fight = b.in_fight = bool(ea["steps"][0]["facts"].get("in_fight"))
            if twin_credit is not None:
                t = twin_credit[0]
                t.potion, t.removal, t.purchase = a.potion, a.removal, a.purchase
                t.rest, t.skip, t.in_fight = a.rest, a.skip, a.in_fight
                t.cancel = a.cancel
        else:
            # Unbiased credit for two answers drawn without replacement (``pair_weight``).
            a.advantage, b.advantage = wa * (ra - rb), wa * (rb - ra)
        gaps.append(abs(ra - rb))
        a.gap = ra - rb
        if settings.type_weights or settings.direct_pairs:
            a.pair_type = b.pair_type = str(ea["branch"].get("menu"))
        if pair_results is not None:
            # main-v17: for the credit check (``credit_check``).
            pair_results.append(
                {
                    "start": ea["branch"].get("start"),
                    "answers": [xa, xb],
                    "results": [ra, rb],
                    # main-v27: the shared start menu, for the which-is-better head.
                    "menu": a.factors[0][0],
                    "kind": str(menu),
                }
            )
        row = by_menu.setdefault(str(menu), {"compared": 0, "gaps": []})
        row["compared"] += 1
        row["gaps"].append(abs(ra - rb))
        if group:
            signed.setdefault(str(menu), []).append(ra - rb)
        # main-v22: the card the Smith side upgraded at a campfire pair (reports only).
        smith = next((e["smith_card"] for e in (ea, eb) if e.get("smith_card")), None)
        upgraded = {} if smith is None else {"smith_card": smith}
        if tied:
            # main-v21: a tie names neither answer the better one.
            detail.append(
                {
                    "menu": menu,
                    "tie": tie_kind(ea, eb),
                    "answers": [answer_label(ea), answer_label(eb)],
                    "gap": 0.0,
                    **upgraded,
                }
            )
        else:
            better, worse = (ea, eb) if ra > rb else (eb, ea)
            detail.append(
                {
                    "menu": menu,
                    "better": answer_label(better),
                    "worse": answer_label(worse),
                    "gap": round(abs(ra - rb), 4),
                    **({"group_side": "better" if ra > rb else "worse"} if group else {}),
                    **upgraded,
                }
            )
        if smith is not None:
            outcome = (
                "ties"
                if tied
                else "smith_better"
                if detail[-1]["better"] == "Smith"
                else "other_better"
            )
            cards = row.setdefault("smith_cards", {})
            tally = cards.setdefault(smith, {"smith_better": 0, "other_better": 0, "ties": 0})
            tally[outcome] += 1
        extra = [] if twin_credit is None else [twin_credit[0]]
        for step in (a, b, *extra):
            step.branch = step.big_picture = True
            step.target = step.behavior_value
            step.value_mask = 0.0
            step.auxiliary_mask = [0.0] * SIDE_TARGETS
            if settings.type_weights or settings.direct_pairs:
                step.pair_type = str(menu)
        if settings.direct_pairs:
            # One entry per pair. A three-way pair's side 2 is already in its partner's result.
            a.versus = b
            out.append(a)
        else:
            out.extend((a, b, *extra))
    for cp, ct, card_menu in card_pairs:
        for step in (cp, ct):
            step.branch = step.big_picture = True
            step.target = step.behavior_value
            step.value_mask = 0.0
            step.auxiliary_mask = [0.0] * SIDE_TARGETS
            step.replays = 1
            if settings.type_weights or settings.direct_pairs:
                step.pair_type = card_menu
        if settings.direct_pairs:
            cp.versus = ct
            out.append(cp)
        else:
            out.extend((cp, ct))
    if report is not None:
        report.update(
            pairs=len(sides),
            compared=len(gaps),
            same_answer=same,
            missing_side=unpaired,
            not_paired_draws=unweighted,
            weight_mismatch=mismatched,
            **({"tied_dropped": dict(sorted(ties.items()))} if settings.drop_tied_pairs else {}),
            mean_result_gap=round(statistics.fmean(gaps), 5) if gaps else None,
            **(
                {"death_credit": death_report([e for _, e, _, _ in branches], settings)}
                if settings.death_credit
                else {}
            ),
            **({"score_check": score_check(checks)} if checks else {}),
            by_menu={
                k: {
                    "compared": v["compared"],
                    "mean_result_gap": round(statistics.fmean(v["gaps"]), 5),
                    **({"ties": dict(sorted(tie_kinds[k].items()))} if k in tie_kinds else {}),
                    **({"group_answer": signed_gaps(signed[k])} if k in signed else {}),
                    **(
                        {"smith_cards": dict(sorted(v["smith_cards"].items()))}
                        if "smith_cards" in v
                        else {}
                    ),
                }
                for k, v in sorted(by_menu.items())
            },
            ties={k: dict(sorted(v.items())) for k, v in sorted(tie_kinds.items())},
            compared_pairs=detail,
            **({"three_way": {"pairs": triples, "card_pairs": len(card_pairs)}} if triples else {}),
            **(
                {"follow_through": {k: dict(sorted(v.items())) for k, v in sorted(follow.items())}}
                if follow
                else {}
            ),
            **({"unfinished_dropped": dict(sorted(incomplete.items()))} if incomplete else {}),
            **({"luck": luck_report(luck)} if luck else {}),
            **({"no_reclaim": dict(sorted(reclaim.items()))} if reclaim else {}),
            **({"favourites": favourite_report(favourites)} if favourites else {}),
        )
    return out


def follow_state(episode: dict[str, Any]) -> str | None:
    """Whether a pair side finished what its first answer opened: "finished" or "unfinished"
    as recorded (entity_game.pair_report), "missing" when it had to finish something and
    recorded nothing, None when it had nothing to finish."""
    recorded = episode.get("follow_through")
    if recorded:
        return str(recorded)
    branch, side = episode["branch"], episode["branch"]["side"]
    group = branch.get("group")
    # A three-way pair's side 2 repeats side ``partner``'s first answer.
    like = int(branch.get("partner", side)) if side == 2 else side
    committed = (
        (group == "cancel" and like == 1)
        or (bool(branch.get("commit_removal")) and like == 0)
        or (bool(branch.get("commit_upgrade")) and answer_label(episode) == "Smith")
    )
    return "missing" if committed else None


def luck_alignment(a: list[dict[str, Any]], b: list[dict[str, Any]]) -> tuple[float, float] | None:
    """main-v26 (reports only): how much of side a's play after its first answer drew the
    same random number as side b in the same situation (Chooser.situated; each step's
    ``draw`` fact names its situation and its count there). By count: what draws keyed by a
    running count (main-v25 and before) would have shared, the same situation at the same
    position. By situation: what the situated draws share, the same situation and count
    anywhere on side b. None when the sides recorded no situations."""
    la = [str(s["facts"].get("draw") or "") for s in a[1:]]
    lb = [str(s["facts"].get("draw") or "") for s in b[1:]]
    if not any(la) or not any(lb):
        return None
    labels = set(lb)
    by_count = sum(1 for k, x in enumerate(la) if x and k < len(lb) and lb[k] == x) / len(la)
    by_situation = sum(1 for x in la if x and x in labels) / len(la)
    return by_count, by_situation


def luck_report(luck: dict[str, list[tuple[float, float]]]) -> dict[str, Any]:
    """main-v26: the mean shares of luck_alignment by pair menu and over all pairs."""
    rows = {
        menu: {
            "pairs": len(v),
            "same_luck_by_count": round(statistics.fmean(x for x, _ in v), 4),
            "same_luck_by_situation": round(statistics.fmean(y for _, y in v), 4),
        }
        for menu, v in sorted(luck.items())
    }
    every = [x for v in luck.values() for x in v]
    return {
        "pairs": len(every),
        "same_luck_by_count": round(statistics.fmean(x for x, _ in every), 4),
        "same_luck_by_situation": round(statistics.fmean(y for _, y in every), 4),
        "by_menu": rows,
    }


# Branch scores that are worked out at the menu after the next elite or boss fight
# (main-v13 potion pairs, main-v19 "elite_boss" pairs, main-v21 "two_point" pairs).
SCORED_AT_MARK = frozenset({"elite_boss", "two_point"})


def tie_kind(a: dict[str, Any], b: dict[str, Any]) -> str:
    """main-v21 (reports only): how a tied pair tied. "both_died": both sides died (the
    same score from the same fights and floors); "same_state": both still playing at
    their scoring point with the same value; "other": anything else."""
    statuses = {a.get("status"), b.get("status")}
    if statuses == {"died"}:
        return "both_died"
    if statuses <= BOOTSTRAPPED:
        return "same_state"
    return "other"


def signed_gaps(gaps: Sequence[float]) -> dict[str, Any]:
    """main-v21 (reports only): a grouped pair's results, the group's answer (drink,
    discard, remove, buy, rest, skip) minus the other side's: how often each side
    scored higher, the ties apart, and the mean signed gap with its 95% range."""
    mean = statistics.fmean(gaps)
    half = 1.96 * statistics.stdev(gaps) / math.sqrt(len(gaps)) if len(gaps) > 1 else None
    return {
        "pairs": len(gaps),
        "group_better": sum(g > PAIR_TIE for g in gaps),
        "other_better": sum(g < -PAIR_TIE for g in gaps),
        "ties": sum(abs(g) <= PAIR_TIE for g in gaps),
        "mean_signed_gap": round(mean, 5),
        "range_95": None if half is None else round(half, 5),
    }


PAIR_TIE = 1e-9  # equal outcomes summed along different reward lists differ by rounding


def score_check(pairs: Sequence[tuple[float, float]]) -> dict[str, Any]:
    """How the early score of potion pairs played to the end compares with their whole
    results (reports only): per pair, (early gap, whole gap) between its two sides."""
    tie = 1e-9  # equal outcomes summed along different reward lists can differ by rounding
    decided = [(e, w) for e, w in pairs if abs(e) > tie and abs(w) > tie]
    return {
        "pairs": len(pairs),
        "early_ties": sum(abs(e) <= tie for e, _ in pairs),
        "whole_ties": sum(abs(w) <= tie for _, w in pairs),
        "same_order": sum((e > 0) == (w > 0) for e, w in decided),
        "both_decided": len(decided),
        "mean_early_gap": round(statistics.fmean(abs(e) for e, _ in pairs), 5),
        "mean_whole_gap": round(statistics.fmean(abs(w) for _, w in pairs), 5),
    }


def favourite_kind(menu: str, ea: dict[str, Any], eb: dict[str, Any]) -> str:
    """main-v28: the favourites report's row for a pair: its menu, and at a card reward
    whether both answers took a card ("card_reward_selection:cards") or one skipped."""
    if menu != "card_reward_selection":
        return menu
    labels = [answer_label(ea) or "", answer_label(eb) or ""]
    both = all(label.startswith("Take ") for label in labels)
    return f"{menu}:{'cards' if both else 'take_or_skip'}"


def favourite_report(rows: dict[str, Counter[str]]) -> dict[str, Any]:
    """Per pair kind: how often the answer the policy gave more probability won the pair,
    lost it or tied, and the share won of the untied (main-v28; above 0.5 means the policy's
    preferences agree with the pairs' results)."""
    out: dict[str, Any] = {}
    for name, row in sorted(rows.items()):
        decided = row["won"] + row["lost"]
        out[name] = {
            "won": row["won"],
            "lost": row["lost"],
            "tied": row["tied"],
            "won_share": round(row["won"] / decided, 3) if decided else None,
        }
    return out


def answer_label(episode: dict[str, Any]) -> str | None:
    """The label of the answer a branch game gave at its branch menu (reports only)."""
    blob, action = episode["steps"][0]["factors"][0]
    candidates = unpack(blob)["candidates"]
    if not 0 <= int(action) < len(candidates):
        return None
    label = candidates[int(action)].get("label")
    return None if label is None else str(label)


def value_check(steps: Sequence[Prepared]) -> dict[str, Any]:
    """How well the judge's values (as played) fit this round's targets, per level.

    Explained variance = 1 - Var(target - value) / Var(target): 1 is a perfect fit, 0 no
    better than a constant, below 0 worse. Reports only; nothing trains on it.
    """
    out: dict[str, Any] = {}
    for name, flag in (("big_picture", True), ("fight", False)):
        group = [s for s in steps if s.big_picture == flag and s.value_mask]
        if len(group) < 2:
            continue
        target = np.array([s.target for s in group])
        value = np.array([s.behavior_value for s in group])
        spread = float(target.var())
        out[name] = {
            "steps": len(group),
            "explained_variance": round(1 - float((target - value).var()) / spread, 4)
            if spread > 0
            else None,
            "target_std": round(float(target.std()), 5),
            "value_std": round(float(value.std()), 5),
            "value_rmse": round(float(np.sqrt(((target - value) ** 2).mean())), 5),
        }
    return out


def fit_quality(target: np.ndarray, value: np.ndarray) -> dict[str, Any]:
    """Explained variance, spreads and error of ``value`` as a forecast of ``target``."""
    spread = float(target.var())
    return {
        "steps": int(len(target)),
        "explained_variance": round(1 - float((target - value).var()) / spread, 4)
        if spread > 0
        else None,
        "target_std": round(float(target.std()), 5),
        "value_std": round(float(value.std()), 5),
        "value_rmse": round(float(np.sqrt(((target - value) ** 2).mean())), 5),
    }


# Floor bands for the critic report: each act's first and second half.
FLOOR_BANDS = ((1, 8), (9, 17), (18, 25), (26, 34), (35, 42), (43, 51), (52, 99))


def critic_accuracy(rows: Sequence[tuple[Any, Any, Any, float, float]]) -> dict[str, Any]:
    """How well the critic forecast the results of this round's choices outside fights,
    on games it had never been fitted on (its values are read before the round's
    update; main-v16, reports only): overall, by act, by floor band and by menu kind.
    Groups of fewer than 20 choices are left out."""
    if len(rows) < 2:
        return {}
    target = np.array([r[3] for r in rows], dtype=float)
    value = np.array([r[4] for r in rows], dtype=float)

    def grouped(key: Callable[[tuple[Any, Any, Any, float, float]], Any]) -> dict[str, Any]:
        groups: dict[str, list[int]] = {}
        for i, row in enumerate(rows):
            name = key(row)
            if name is not None:
                groups.setdefault(str(name), []).append(i)
        return {
            name: fit_quality(target[idx], value[idx])
            for name, idx in sorted(groups.items())
            if len(idx) >= 20
        }

    def band(row: tuple[Any, Any, Any, float, float]) -> str | None:
        floor = row[1]
        if not isinstance(floor, int):
            return None
        for lo, hi in FLOOR_BANDS:
            if lo <= floor <= hi:
                return f"{lo:02d}-{hi:02d}"
        return None

    return {
        "all": fit_quality(target, value),
        "by_act": grouped(lambda row: row[0]),
        "by_floor": grouped(band),
        "by_kind": grouped(lambda row: row[2]),
    }


@dataclass
class Planned:
    """A minibatch padded on the CPU ahead of time, in the exact layout ``evaluate`` uses."""

    groups: list[list[int]]
    batches: list[Batch]
    owner: Tensor
    chosen: Tensor
    first: Tensor
    count: int
    # (decision, answer) of every potion Discard answer in each step's first menu.
    discard_rows: Tensor | None = None
    discard_cols: Tensor | None = None


def plan(steps: Sequence[Prepared]) -> Planned:
    flat = [e.encoded() for s in steps for e, _ in s.factors]
    groups = chunks(flat)
    first = np.cumsum([0] + [len(s.factors) for s in steps])[:-1]
    rows = [int(first[i]) for i, s in enumerate(steps) for _ in s.discard]
    cols = [c for s in steps for c in s.discard]
    return Planned(
        groups,
        [collate([flat[i] for i in group]) for group in groups],
        torch.tensor([i for i, s in enumerate(steps) for _ in s.factors]),
        torch.tensor([a for s in steps for _, a in s.factors]),
        torch.tensor(first, dtype=torch.long),
        len(steps),
        torch.tensor(rows, dtype=torch.long) if rows else None,
        torch.tensor(cols, dtype=torch.long) if cols else None,
    )


def evaluate_planned(
    model: EntityPolicy, planned: Planned, device: torch.device
) -> tuple[Tensor, Tensor, Tensor]:
    """Same arithmetic as ``forward_all`` followed by the joint answer probability."""
    joint, spread, values, _ = evaluate_split(model, planned, device)
    return joint, spread, values


def evaluate_split(
    model: EntityPolicy, planned: Planned, device: torch.device
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """``evaluate_planned`` plus each step's Discard part of its first menu's entropy
    (``evaluate_menus`` without the answers' log-probabilities)."""
    joint, spread, values, discard, _ = evaluate_menus(model, planned, device)
    return joint, spread, values, discard


def evaluate_menus(
    model: EntityPolicy, planned: Planned, device: torch.device
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """``evaluate_planned``, each step's Discard part of its first menu's entropy, and the
    log-probability of every answer of each step's first menu (padding: -inf).

    With D the menu's potion Discard answers and P_D their total probability, the
    entropy H splits exactly into H_D = -sum_{i in D} p_i log p_i - (1 - P_D) log(1 - P_D)
    (whether to discard, and which) and H - H_D = (1 - P_D) H(answer | not a discard).
    H_D is 0 on a menu without a Discard answer."""
    parts = []
    for group, batch in zip(planned.groups, planned.batches, strict=True):
        logits, values = model(batch.to(device))
        parts.append((group, logits, values))
    width = max(p[1].shape[1] for p in parts)
    order = torch.tensor([i for g, _, _ in parts for i in g], device=device)
    logits = torch.cat(
        [nn.functional.pad(x, (0, width - x.shape[1]), value=float("-inf")) for _, x, _ in parts]
    )
    values = torch.cat([v for _, _, v in parts])
    inverse = torch.empty_like(order)
    inverse[order] = torch.arange(len(order), device=device)
    logits, values = logits[inverse], values[inverse]
    owner, chosen = planned.owner.to(device), planned.chosen.to(device)
    logs = torch.log_softmax(logits, -1)
    picked = logs.gather(1, chosen.unsqueeze(1)).squeeze(1)
    probability = logs.exp()
    entropy = -(probability * logs.masked_fill(~torch.isfinite(logs), 0.0)).sum(-1)
    joint = torch.zeros(planned.count, device=device).index_add(0, owner, picked)
    spread = torch.zeros(planned.count, device=device).index_add(0, owner, entropy)
    discard = torch.zeros(planned.count, device=device)
    if planned.discard_rows is not None and planned.discard_cols is not None:
        rows, cols = planned.discard_rows.to(device), planned.discard_cols.to(device)
        p, lp = probability[rows, cols], logs[rows, cols]
        decisions = logs.shape[0]
        mass = torch.zeros(decisions, device=device).index_add(0, rows, p)
        own = torch.zeros(decisions, device=device).index_add(0, rows, -(p * lp))
        rest = (1 - mass).clamp(min=1e-12)
        part = own - rest * torch.log(rest)
        discard = discard.index_add(0, owner, part)
    first = planned.first.to(device)
    return joint, spread, values[first], discard, logs[first]


def evaluate(
    model: EntityPolicy, steps: Sequence[Prepared], device: torch.device
) -> tuple[Tensor, Tensor, Tensor]:
    """Joint log-probability of each step's answer, its entropy, and value outputs."""
    return evaluate_planned(model, plan(steps), device)


def ema_update(ema: EntityPolicy, model: EntityPolicy, decay: float) -> None:
    with torch.no_grad():
        for a, b in zip(ema.parameters(), model.parameters(), strict=True):
            a.mul_(decay).add_(b.detach().to(a.device), alpha=1 - decay)


def level_weights(chunk: Sequence[Prepared], settings: Settings) -> list[float] | None:
    """Per-step loss weights giving big-picture steps ``run_share`` of a minibatch.

    None means a plain mean (flat credit). A minibatch holding only one level
    weighs its steps equally.
    """
    if settings.credit != "two_level":
        return None
    big = sum(s.big_picture for s in chunk)
    rest = len(chunk) - big
    if any(s.weight != 1.0 for s in chunk):
        # Weighted steps (paired branches): each level keeps its share, split by weight.
        totals = {
            flag: math.fsum(s.weight for s in chunk if s.big_picture == flag)
            for flag in (True, False)
        }
        if not big or not rest:
            total = totals[True] + totals[False]
            return [s.weight / total for s in chunk]
        return [
            (settings.run_share if s.big_picture else 1 - settings.run_share)
            * s.weight
            / totals[s.big_picture]
            for s in chunk
        ]
    if not big or not rest:
        return [1.0 / len(chunk)] * len(chunk)
    return [
        settings.run_share / big if s.big_picture else (1 - settings.run_share) / rest
        for s in chunk
    ]


@dataclass
class Minibatch:
    """Everything one update needs, built on the CPU by the padding thread."""

    chunk: list[Prepared]
    pieces: list[tuple[Tensor, Planned]]  # positions in chunk, learned one piece at a time
    weights: Tensor | None
    old: Tensor
    proximal: Tensor | None
    advantage: Tensor
    target: Tensor
    auxiliary: Tensor
    auxiliary_mask: Tensor
    levels: dict[bool, list[int]]
    value_mask: Tensor | None = None  # None: every step has a value target
    entropy_weight: Tensor | None = None  # per-step entropy weight (None: ``entropy``)
    # Per-step extra weight on the Discard part of the entropy (None: no split).
    discard_weight: Tensor | None = None
    # main-v32 (``tried_weight``): the least each step counts for. None: no floor.
    least: Tensor | None = None
    # main-v35: the most each step counts for: 1 at a themed game's theme rewards, where the
    # player's own answers are drawn about half as often as it wants them. None: the cap.
    most: Tensor | None = None


def grouped_step(step: Prepared) -> bool:
    """A grouped pair's decision (credited against a baseline, not the other side)."""
    return step.potion or step.removal or step.purchase or step.rest or step.skip or step.cancel


def pair_scale(step: Prepared) -> str:
    """The scale group of a paired branch step: potion, removal, purchase (main-v18) or
    an ordinary pair; main-v25 (``type_weights``): its own pair type."""
    if step.pair_type:
        return f"type:{step.pair_type}"
    if step.potion:
        return "potion"
    if step.removal:
        return "removal"
    if step.rest:
        return "rest"
    if step.skip:
        return "skip"
    if step.cancel:
        return "cancel"
    return "purchase" if step.purchase else "branch"


def normalized(step: Prepared, scale: dict[Any, tuple[float, float]]) -> float:
    """Advantage normalized within its group: fight, big-picture, paired branch, potion
    pair or removal pair."""
    mean, std = scale[pair_scale(step) if step.branch else step.big_picture]
    return (step.advantage - mean) / std


def minibatch(
    chunk: list[Prepared],
    settings: Settings,
    scale: dict[Any, tuple[float, float]],
    two_level: bool,
    budget: int = PIECE_BUDGET,
) -> Minibatch:
    weights = level_weights(chunk, settings)
    return Minibatch(
        chunk,
        [(torch.tensor(piece), plan([chunk[i] for i in piece])) for piece in pieces(chunk, budget)],
        None if weights is None else torch.tensor(weights),
        torch.tensor([s.old_log_probability for s in chunk]),
        torch.tensor([s.proximal_log_probability for s in chunk]) if settings.decoupled else None,
        torch.tensor([normalized(s, scale) for s in chunk]),
        torch.tensor([s.target for s in chunk]),
        torch.tensor([side_row(s.auxiliary) for s in chunk]),
        torch.tensor([side_row(s.auxiliary_mask) for s in chunk]),
        {
            flag: [i for i, s in enumerate(chunk) if s.big_picture == flag]
            for flag in ((True, False) if two_level else ())
        },
        torch.tensor([s.value_mask for s in chunk])
        if any(s.value_mask != 1.0 for s in chunk)
        else None,
        None
        if settings.fight_entropy is None
        else torch.tensor(
            [
                settings.entropy if s.big_picture and not s.in_fight else settings.fight_entropy
                for s in chunk
            ]
        ),
        None
        if settings.discard_entropy is None
        else torch.tensor(
            [
                settings.discard_entropy - settings.entropy
                if s.discard and s.big_picture and not s.in_fight
                else 0.0
                for s in chunk
            ]
        ),
        None
        if not settings.tried_weight
        else torch.tensor(
            [settings.tried_weight if s.big_picture and not s.in_fight else 0.0 for s in chunk]
        ),
        None
        if not any(s.themed for s in chunk)
        else torch.tensor(
            [
                min(1.0, settings.stale_weight_cap) if s.themed else settings.stale_weight_cap
                for s in chunk
            ]
        ),
    )


def side_row(values: Sequence[float]) -> list[float]:
    """A step's side-prediction targets (or mask) at the full SIDE_TARGETS width: steps
    recorded before main-v21 (and human examples) have no enemy-HP column, so it is
    unknown (masked) for them."""
    row = [float(x) for x in values]
    return row + [0.0] * (SIDE_TARGETS - len(row))


def prefetched(make: Callable[[list[int]], Minibatch], batches: list[list[int]]) -> Any:
    """Yield minibatches in order while a background thread pads the next ones."""
    ready: queue.Queue[tuple[str, Any]] = queue.Queue(maxsize=2)
    stop = threading.Event()

    def produce() -> None:
        try:
            for batch in batches:
                item = ("ok", make(batch))
                while not stop.is_set():
                    try:
                        ready.put(item, timeout=0.1)
                        break
                    except queue.Full:
                        continue
                if stop.is_set():
                    return
            ready.put(("done", None))
        except BaseException as error:  # noqa: BLE001 - handed to the learner thread
            ready.put(("error", error))

    worker = threading.Thread(target=produce, daemon=True)
    worker.start()
    try:
        while True:
            kind, value = ready.get()
            if kind == "done":
                return
            if kind == "error":
                raise value
            yield value
    finally:
        stop.set()
        worker.join(timeout=5)


def forced_step(step: Prepared) -> bool:
    """Whether every menu of a decision had a single answer (main-v31)."""
    return not step.branch and all(menu.answers == 1 for menu, _ in step.factors)


def without_most_sure(
    steps: list[Prepared], settings: Settings, rng: random.Random
) -> tuple[list[Prepared], int]:
    """main-v32 (``Settings.sure_share``): the steps the policy's update reads, and how many
    sure fight choices it leaves out. A kept one is a copy that counts for all it stands for,
    so the critic's own phase, which shares the steps, sees them unchanged."""
    line = math.log(settings.sure_cap)
    out: list[Prepared] = []
    left_out = 0
    for s in steps:
        if s.big_picture or s.branch or s.old_log_probability <= line:
            out.append(s)
        elif rng.random() < settings.sure_share:
            out.append(replace(s, weight=s.weight / settings.sure_share))
        else:
            left_out += 1
    return out, left_out


PROXIMAL_CHUNK = 256


def proximal_log_probabilities(
    model: EntityPolicy,
    steps: list[Prepared],
    settings: Settings,
    device: torch.device,
    menus: list[np.ndarray | None] | None = None,
) -> None:
    """Record each step's answer probability under the weights at the start of this update.

    ``menus`` (main-v30) receives, per step, every answer's log-probability at the choices
    the certainty and movement rules read (``entity_direct.limited``), else None."""
    model.eval()
    with torch.inference_mode():
        # Read in chunks of at most PROXIMAL_CHUNK steps, whatever the minibatch size.
        for lo in range(0, len(steps), PROXIMAL_CHUNK):
            chunk = steps[lo : lo + PROXIMAL_CHUNK]
            joint, _, _, _, logs = evaluate_menus(model, plan(chunk), device)
            for step, value in zip(chunk, joint.tolist(), strict=True):
                step.proximal_log_probability = value
            if menus is not None:
                table = logs.cpu().numpy()
                menus.extend(
                    row[np.isfinite(row)].copy() if entity_direct.limited(step) else None
                    for step, row in zip(chunk, table, strict=True)
                )


def fit(
    model: EntityPolicy,
    ema: EntityPolicy,
    optimizer: torch.optim.Optimizer,
    steps: list[Prepared],
    settings: Settings,
    device: torch.device,
    seed: int,
    piece_budget: int = PIECE_BUDGET,
    critic: EntityPolicy | None = None,
    critic_optimizer: torch.optim.Optimizer | None = None,
    train_critic: bool = True,
) -> dict[str, Any]:
    """PPO epochs over one round of steps; stop early if the policy moves too far.

    ``train_critic=False`` (main-v17): only the policy learns here; the separate critic
    learns afterwards in its own phase (``fit_critic``).

    With two-level credit, advantages are normalized within each level (their
    scales differ), every minibatch holds the same mix of the two levels, and
    each level gets its declared share of the policy, value and entropy terms.
    With a separate critic (``settings.separate_critic``) the value and auxiliary
    terms train ``critic`` with ``critic_optimizer``, and ``model`` learns only the
    policy and entropy terms; each network's gradient is clipped on its own.
    """
    if settings.separate_critic != (critic is not None) or (critic is None) != (
        critic_optimizer is None
    ):
        raise ValueError("A separate critic needs its network and optimizer, and only then")
    if not steps:
        return {"steps": 0, "updates": 0, "stop_reason": "no_experience"}
    two_level = settings.credit == "two_level"
    judged = [s for s in steps if not s.branch]
    paired = [s for s in steps if s.branch]
    # main-v30: direct pairs learn beside the ordinary choices, not among them.
    lifts = bool(settings.odds_floor and settings.lift_weight)
    limits = bool(settings.certainty_weight or settings.move_weight or lifts)
    if (settings.direct_pairs or limits) and not (two_level and settings.decoupled):
        raise ValueError("Direct pairs and the limits need two-level credit and decoupled PPO")
    versus: list[entity_direct.Duel] = []
    gap_scale = 0.0
    if settings.direct_pairs:
        if settings.type_weights:
            raise ValueError("Direct pairs share one scale: type_weights must be off")
        versus, gap_scale = entity_direct.duels(paired, settings)
        steps, paired = judged, []
    checked = value_check(judged)
    advantages = np.array([s.advantage for s in judged])
    mean, std = float(advantages.mean()), float(advantages.std()) + 1e-8
    scale: dict[Any, tuple[float, float]] = {False: (mean, std), True: (mean, std)}
    levels: dict[str, Any] = {}
    branch_stats: dict[str, Any] = {}
    if paired:
        # Each pair's two advantages are opposite, so the group mean is zero by design.
        # Potion pairs (credited against the critic) are scaled on their own, unshifted:
        # a shift would change their unbiased estimate.
        typed = sorted({pair_scale(s) for s in paired if s.pair_type})
        for key in ("branch", "potion", "removal", "purchase", "rest", "skip", "cancel", *typed):
            members = [s for s in paired if pair_scale(s) == key]
            gaps = np.array([s.advantage for s in members] or [0.0])
            scale[key] = (0.0, float(np.sqrt((gaps**2).mean())) + 1e-8)
        ordinary = sum(s.big_picture for s in judged)
        uncapped = settings.branch_share / (1 - settings.branch_share) * ordinary / len(paired)
        multiplier = min(settings.branch_weight_cap, uncapped)
        # main-v13: grouped pairs (potion, removal) may have their own cap; the replays of
        # one start share its weight.
        grouped = min(
            settings.branch_weight_cap
            if settings.group_weight_cap is None
            else settings.group_weight_cap,
            uncapped,
        )
        for s in paired:
            s.weight = (grouped if grouped_step(s) else multiplier) / s.replays
        type_report: dict[str, Any] = {}
        if settings.type_weights:
            # main-v25: every pair type an equal share of the pairs' budget (the same total
            # as above), split over its steps; at most the cap of its kind per step.
            budget = uncapped * len(paired)
            counts = Counter(s.pair_type for s in paired)
            per_type: dict[str, float] = {}
            for name, n in counts.items():
                kind = [s for s in paired if s.pair_type == name]
                is_grouped = any(grouped_step(s) for s in kind)
                cap = (
                    settings.group_weight_cap
                    if is_grouped and settings.group_weight_cap is not None
                    else settings.branch_weight_cap
                )
                per_type[name] = min(cap, budget / (len(counts) * n))
            for s in paired:
                s.weight = per_type[s.pair_type]
            type_report = {
                name or "untyped": {
                    "steps": counts[name],
                    "weight": round(per_type[name], 3),
                    "advantage_rms": round(scale[f"type:{name}"][1], 5) if name else None,
                }
                for name in sorted(counts)
            }
        total = math.fsum(s.weight for s in paired)
        branch_stats = {
            "steps": len(paired),
            "potion_steps": sum(s.potion for s in paired),
            "removal_steps": sum(s.removal for s in paired),
            "advantage_rms": scale["branch"][1],
            "potion_advantage_rms": scale["potion"][1],
            "removal_advantage_rms": scale["removal"][1],
            "weight_multiplier": round(multiplier, 3),
            "group_weight_multiplier": round(grouped, 3),
            **(
                {
                    "types": {
                        name: {
                            **row,
                            "share_of_big_picture_loss": round(
                                math.fsum(
                                    s.weight for s in paired if (s.pair_type or "untyped") == name
                                )
                                / (total + ordinary),
                                4,
                            ),
                        }
                        for name, row in type_report.items()
                    }
                }
                if type_report
                else {}
            ),
            "share_of_big_picture_loss": round(total / (total + ordinary), 4),
            "potion_share_of_big_picture_loss": round(
                math.fsum(s.weight for s in paired if s.potion) / (total + ordinary), 4
            ),
            "removal_share_of_big_picture_loss": round(
                math.fsum(s.weight for s in paired if s.removal) / (total + ordinary), 4
            ),
            **(
                {
                    "purchase_steps": sum(s.purchase for s in paired),
                    "purchase_advantage_rms": scale["purchase"][1],
                    "purchase_share_of_big_picture_loss": round(
                        math.fsum(s.weight for s in paired if s.purchase) / (total + ordinary),
                        4,
                    ),
                }
                if any(s.purchase for s in paired)
                else {}
            ),
            **(
                {
                    "rest_steps": sum(s.rest for s in paired),
                    "rest_advantage_rms": scale["rest"][1],
                    "rest_share_of_big_picture_loss": round(
                        math.fsum(s.weight for s in paired if s.rest) / (total + ordinary), 4
                    ),
                }
                if any(s.rest for s in paired)
                else {}
            ),
            **(
                {
                    "skip_steps": sum(s.skip for s in paired),
                    "skip_advantage_rms": scale["skip"][1],
                    "skip_share_of_big_picture_loss": round(
                        math.fsum(s.weight for s in paired if s.skip) / (total + ordinary), 4
                    ),
                }
                if any(s.skip for s in paired)
                else {}
            ),
        }
    if two_level:
        for flag, name in ((True, "big_picture"), (False, "fight")):
            group = np.array([s.advantage for s in judged if s.big_picture == flag])
            if len(group):
                scale[flag] = (float(group.mean()), float(group.std()) + 1e-8)
            levels[f"{name}_steps"] = len(group)
            levels[f"{name}_advantage_mean"] = scale[flag][0] if len(group) else None
            levels[f"{name}_advantage_std"] = scale[flag][1] if len(group) else None
    forced = 0
    if settings.skip_forced:
        # main-v31: a decision with one possible answer moves nothing (see ``Settings``).
        learned = [s for s in steps if not forced_step(s)]
        forced, steps = len(steps) - len(learned), learned
        if not steps:
            return {"steps": 0, "updates": 0, "stop_reason": "no_experience", "forced": forced}
    size = settings.policy_minibatch or settings.minibatch_steps
    sure = 0
    if settings.sure_share < 1.0:
        steps, sure = without_most_sure(steps, settings, random.Random(f"sure-{seed}"))
    rng = random.Random(seed)
    order = list(range(len(steps)))
    big = [i for i, s in enumerate(steps) if s.big_picture]
    rest = [i for i, s in enumerate(steps) if not s.big_picture]
    staleness: dict[str, Any] = {}
    menus: list[np.ndarray | None] | None = [] if limits else None
    if versus:
        model.eval()
        entity_direct.note_starts(model, versus, device)
    if settings.decoupled:
        proximal_log_probabilities(model, steps, settings, device, menus)
        proximal = [s.proximal_log_probability for s in steps]
        if any(x is None for x in proximal):
            raise ValueError("A step has no proximal probability")
        gaps = np.array([s.old_log_probability for s in steps]) - np.array(proximal, dtype=float)
        weights = np.exp(-gaps)
        staleness = {
            "behavior_to_proximal_kl": float(gaps.mean()),
            "weight_mean": float(np.minimum(weights, settings.stale_weight_cap).mean()),
            "weight_capped_fraction": float((weights > settings.stale_weight_cap).mean()),
        }
    model.train()
    if critic is not None and train_critic:
        critic.train()
    updates, stop = 0, "epoch_limit"
    totals: dict[str, list[Tensor]] = {"policy": [], "value": [], "auxiliary": [], "entropy": []}
    kl = 0.0
    level_kl: dict[str, float | None] = {}
    # main-v27: [fight, outside-fight] plain KL after each pass ("levels" measure).
    stop_kls: list[list[float | None]] = []
    # Mean answer entropy per level over every update (reports only).
    level_entropy: dict[bool, list[Tensor]] = {True: [], False: []}
    waited = 0.0
    device_seen: dict[str, float] = {}
    # main-v30 (reports only): the pairs' and the two limits' losses, and pushing pairs.
    extra_losses: dict[str, list[Tensor]] = {
        "pair": [],
        "certainty": [],
        "movement": [],
        "lift": [],
        "hold": [],
        "score": [],
    }
    pushing: list[int] = []
    gradient_norms: list[Tensor] = []

    def make(batch: list[int]) -> Minibatch:
        return minibatch([steps[i] for i in batch], settings, scale, two_level, piece_budget)

    odds = entity_direct.odds_report(menus, [s.discard for s in steps]) if menus is not None else {}
    if settings.score_weight and menus is None:
        raise ValueError("Scored card rewards need the limits' menus (main-v30)")
    # main-v36: what the scored card rewards' odds are pulled toward.
    aims = entity_scores.targets_of(steps, menus, settings) if menus is not None else []
    aimed_at = any(aim is not None for aim in aims)
    asked = entity_scores.score_report(menus, steps) if menus is not None and aimed_at else {}
    holding = lifts and settings.hold_fights > 0 and entity_direct.collapsed(odds)
    for epoch in range(settings.epochs):
        if two_level:
            # Same mix of the two levels in every minibatch.
            rng.shuffle(big)
            rng.shuffle(rest)
            count = max(1, math.ceil(len(steps) / size))
            batches = [
                big[b * len(big) // count : (b + 1) * len(big) // count]
                + rest[b * len(rest) // count : (b + 1) * len(rest) // count]
                for b in range(count)
            ]
        else:
            rng.shuffle(order)
            batches = [order[lo : lo + size] for lo in range(0, len(order), size)]
        # Read back once per epoch, in update order, so the arithmetic matches a per-update read.
        kls: list[Tensor] = []
        split_kls: dict[bool, list[Tensor]] = {True: [], False: []}
        source = prefetched(make, batches)
        turns = iter(entity_direct.split(versus, len(batches), rng) if versus else ())
        done = 0
        while True:
            t = time.monotonic()
            item = next(source, None)
            waited += time.monotonic() - t
            if item is None:
                break
            w = None if item.weights is None else item.weights.to(device)
            count = len(item.chunk)
            here = batches[done]
            done += 1
            old_all = item.old.to(device)
            adv_all = item.advantage.to(device)
            proximal_all = None if item.proximal is None else item.proximal.to(device)
            target_all = item.target.to(device)
            # main-v21: the side columns of the network that learns them (its own width).
            side = (critic if critic is not None else model).config.outputs - 1
            aux_target_all = item.auxiliary[:, :side].to(device)
            aux_mask_all = item.auxiliary_mask[:, :side].to(device)
            aux_total = aux_mask_all.sum().clamp(min=1)
            optimizer.zero_grad(set_to_none=True)
            if critic_optimizer is not None:
                critic_optimizer.zero_grad(set_to_none=True)
            entropy_weight_all = (
                None if item.entropy_weight is None else item.entropy_weight.to(device)
            )
            discard_weight_all = (
                None if item.discard_weight is None else item.discard_weight.to(device)
            )
            least_all = None if item.least is None else item.least.to(device)
            most_all = None if item.most is None else item.most.to(device)
            joint_all = torch.zeros(count, device=device)
            entropy_all = torch.zeros(count, device=device)
            terms: dict[str, Tensor] = {}
            for positions, planned in item.pieces:
                at = positions.to(device)
                piece_w = None if w is None else w[at]

                def share(x: Tensor, piece_w: Tensor | None = piece_w, n: int = count) -> Tensor:
                    """This piece's part of a whole-minibatch average."""
                    return x.sum() / n if piece_w is None else (x * piece_w).sum()

                joint, entropy, values, discard_part, logs = evaluate_menus(model, planned, device)
                if (updates + 1) % settings.drain_every == 0:
                    note_forward(device, device_seen)
                old, adv = old_all[at], adv_all[at]
                if proximal_all is None:
                    ratio = torch.exp(joint - old)
                    surrogate = torch.min(
                        ratio * adv, ratio.clamp(1 - settings.clip, 1 + settings.clip) * adv
                    )
                else:
                    ratio = entity_direct.bounded_ratio(
                        joint - proximal_all[at], settings.ratio_cap
                    )
                    behavior = torch.exp(proximal_all[at] - old).clamp(
                        max=settings.stale_weight_cap
                    )
                    if most_all is not None:
                        behavior = torch.minimum(behavior, most_all[at])
                    if least_all is not None:
                        least = least_all[at]
                        if settings.odds_floor:
                            least = entity_direct.least_counted(
                                least, adv, joint, settings.odds_floor
                            )
                        behavior = torch.maximum(behavior, least)
                    surrogate = behavior * torch.min(
                        ratio * adv, ratio.clamp(1 - settings.clip, 1 + settings.clip) * adv
                    )
                policy_loss = -share(surrogate)
                entropy_mean = share(entropy)
                entropy_term = (
                    settings.entropy * entropy_mean
                    if entropy_weight_all is None
                    else share(entropy * entropy_weight_all[at])
                )
                if discard_weight_all is not None:
                    # The Discard part of the entropy keeps the discard weight instead.
                    entropy_term = entropy_term + share(discard_part * discard_weight_all[at])
                limit_term: Tensor | None = None
                if menus is not None:
                    # main-v30: how sure, and how far moved, the choices outside fights are.
                    mine = [here[i] for i in positions.tolist()]
                    kept = [j for j, i in enumerate(mine) if menus[i] is not None]
                    if kept:
                        rows = torch.tensor(kept, device=device)
                        start, offered, counted = entity_direct.padded_rows(
                            [row for j in kept if (row := menus[mine[j]]) is not None],
                            [steps[mine[j]].discard for j in kept],
                            logs.shape[1],
                        )
                        certain, moved_far = entity_direct.menu_terms(
                            logs[rows],
                            start.to(device),
                            offered.to(device),
                            counted.to(device),
                            settings,
                        )
                        row_w = None if piece_w is None else piece_w[rows]
                        certain_mean = share(certain, row_w)
                        moved_mean = share(moved_far, row_w)
                        limit_term = (
                            settings.certainty_weight * certain_mean
                            + settings.move_weight * moved_mean
                        )
                        found_limits = [("certainty", certain_mean), ("movement", moved_mean)]
                        if lifts:
                            # main-v34: answers the player has all but ruled out come back
                            # to the floor.
                            under = entity_direct.lift_terms(
                                logs[rows], counted.to(device), settings.odds_floor
                            )
                            lift_mean = share(under, row_w)
                            limit_term = limit_term + settings.lift_weight * lift_mean
                            found_limits.append(("lift", lift_mean))
                        aimed = [k for k, j in enumerate(kept) if aims[mine[j]] is not None]
                        if aimed:
                            # main-v36: card rewards' odds go toward the critic's favourites.
                            table = np.zeros((len(aimed), logs.shape[1]), dtype=np.float32)
                            for k, row_at in enumerate(aimed):
                                aim = aims[mine[kept[row_at]]]
                                assert aim is not None
                                table[k, : len(aim)] = aim
                            spots = rows[torch.tensor(aimed, device=device)]
                            apart = entity_scores.score_terms(
                                logs[spots], torch.from_numpy(table).to(device)
                            )
                            score_mean = share(apart, None if piece_w is None else piece_w[spots])
                            limit_term = limit_term + settings.score_weight * score_mean
                            found_limits.append(("score", score_mean))
                        for name, value in found_limits:
                            part = value.detach()
                            terms[name] = part if name not in terms else terms[name] + part
                    policy_extra = 0.0 if limit_term is None else limit_term
                else:
                    policy_extra = 0.0
                if holding and proximal_all is not None:
                    fights = torch.tensor(
                        [not steps[here[i]].big_picture for i in positions.tolist()],
                        device=device,
                    )
                    drift = 0.5 * (joint - proximal_all[at]) ** 2
                    held = share(torch.where(fights, drift, torch.zeros_like(drift)))
                    policy_extra = policy_extra + settings.hold_fights * held
                    part = held.detach()
                    terms["hold"] = part if "hold" not in terms else terms["hold"] + part
                if critic is not None:
                    # The policy network's own terms, then the critic's on the same piece.
                    own: Tensor = policy_loss - entropy_term + policy_extra
                    own.backward()  # type: ignore[no-untyped-call]
                    if not train_critic:
                        joint_all[at] = joint.detach()
                        entropy_all[at] = entropy.detach()
                        for name, value in (("policy", policy_loss), ("entropy", entropy_mean)):
                            part = value.detach()
                            terms[name] = part if name not in terms else terms[name] + part
                        del joint, entropy, values, ratio, surrogate, own, entropy_term
                        del discard_part
                        continue
                    _, _, values = evaluate_planned(critic, planned, device)
                squared = (values[:, 0] - target_all[at]) ** 2
                if item.value_mask is not None:
                    squared = squared * item.value_mask.to(device)[at]
                value_loss = share(squared)
                aux = nn.functional.binary_cross_entropy_with_logits(
                    values[:, 1:], aux_target_all[at], reduction="none"
                )
                aux_loss = (aux * aux_mask_all[at]).sum() / aux_total
                value_terms = (
                    settings.value_coefficient * value_loss
                    + settings.auxiliary_coefficient * aux_loss
                )
                loss = (
                    value_terms
                    if critic is not None
                    else policy_loss + value_terms - entropy_term + policy_extra
                )
                loss.backward()
                joint_all[at] = joint.detach()
                entropy_all[at] = entropy.detach()
                for name, value in (
                    ("policy", policy_loss),
                    ("value", value_loss),
                    ("auxiliary", aux_loss),
                    ("entropy", entropy_mean),
                ):
                    part = value.detach()
                    terms[name] = part if name not in terms else terms[name] + part
                del joint, entropy, values, ratio, surrogate, aux, loss, entropy_term, discard_part
            reference = old_all if proximal_all is None else proximal_all
            joint = joint_all
            turn = next(turns, [])
            if turn:
                # main-v30: this minibatch's pairs, each weighed against one of its ordinary
                # choices outside fights.
                ordinary = max(1, len(item.levels.get(True) or ()))
                still = 0
                pair_total = torch.zeros((), device=device)
                for lo in range(0, len(turn), entity_direct.PAIRS_PER_PASS):
                    term, active = entity_direct.pair_loss(
                        model,
                        turn[lo : lo + entity_direct.PAIRS_PER_PASS],
                        settings,
                        device,
                        settings.run_share / ordinary,
                    )
                    term.backward()  # type: ignore[no-untyped-call]
                    pair_total = pair_total + term.detach()
                    still += active
                extra_losses["pair"].append(pair_total)
                pushing.append(still)
            norm = nn.utils.clip_grad_norm_(model.parameters(), settings.gradient_clip)
            if settings.direct_pairs or limits:
                gradient_norms.append(norm.detach())
                if not bool(torch.isfinite(norm)):
                    raise FloatingPointError(f"Update {updates + 1} has no finite gradient")
            optimizer.step()
            if critic is not None and critic_optimizer is not None and train_critic:
                nn.utils.clip_grad_norm_(critic.parameters(), settings.gradient_clip)
                critic_optimizer.step()
            ema_update(ema, model, settings.ema_decay)
            updates += 1
            if updates % settings.drain_every == 0:
                drain(device, device_seen)
            with torch.no_grad():
                moved = reference - joint
                if settings.ratio_cap is not None:
                    # One explored answer going from 1 in 10^40 to 1 in 100 would outweigh
                    # a thousand others in the mean that decides when to stop.
                    top = math.log(settings.ratio_cap)
                    moved = moved.clamp(-top, top)
                kls.append(moved.mean() if w is None else (moved * w).sum())
                for flag, mine in item.levels.items():
                    if mine:
                        split_kls[flag].append(moved[mine].mean())
                        level_entropy[flag].append(entropy_all[mine].mean())
            for name, value in terms.items():
                (extra_losses if name in extra_losses else totals)[name].append(value)
        kl_values = [float(x) for x in kls]
        kl = sum(kl_values) / max(1, len(kl_values))
        if two_level:
            for flag, name in ((True, "big_picture"), (False, "fight")):
                found = [float(x) for x in split_kls[flag]]
                level_kl[f"{name}_approximate_kl"] = sum(found) / len(found) if found else None
        if settings.kl_measure == "levels" and two_level:
            # main-v27: each level's plain mean KL against its own limit.
            fight_kl = level_kl.get("fight_approximate_kl")
            big_kl = level_kl.get("big_picture_approximate_kl")
            big_limit = (
                settings.target_kl
                if settings.big_picture_target_kl is None
                else settings.big_picture_target_kl
            )
            stop_kls.append([fight_kl, big_kl])
            if fight_kl is not None and fight_kl > settings.target_kl:
                stop = f"fight_kl_after_epoch_{epoch + 1}"
                break
            if big_kl is not None and big_kl > big_limit:
                stop = f"big_picture_kl_after_epoch_{epoch + 1}"
                break
        elif kl > settings.target_kl:
            stop = f"target_kl_after_epoch_{epoch + 1}"
            break
    model.eval()
    if critic is not None:
        critic.eval()
    direct: dict[str, Any] = {}
    if settings.direct_pairs or limits:
        norms = [float(x) for x in gradient_norms]
        direct = {
            "largest_gradient_norm": round(max(norms, default=0.0), 4),
            "mean_gradient_norm": round(sum(norms) / max(1, len(norms)), 4),
            **{
                f"mean_{name}_loss": round(sum(float(x) for x in found) / len(found), 6)
                for name, found in extra_losses.items()
                if found
            },
        }
        if menus is not None:
            direct["certainty_before"] = entity_direct.certainty_report(menus)
            direct["odds_before"] = odds
        if asked:
            direct["scores_before"] = asked
        if versus:
            ends: list[float] = []
            with torch.inference_mode():
                for lo in range(0, len(versus), entity_direct.PAIRS_PER_PASS):
                    rows_here = versus[lo : lo + entity_direct.PAIRS_PER_PASS]
                    ends.extend(entity_direct.margins(model, rows_here, device).tolist())
            direct["pairs"] = {
                **entity_direct.duel_report(versus, ends, gap_scale),
                "weight": settings.pair_weight,
                "still_pushing": sum(pushing[-len(batches) :]),
            }
    if two_level:
        for flag, name in ((True, "big_picture"), (False, "fight")):
            found = [float(x) for x in level_entropy[flag]]
            level_kl[f"{name}_mean_entropy"] = sum(found) / len(found) if found else None
    mean_losses = {}
    for name, values_of in totals.items():
        total = 0.0
        for x in values_of:
            total += float(x)
        mean_losses[f"mean_{name}_loss"] = total / max(1, updates)
    return {
        "steps": len(steps),
        **({"forced_steps_left_out": forced} if settings.skip_forced else {}),
        **({"sure_steps_left_out": sure} if settings.sure_share < 1.0 else {}),
        "factors": sum(len(s.factors) for s in steps),
        "updates": updates,
        "stop_reason": stop,
        "approximate_kl": kl,
        **(
            {"kl_measure": "levels", "level_kls_by_pass": stop_kls}
            if settings.kl_measure == "levels"
            else {}
        ),
        "advantage_mean": mean,
        "advantage_std": std,
        **({"credit": "two_level", **levels, **level_kl} if two_level else {}),
        **({"staleness": staleness} if settings.decoupled else {}),
        "value_check": checked,
        **({"value_scale": settings.value_scale} if settings.value_scale != 1.0 else {}),
        **({"branch": branch_stats} if branch_stats else {}),
        **({"direct": direct} if direct else {}),
        **({"critic": "separate" if train_critic else "own_phase"} if critic is not None else {}),
        **({"fight_entropy": settings.fight_entropy} if settings.fight_entropy is not None else {}),
        **mean_losses,
        "batch_wait_seconds": round(waited, 2),
        **{k: round(v, 3) for k, v in device_seen.items()},
    }


CRITIC_CHECKS_PER_EPOCH = 4  # main-v17: held-back checks per pass of the critic phase


def optimizer_copy(optimizer: torch.optim.Optimizer) -> dict[str, Any]:
    """The optimizer's state on the CPU, sharing no memory with the live one."""

    def held(value: Any) -> Any:
        if isinstance(value, Tensor):
            return value.detach().to("cpu", copy=True)
        if isinstance(value, dict):
            return {k: held(v) for k, v in value.items()}
        if isinstance(value, list):
            return [held(v) for v in value]
        return value

    copied: dict[str, Any] = held(optimizer.state_dict())
    return copied


def fit_critic(
    critic: EntityPolicy,
    optimizer: torch.optim.Optimizer,
    train: list[Prepared],
    holdout: list[Prepared],
    settings: Settings,
    device: torch.device,
    seed: int,
    piece_budget: int = PIECE_BUDGET,
) -> dict[str, Any]:
    """main-v17: the critic's own phase, after the policy's update.

    ``train`` holds this round's fight steps and choices outside fights from recent
    rounds (each with its target recorded when its round was prepared); ``holdout`` the
    choices outside fights of this round's held-back games, never trained on. Every
    minibatch holds the same mix of the two levels as the policy's (``run_share``), with
    the same value and side-prediction terms as before. The held-back error is checked
    before the first update and ``CRITIC_CHECKS_PER_EPOCH`` times per pass; training
    stops after ``critic_patience`` checks without a new best, or after
    ``critic_epochs`` passes, and the critic keeps its weights and its optimizer's state
    from its best check (before any update, if none improved)."""
    if not train or not holdout:
        return {"steps": len(train), "holdout_steps": len(holdout), "stop_reason": "no_data"}
    plain = replace(settings, decoupled=False, fight_entropy=None, discard_entropy=None)
    scale: dict[Any, tuple[float, float]] = {True: (0.0, 1.0), False: (0.0, 1.0)}
    value_of = value_function(critic, device)
    encoded = [s.factors[0][0].encoded() for s in holdout]
    target = np.array([s.target for s in holdout], dtype=float)

    def check() -> float:
        critic.eval()
        values = np.array(value_of(encoded), dtype=float)
        critic.train()
        return float(((target - values) ** 2).mean())

    def snapshot() -> tuple[dict[str, Tensor], dict[str, Any]]:
        # The optimizer's moments and step counts go with the weights they led to: going
        # back to the best weights with the rejected updates' momentum would push the next
        # round's first updates the same way again.
        weights = {k: v.detach().to("cpu", copy=True) for k, v in critic.state_dict().items()}
        return weights, optimizer_copy(optimizer)

    rng = random.Random(seed)
    big = [i for i, s in enumerate(train) if s.big_picture]
    rest = [i for i, s in enumerate(train) if not s.big_picture]
    before = check()
    checks: list[list[float]] = [[0, round(before, 6)]]
    best, best_at, best_state = before, 0, snapshot()
    since, updates, stop = 0, 0, "epoch_limit"
    losses: dict[str, list[float]] = {"value": [], "auxiliary": []}
    critic.train()
    device_seen: dict[str, float] = {}

    def make(batch: list[int]) -> Minibatch:
        return minibatch([train[i] for i in batch], plain, scale, True, piece_budget)

    done, passes = False, 0
    for epoch in range(max(1, settings.critic_epochs)):
        passes = epoch + 1
        rng.shuffle(big)
        rng.shuffle(rest)
        count = max(1, math.ceil(len(train) / settings.minibatch_steps))
        batches = [
            big[b * len(big) // count : (b + 1) * len(big) // count]
            + rest[b * len(rest) // count : (b + 1) * len(rest) // count]
            for b in range(count)
        ]
        every = max(1, math.ceil(count / CRITIC_CHECKS_PER_EPOCH))
        for k, item in enumerate(prefetched(make, batches), 1):
            w = None if item.weights is None else item.weights.to(device)
            n = len(item.chunk)
            target_all = item.target.to(device)
            side = critic.config.outputs - 1  # main-v21: its own side columns
            aux_target_all = item.auxiliary[:, :side].to(device)
            aux_mask_all = item.auxiliary_mask[:, :side].to(device)
            aux_total = aux_mask_all.sum().clamp(min=1)
            mask_all = None if item.value_mask is None else item.value_mask.to(device)
            if w is not None and mask_all is not None and not settings.human_value:
                # main-v20: rows without a value target (human examples) are left out of the
                # value term, and each level's value weights are scaled back to its share,
                # so the value learns from own games exactly as if they were not there.
                w = value_weights(w, mask_all, item.levels, device)
                mask_all = None
            optimizer.zero_grad(set_to_none=True)
            value_total = aux_value = 0.0
            for positions, planned in item.pieces:
                at = positions.to(device)
                piece_w = None if w is None else w[at]
                _, _, values = evaluate_planned(critic, planned, device)
                squared = (values[:, 0] - target_all[at]) ** 2
                if mask_all is not None:
                    squared = squared * mask_all[at]
                value_loss = squared.sum() / n if piece_w is None else (squared * piece_w).sum()
                aux = nn.functional.binary_cross_entropy_with_logits(
                    values[:, 1:], aux_target_all[at], reduction="none"
                )
                aux_loss = (aux * aux_mask_all[at]).sum() / aux_total
                loss = (
                    settings.value_coefficient * value_loss
                    + settings.auxiliary_coefficient * aux_loss
                )
                loss.backward()
                value_total += float(value_loss.detach())
                aux_value += float(aux_loss.detach())
                del values, squared, aux, loss
            nn.utils.clip_grad_norm_(critic.parameters(), settings.gradient_clip)
            optimizer.step()
            updates += 1
            losses["value"].append(value_total)
            losses["auxiliary"].append(aux_value)
            if updates % settings.drain_every == 0:
                drain(device, device_seen)
            if k % every == 0 or k == count:
                error = check()
                checks.append([updates, round(error, 6)])
                if error < best:
                    best, best_at, best_state, since = error, updates, snapshot(), 0
                else:
                    since += 1
                if since >= settings.critic_patience:
                    stop = f"patience_after_{updates}_updates"
                    done = True
                    break
        if done:
            break
    if best_at != updates:
        critic.load_state_dict(best_state[0])
        optimizer.load_state_dict(best_state[1])
    critic.eval()
    spread = float(target.var())
    return {
        "steps": len(train),
        "big_picture_steps": len(big),
        "fight_steps": len(rest),
        "holdout_steps": len(holdout),
        "updates": updates,
        "passes": passes,
        "stop_reason": stop,
        "checks": checks,
        "best_update": best_at,
        "holdout_mse_before": round(before, 6),
        "holdout_mse_best": round(best, 6),
        "holdout_r2_before": round(1 - before / spread, 4) if spread else None,
        "holdout_r2_best": round(1 - best / spread, 4) if spread else None,
        "mean_value_loss": round(statistics.fmean(losses["value"]), 6) if updates else None,
        "mean_auxiliary_loss": round(statistics.fmean(losses["auxiliary"]), 6) if updates else None,
        **{k: round(v, 3) for k, v in device_seen.items()},
    }


def value_weights(
    weights: Tensor, mask: Tensor, levels: dict[bool, list[int]], device: torch.device
) -> Tensor:
    """main-v20: per-step value weights with masked rows at 0 and each level's remaining
    weights scaled up to that level's total (its ``run_share``)."""
    out = weights * mask
    for members in levels.values():
        if not members:
            continue
        at = torch.tensor(members, device=device)
        kept = out[at].sum()
        if float(kept) > 0.0:
            out[at] = out[at] * (weights[at].sum() / kept)
    return out


def value_function(
    model: EntityPolicy, device: torch.device
) -> Callable[[list[Encoded]], list[float]]:
    def value_of(items: list[Encoded]) -> list[float]:
        out: list[float] = []
        with torch.inference_mode():
            for lo in range(0, len(items), 1024):
                _, values = forward_all(model, items[lo : lo + 1024], device)
                out.extend(values[:, 0].tolist())
        return out

    return value_of
