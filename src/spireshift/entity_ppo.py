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
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from spireshift.entity_encoder import Encoded, Packed, encode, pack_encoded
from spireshift.entity_model import (
    LENGTH_STEP,
    PASS_BUDGET,
    VALUE_HEADS,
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


def reward_id(settings: Settings) -> str:
    return REWARD_ID if settings.hp_reward == "potential" else "entity-progress-reward-v2"


@dataclass
class Prepared:
    factors: list[tuple[Packed, int]]  # compact; unpacked per minibatch
    old_log_probability: float
    behavior_value: float
    advantage: float = 0.0
    target: float = 0.0
    big_picture: bool = False  # not inside a fight (map, rest site, rewards, events, shop)
    auxiliary: list[float] = field(default_factory=lambda: [0.0] * (len(VALUE_HEADS) - 1))
    auxiliary_mask: list[float] = field(default_factory=lambda: [0.0] * (len(VALUE_HEADS) - 1))
    proximal_log_probability: float | None = None  # decoupled: under the weights at fit start
    branch: bool = False  # a paired branch decision (credited by its pair, not the judge)
    weight: float = 1.0  # loss weight relative to an ordinary step of its level
    value_mask: float = 1.0  # 0: no value target (branch decisions)
    discard: tuple[int, ...] = ()  # potion Discard answers in the first menu (main-v12)
    potion: bool = False  # a potion pair's decision (credited against the critic)
    removal: bool = False  # a removal pair's decision (main-v13; against the critic)
    replays: int = 1  # pairs played from this decision's start (they share its weight)
    in_fight: bool = False  # a branch decision made inside a fight (fight entropy)


# Every this-many shipped encodings, the learner re-encodes the recorded menu and
# requires an identical result (the workers' encodings are otherwise used as sent).
ENCODING_CHECK_EVERY = 64

# Every this-many updates the learner waits for the Mac GPU and, when the GPU
# allocator's cache has grown past GPU_CACHE_LIMIT GiB, gives the cached free buffers
# back. Minibatches are padded to different shapes, so the cache keeps buffers of many
# sizes: main-v6's GPU memory reached 10.3 GB during learning while tensors in use
# stayed far smaller, and the learner peaked at 18-21 GB on a 24 GB Mac. Neither the
# wait nor the release changes any arithmetic: the same operations run in the same order.
DRAIN_EVERY = 8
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


def episode_rewards(
    episode: dict[str, Any], next_facts: dict[str, Any] | None, hp_reward: str = "potential"
) -> list[float]:
    """Declared per-decision rewards; ``next_facts`` describes the state after the last step.

    With ``hp_reward="fight_end"`` HP counts only when a fight ends (HP kept from the
    fight's start, or all of it lost on a death in the fight), so healing outside a
    fight is never paid at once; its worth must come through the learned value.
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
    return rewards


def auxiliary_targets(episode: dict[str, Any], next_facts: dict[str, Any] | None) -> list[Any]:
    """Per step: ([fight_win, fight_hp, run_floor, run_win], mask) from public outcomes."""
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
    for i in range(len(steps)):
        fight = segment_result.get(i)
        targets = [0.0, 0.0, floor if full else 0.0, 1.0 if status == "victory" else 0.0]
        mask = [0.0, 0.0, 1.0 if full else 0.0, 1.0 if full else 0.0]
        if fight is not None:
            targets[0], targets[1] = fight
            mask[0] = mask[1] = 1.0
        out.append((targets, mask))
    return out


def two_level_advantages(
    rewards: Sequence[float],
    values: Sequence[float],
    last: float,
    fighting: Sequence[bool],
    settings: Settings,
) -> list[float]:
    """Advantages from separate fight chains and one big-picture chain.

    ``values[t]`` is the behavior value of step t and ``last`` the value after the
    final step (0 after a death or a victory). A fight's chain ends at the value
    of the first state after the fight, so card plays are judged by how the fight
    ended. A big-picture step's transition runs to the next big-picture step: the
    rewards of everything in between (a whole fight) add up, then one discount
    and one lambda apply, however many card plays the fight took.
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
    running = 0.0
    for k in reversed(range(len(big))):
        t = big[k]
        end = big[k + 1] if k + 1 < len(big) else n
        after = values[end] if end < n else last
        delta = math.fsum(rewards[t:end]) + settings.gamma * after - values[t]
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
) -> list[Prepared]:
    """Take each recorded menu's exact encoding, then compute GAE advantages and returns.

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
    prepared.extend(branch_credit(branches, bootstrap, settings, report, marked))
    for steps, episode, next_facts, index in per_episode:
        rewards = episode_rewards(episode, next_facts, settings.hp_reward)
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
    whole: dict[str, dict[int, float]] = {}
    unweighted = 0
    for steps, episode, next_facts, index in branches:
        weight = episode["branch"].get("weight")
        if not weight or len(episode["steps"][0]["factors"]) != 1:
            unweighted += 1  # only single-menu answers drawn as a pair are credited
            continue
        rewards = episode_rewards(episode, next_facts, settings.hp_reward)
        last = bootstrap.get(index, 0.0) if episode["status"] in BOOTSTRAPPED else 0.0
        result = settings.value_scale * math.fsum(rewards) + last
        mark = episode.get("checkpoint")
        if episode["branch"].get("score") == "elite_boss" and episode["status"] != "horizon":
            # Played on to the game's end: keep the whole result for the check.
            whole.setdefault(episode["branch"]["pair"], {})[episode["branch"]["side"]] = result
        if (
            episode["branch"].get("score") == "elite_boss"
            and mark
            and episode["status"] != "horizon"
        ):
            # Played on past its scoring menu: score it there.
            k = int(mark["decisions"])
            if not 1 <= k <= len(episode["steps"]) or marked is None or index not in marked:
                raise ValueError("A branch's scoring menu is not in its recorded game")
            upto = {**episode, "steps": episode["steps"][:k], "status": "horizon"}
            facts = {**public_facts(unpack(mark["public"])), "in_fight": False}
            early = episode_rewards(upto, facts, settings.hp_reward)
            result = settings.value_scale * math.fsum(early) + marked[index]
        answer = tuple(int(action) for _, action in episode["steps"][0]["factors"])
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
    gaps: list[float] = []
    checks: list[tuple[float, float]] = []
    for key, pair in sides.items():
        if sorted(pair) != [0, 1]:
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
            a.advantage, b.advantage = wa * (ra - baseline), (1 - wa) * (rb - baseline)
            a.potion = b.potion = bool(potion)
            a.removal = b.removal = group == "remove"
            a.in_fight = b.in_fight = bool(ea["steps"][0]["facts"].get("in_fight"))
        else:
            # Unbiased credit for two answers drawn without replacement (``pair_weight``).
            a.advantage, b.advantage = wa * (ra - rb), wa * (rb - ra)
        gaps.append(abs(ra - rb))
        menu = ea["branch"].get("menu")
        row = by_menu.setdefault(str(menu), {"compared": 0, "gaps": []})
        row["compared"] += 1
        row["gaps"].append(abs(ra - rb))
        better, worse = (ea, eb) if ra >= rb else (eb, ea)
        detail.append(
            {
                "menu": menu,
                "better": answer_label(better),
                "worse": answer_label(worse),
                "gap": round(abs(ra - rb), 4),
            }
        )
        for step in (a, b):
            step.branch = step.big_picture = True
            step.target = step.behavior_value
            step.value_mask = 0.0
            step.auxiliary_mask = [0.0] * (len(VALUE_HEADS) - 1)
        out.extend((a, b))
    if report is not None:
        report.update(
            pairs=len(sides),
            compared=len(gaps),
            same_answer=same,
            missing_side=unpaired,
            not_paired_draws=unweighted,
            weight_mismatch=mismatched,
            mean_result_gap=round(statistics.fmean(gaps), 5) if gaps else None,
            **({"score_check": score_check(checks)} if checks else {}),
            by_menu={
                k: {
                    "compared": v["compared"],
                    "mean_result_gap": round(statistics.fmean(v["gaps"]), 5),
                }
                for k, v in sorted(by_menu.items())
            },
            compared_pairs=detail,
        )
    return out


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
    """``evaluate_planned`` plus each step's Discard part of its first menu's entropy.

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
    return joint, spread, values[planned.first.to(device)], discard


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


def pair_scale(step: Prepared) -> str:
    """The scale group of a paired branch step: potion, removal or an ordinary pair."""
    return "potion" if step.potion else "removal" if step.removal else "branch"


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
        torch.tensor([s.auxiliary for s in chunk]),
        torch.tensor([s.auxiliary_mask for s in chunk]),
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
    )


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


PROXIMAL_CHUNK = 256


def proximal_log_probabilities(
    model: EntityPolicy, steps: list[Prepared], settings: Settings, device: torch.device
) -> None:
    """Record each step's answer probability under the weights at the start of this update."""
    model.eval()
    with torch.inference_mode():
        # Read in chunks of at most PROXIMAL_CHUNK steps, whatever the minibatch size.
        for lo in range(0, len(steps), PROXIMAL_CHUNK):
            chunk = steps[lo : lo + PROXIMAL_CHUNK]
            joint, _, _ = evaluate(model, chunk, device)
            for step, value in zip(chunk, joint.tolist(), strict=True):
                step.proximal_log_probability = value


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
) -> dict[str, Any]:
    """PPO epochs over one round of steps; stop early if the policy moves too far.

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
        for key in ("branch", "potion", "removal"):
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
            s.weight = (grouped if s.potion or s.removal else multiplier) / s.replays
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
            "share_of_big_picture_loss": round(total / (total + ordinary), 4),
            "potion_share_of_big_picture_loss": round(
                math.fsum(s.weight for s in paired if s.potion) / (total + ordinary), 4
            ),
            "removal_share_of_big_picture_loss": round(
                math.fsum(s.weight for s in paired if s.removal) / (total + ordinary), 4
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
    rng = random.Random(seed)
    order = list(range(len(steps)))
    big = [i for i, s in enumerate(steps) if s.big_picture]
    rest = [i for i, s in enumerate(steps) if not s.big_picture]
    staleness: dict[str, Any] = {}
    if settings.decoupled:
        proximal_log_probabilities(model, steps, settings, device)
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
    if critic is not None:
        critic.train()
    updates, stop = 0, "epoch_limit"
    totals: dict[str, list[Tensor]] = {"policy": [], "value": [], "auxiliary": [], "entropy": []}
    kl = 0.0
    level_kl: dict[str, float | None] = {}
    # Mean answer entropy per level over every update (reports only).
    level_entropy: dict[bool, list[Tensor]] = {True: [], False: []}
    waited = 0.0
    device_seen: dict[str, float] = {}

    def make(batch: list[int]) -> Minibatch:
        return minibatch([steps[i] for i in batch], settings, scale, two_level, piece_budget)

    for epoch in range(settings.epochs):
        if two_level:
            # Same mix of the two levels in every minibatch.
            rng.shuffle(big)
            rng.shuffle(rest)
            count = max(1, math.ceil(len(steps) / settings.minibatch_steps))
            batches = [
                big[b * len(big) // count : (b + 1) * len(big) // count]
                + rest[b * len(rest) // count : (b + 1) * len(rest) // count]
                for b in range(count)
            ]
        else:
            rng.shuffle(order)
            batches = [
                order[lo : lo + settings.minibatch_steps]
                for lo in range(0, len(order), settings.minibatch_steps)
            ]
        # Read back once per epoch, in update order, so the arithmetic matches a per-update read.
        kls: list[Tensor] = []
        split_kls: dict[bool, list[Tensor]] = {True: [], False: []}
        source = prefetched(make, batches)
        while True:
            t = time.monotonic()
            item = next(source, None)
            waited += time.monotonic() - t
            if item is None:
                break
            w = None if item.weights is None else item.weights.to(device)
            count = len(item.chunk)
            old_all = item.old.to(device)
            adv_all = item.advantage.to(device)
            proximal_all = None if item.proximal is None else item.proximal.to(device)
            target_all = item.target.to(device)
            aux_target_all = item.auxiliary.to(device)
            aux_mask_all = item.auxiliary_mask.to(device)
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
            joint_all = torch.zeros(count, device=device)
            entropy_all = torch.zeros(count, device=device)
            terms: dict[str, Tensor] = {}
            for positions, planned in item.pieces:
                at = positions.to(device)
                piece_w = None if w is None else w[at]

                def share(x: Tensor, piece_w: Tensor | None = piece_w, n: int = count) -> Tensor:
                    """This piece's part of a whole-minibatch average."""
                    return x.sum() / n if piece_w is None else (x * piece_w).sum()

                joint, entropy, values, discard_part = evaluate_split(model, planned, device)
                if (updates + 1) % DRAIN_EVERY == 0:
                    note_forward(device, device_seen)
                old, adv = old_all[at], adv_all[at]
                if proximal_all is None:
                    ratio = torch.exp(joint - old)
                    surrogate = torch.min(
                        ratio * adv, ratio.clamp(1 - settings.clip, 1 + settings.clip) * adv
                    )
                else:
                    ratio = torch.exp(joint - proximal_all[at])
                    behavior = torch.exp(proximal_all[at] - old).clamp(
                        max=settings.stale_weight_cap
                    )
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
                if critic is not None:
                    # The policy network's own terms, then the critic's on the same piece.
                    own: Tensor = policy_loss - entropy_term
                    own.backward()  # type: ignore[no-untyped-call]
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
                    value_terms if critic is not None else policy_loss + value_terms - entropy_term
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
            nn.utils.clip_grad_norm_(model.parameters(), settings.gradient_clip)
            optimizer.step()
            if critic is not None and critic_optimizer is not None:
                nn.utils.clip_grad_norm_(critic.parameters(), settings.gradient_clip)
                critic_optimizer.step()
            ema_update(ema, model, settings.ema_decay)
            updates += 1
            if updates % DRAIN_EVERY == 0:
                drain(device, device_seen)
            with torch.no_grad():
                moved = reference - joint
                kls.append(moved.mean() if w is None else (moved * w).sum())
                for flag, mine in item.levels.items():
                    if mine:
                        split_kls[flag].append(moved[mine].mean())
                        level_entropy[flag].append(entropy_all[mine].mean())
            for name, value in terms.items():
                totals[name].append(value)
        kl_values = [float(x) for x in kls]
        kl = sum(kl_values) / max(1, len(kl_values))
        if two_level:
            for flag, name in ((True, "big_picture"), (False, "fight")):
                found = [float(x) for x in split_kls[flag]]
                level_kl[f"{name}_approximate_kl"] = sum(found) / len(found) if found else None
        if kl > settings.target_kl:
            stop = f"target_kl_after_epoch_{epoch + 1}"
            break
    model.eval()
    if critic is not None:
        critic.eval()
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
        "factors": sum(len(s.factors) for s in steps),
        "updates": updates,
        "stop_reason": stop,
        "approximate_kl": kl,
        "advantage_mean": mean,
        "advantage_std": std,
        **({"credit": "two_level", **levels, **level_kl} if two_level else {}),
        **({"staleness": staleness} if settings.decoupled else {}),
        "value_check": checked,
        **({"value_scale": settings.value_scale} if settings.value_scale != 1.0 else {}),
        **({"branch": branch_stats} if branch_stats else {}),
        **({"critic": "separate"} if critic is not None else {}),
        **({"fight_entropy": settings.fight_entropy} if settings.fight_entropy is not None else {}),
        **mean_losses,
        "batch_wait_seconds": round(waited, 2),
        **{k: round(v, 3) for k, v in device_seen.items()},
    }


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
