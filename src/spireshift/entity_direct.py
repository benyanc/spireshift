"""main-v30 (docs/entity-learning-v30.md): pairs that compare their two answers directly, and
limits on how certain, and how fast, choices outside fights become.

**Direct pairs.** Until main-v29 a pair taught through the policy gradient: its two results
were multiplied by the answers' own probabilities, so a pair at a menu the player was sure
of taught almost nothing, and each pair type was then divided by its own size to give every
type an equal share. In main-v29's round 43 two types were magnified about 100 million
times; when one of those answers became likely the loss exploded (5.7 million in round 34).
Here a pair acts on one number: how much more likely its first answer is than its second
(the margin, ``log p(a) - log p(b)``). It pushes the margin toward the answer that did
better, in proportion to the results' gap. The gap is measured on one scale for all pairs
and cut at ``pair_gap_clip`` of it, so a pair's push has a fixed largest size, whatever the
player's certainty. A pair stops pushing once its better answer is ``PAIR_ODDS`` times as
likely as the other, or once the margin has moved by ``move_limit`` in this round's update.

**Certainty.** At a menu outside fights, once the likeliest answer passes
``certainty_cap`` the update pushes it back with a constant strength. The probability it
gives up goes to the other answers in proportion to what they already have, so a bad answer
gains less than a good one. Entropy cannot do this: its pull vanishes as an answer becomes
certain. Test games play the likeliest answer, so this changes only what training tries.

**Movement.** At a menu outside fights, an answer whose probability has changed by more than
a factor ``exp(move_limit)`` since the round's update began is pushed back. Probabilities
under ``MOVE_FLOOR`` count as ``MOVE_FLOOR``: an answer the player had all but given up can
come back to a few percent in one round, and no further.

**Odds floor (main-v34, docs/entity-learning-v34.md).** Since main-v32 an answer tried in a
training game counts in full however unlikely the player itself was to give it. So a bad
result kept pushing its odds down at full strength, where the ordinary push fades with the
odds, and the movement rule sees nothing under ``MOVE_FLOOR``: in main-v33 the least likely
card fell from 1 in 10^4 to 1 in 10^69, from where no good result brings it back. An answer
under ``odds_floor`` is no longer pushed down in full, and is lifted toward the floor with a
constant strength (``lift_weight``), however far below it is.

A potion's Discard is left out of the certainty rule, as in the entropy (main-v12): being
sure not to discard is not a habit to undo. It is left out of the odds floor too."""

from __future__ import annotations

import math
import random
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from torch import Tensor

if TYPE_CHECKING:
    from spireshift.entity_model import EntityPolicy
    from spireshift.entity_ppo import Prepared, Settings

PAIR_ODDS = 19.0  # a pair stops pushing at 95% against 5%
MOVE_FLOOR = 0.01
SCALE_FLOOR = 0.05  # the smallest result gap that may count as one unit
PAIRS_PER_PASS = 32
NEAR_CERTAIN = (0.99, 0.9999)  # reported


def bounded_ratio(change: Tensor, cap: float | None) -> Tensor:
    """exp(change), an answer's probability over its probability at the update's start.

    Past ``cap`` times it grows with the change itself, not its exponential, so its push on
    the answer stays the one it had at ``cap``. main-v29's ratio had no such end: an answer it
    had given up (1 in 10^40) that became likely again overflowed (main-v30's first trial),
    and before that taught thousands of times harder than any other."""
    if cap is None:
        return torch.exp(change)
    top = math.log(cap)
    return torch.exp(change.clamp(max=top)) + cap * (change - top).clamp(min=0.0)


@dataclass
class Duel:
    """One pair: the same menu's two answers and their results' gap (first minus second)."""

    first: Prepared
    second: Prepared
    push: float  # signed: the gap over the common scale, cut at ``pair_gap_clip``
    weight: float  # against an ordinary choice outside fights
    kind: str
    start: float = 0.0  # the margin when the update began


def duels(steps: Sequence[Prepared], settings: Settings) -> tuple[list[Duel], float]:
    """The round's pairs and the common scale of their gaps (their root mean square)."""
    paired = [s for s in steps if s.branch]
    if any(s.versus is None for s in paired):
        raise ValueError("A direct pair needs both of its answers")
    if not paired:
        return [], SCALE_FLOOR
    gaps = np.array([s.gap for s in paired], dtype=float)
    if not np.isfinite(gaps).all():
        raise ValueError("A pair's result is not a number")
    scale = max(SCALE_FLOOR, float(np.sqrt((gaps**2).mean())))
    cut = settings.pair_gap_clip
    out = []
    for step in paired:
        assert step.versus is not None
        push = min(cut, max(-cut, step.gap / scale))
        out.append(
            Duel(step, step.versus, push, settings.pair_weight / step.replays, step.pair_type)
        )
    return out, scale


def margins(model: EntityPolicy, rows: Sequence[Duel], device: torch.device) -> Tensor:
    """Each pair's margin: its first answer's log-probability minus its second's."""
    from spireshift.entity_ppo import evaluate

    joint, _, _ = evaluate(model, [s for d in rows for s in (d.first, d.second)], device)
    return joint[0::2] - joint[1::2]


def note_starts(model: EntityPolicy, rows: Sequence[Duel], device: torch.device) -> None:
    """Record every pair's margin under the weights the update starts from."""
    with torch.inference_mode():
        for lo in range(0, len(rows), PAIRS_PER_PASS):
            chunk = rows[lo : lo + PAIRS_PER_PASS]
            for row, value in zip(chunk, margins(model, chunk, device).tolist(), strict=True):
                row.start = value


def pair_terms(margin: Tensor, start: Tensor, push: Tensor, move_limit: float) -> Tensor:
    """Each pair's loss before its weight. Its slope in the margin is ``-push`` while the
    pair still pushes and 0 once it has stopped."""
    way = torch.sign(push)
    most = math.log(PAIR_ODDS)
    # From a margin the player had all but fixed, the first step back starts at the floor.
    origin = torch.maximum(way * start, torch.full_like(start, math.log(MOVE_FLOOR)))
    limit = torch.clamp(origin + move_limit, max=most)
    gained = way * margin
    # Only the slope matters: the value is measured from the limit, so it is 0 there.
    return push.abs() * torch.relu(limit - gained)


def pair_loss(
    model: EntityPolicy,
    rows: Sequence[Duel],
    settings: Settings,
    device: torch.device,
    share: float,
) -> tuple[Tensor, int]:
    """This minibatch's pairs' loss, each counting ``weight * share`` (``share``: one
    ordinary choice's part of the minibatch), and how many still push."""
    margin = margins(model, rows, device)
    start = torch.tensor([d.start for d in rows], device=device)
    push = torch.tensor([d.push for d in rows], device=device)
    weight = torch.tensor([d.weight for d in rows], device=device)
    terms = pair_terms(margin, start, push, settings.move_limit)
    return (terms * weight).sum() * share, int((terms > 0).sum())


def menu_terms(
    logs: Tensor, start: Tensor, offered: Tensor, counted: Tensor, settings: Settings
) -> tuple[Tensor, Tensor]:
    """Per menu: how far its likeliest answer is past ``certainty_cap`` (in log-odds), and
    how far its answers moved past ``move_limit``, summed.

    ``logs`` and ``start`` are the menu's log-probabilities now and when the update began,
    ``offered`` its real answers (the rest is padding), ``counted`` those the certainty rule
    reads (all but the Discards)."""
    low = torch.finfo(logs.dtype).min
    held = logs.masked_fill(~counted, low)
    top, at = held.max(-1)
    others = counted.clone().scatter_(1, at.unsqueeze(1), False)
    some = others.any(-1)
    # A menu without a second answer has nothing to be uncertain about.
    safe = torch.where(others, logs, torch.full_like(logs, low))
    rest = torch.logsumexp(safe, -1)
    cap = math.log(settings.certainty_cap / (1.0 - settings.certainty_cap))
    certain = torch.where(some, torch.relu(top - rest - cap), torch.zeros_like(top))
    floor = math.log(MOVE_FLOOR)
    now = torch.where(offered, logs, torch.full_like(logs, floor)).clamp(min=floor)
    then = torch.where(offered, start, torch.full_like(start, floor)).clamp(min=floor)
    moved = torch.relu((now - then).abs() - settings.move_limit).sum(-1)
    return certain, moved


def lift_terms(logs: Tensor, counted: Tensor, floor: float) -> Tensor:
    """Per menu: how far (in log-probability) its answers are under ``floor``, summed. Each
    answer under it is lifted with the same strength, whatever its distance."""
    line = math.log(floor)
    return torch.relu(line - torch.where(counted, logs, torch.full_like(logs, line))).sum(-1)


def least_counted(least: Tensor, advantage: Tensor, joint: Tensor, floor: float) -> Tensor:
    """What each step counts for at least (main-v32's ``tried_weight``): nothing for a bad
    result of an answer already under ``floor``, whose ordinary push down is next to none."""
    under = joint.detach() < math.log(floor)
    return torch.where(under & (advantage < 0), torch.zeros_like(least), least)


def limited(step: Prepared) -> bool:
    """Whether the certainty and movement rules read a step: an ordinary choice outside
    fights, answered in one menu."""
    return step.big_picture and not step.branch and not step.in_fight and len(step.factors) == 1


def padded_rows(
    rows: Sequence[np.ndarray], discards: Sequence[tuple[int, ...]], width: int
) -> tuple[Tensor, Tensor, Tensor]:
    """Menus' starting log-probabilities padded to ``width``, with their masks (every
    offered answer; those that are not a Discard)."""
    start = np.zeros((len(rows), width), dtype=np.float32)
    offered = np.zeros((len(rows), width), dtype=bool)
    for i, row in enumerate(rows):
        n = min(width, len(row))
        real = np.isfinite(row[:n])
        start[i, :n] = np.where(real, row[:n], 0.0)
        offered[i, :n] = real
    counted = offered.copy()
    for i, gone in enumerate(discards):
        for j in gone:
            counted[i, j] = False
    return torch.from_numpy(start), torch.from_numpy(offered), torch.from_numpy(counted)


def split(rows: Sequence[Duel], count: int, rng: random.Random) -> list[list[Duel]]:
    """The pairs shuffled and spread evenly over ``count`` minibatches."""
    order = list(rows)
    rng.shuffle(order)
    return [order[b * len(order) // count : (b + 1) * len(order) // count] for b in range(count)]


def certainty_report(rows: Sequence[np.ndarray | None]) -> dict[str, Any]:
    """How sure the player was of its answers outside fights when the update began."""
    tops = np.array([float(np.exp(np.max(r))) for r in rows if r is not None and len(r) > 1])
    if not len(tops):
        return {"menus": 0}
    return {
        "menus": len(tops),
        **{f"above_{100 * p:g}%": round(float((tops > p).mean()), 4) for p in NEAR_CERTAIN},
    }


def odds_report(rows: Sequence[np.ndarray | None], discards: Sequence[tuple[int, ...]]) -> Any:
    """How unlikely the least likely answer outside fights was when the update began: the
    median over menus as a power of ten, and the share of menus with one under 1 in a
    million. Potion Discards are left out."""
    least = []
    for row, gone in zip(rows, discards, strict=True):
        if row is not None and len(kept := np.delete(row, [i for i in gone if i < len(row)])) > 1:
            least.append(float(kept.min()) / math.log(10))
    if not least:
        return {"menus": 0}
    return {
        "menus": len(least),
        "least_likely_power_of_ten": round(float(np.median(least)), 2),
        "under_1_in_a_million": round(float((np.array(least) < -6).mean()), 4),
    }


COLLAPSED = 0.1  # the share of menus with an answer under 1 in a million


def collapsed(odds: dict[str, Any]) -> bool:
    """Whether many menus outside fights hold an answer the player has all but ruled out."""
    return bool(odds.get("under_1_in_a_million", 0.0) > COLLAPSED)


def duel_report(rows: Sequence[Duel], ends: Sequence[float], scale: float) -> dict[str, Any]:
    """What the pairs did: how many of each kind, and how far their margins went toward the
    answer that did better.

    The gains are of the pairs with something to teach: not a tie, and the better answer not
    yet ``PAIR_ODDS`` times as likely. They are measured from ``MOVE_FLOOR``, like the push."""
    if not rows:
        return {"pairs": 0}
    floor, most = math.log(MOVE_FLOOR), math.log(PAIR_ODDS)
    told = [d for d in rows if d.push]
    gains: list[tuple[float, float]] = []
    agreed = after = 0
    for d, end in zip(rows, ends, strict=True):
        if not d.push:
            continue
        way = math.copysign(1.0, d.push)
        agreed += way * d.start > 0
        after += way * end > 0
        if way * d.start < most:
            gains.append((abs(d.push), max(way * end, floor) - max(way * d.start, floor)))
    pushes = np.array([p for p, _ in gains])
    moves = np.array([g for _, g in gains])
    strong = moves[pushes >= 0.5] if len(moves) else moves
    return {
        "pairs": len(rows),
        "by_type": dict(sorted(Counter(d.kind or "untyped" for d in rows).items())),
        "gap_scale": round(scale, 4),
        "largest_push": round(max(abs(d.push) for d in rows), 3),
        "ties": len(rows) - len(told),
        "teaching": len(gains),
        "mean_gain": round(float((pushes * moves).sum() / pushes.sum()), 4) if gains else 0.0,
        "moved_toward_better": round(float((moves > 0).mean()), 4) if gains else 0.0,
        "strong": len(strong),
        "strong_moved_toward_better": round(float((strong > 0).mean()), 4) if len(strong) else 0.0,
        "favourite_was_better": round(agreed / max(1, len(told)), 4),
        "favourite_is_better_after": round(after / max(1, len(told)), 4),
    }
