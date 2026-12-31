"""main-v37 (docs/entity-learning-v37.md): the same card offer taught behind several decks.

main-v36 pulled each card reward's odds toward the critic's forecasts, behind the deck the
game happened to have. The player learned what cards are worth on average and nothing about
the deck: with another deck behind the same offer the forecast changed its favourite in a
quarter of the cases and the player in one of sixty. Showing other decks was not enough
either. What taught it on saved games was the difference itself: how much better or worse
each answer becomes when only the deck changes.

A lesson is one offer behind its own deck and behind decks of other games of the round at
about the same floor, with the forecast of every answer for each deck. The forecasts are the
average of the critic's and of older critics kept with the run (``judges``), whose separate
errors partly cancel. A step of its own after the round's update (``fit_lessons``) then asks
for two things (``lesson_terms``), while other choices are held where they are: behind every
deck, odds in proportion to e to the power forecast / temperature, which also stops the
player from growing surer than the forecasts are; and between two decks behind one offer,
the change in the odds that the change in the forecasts asks for.

Training only: no forecast is read while a game is played, and the player answers alone."""

from __future__ import annotations

import copy
import random
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from torch import Tensor

from spireshift.entity_model import EntityPolicy, ModelConfig, forward_all
from spireshift.entity_scores import (
    CHUNK,
    NEW_SLOT,
    SKIP,
    learn_cards,
    offers,
    rewards_of,
    score_terms,
    shown_deck,
    variants,
)
from spireshift.entity_themes import TAKE

if TYPE_CHECKING:
    from spireshift.entity_encoder import Encoded
    from spireshift.entity_ppo import Prepared, Settings

JUDGES = "deck-judges.pt"  # the older critics, kept in the run's own folder
CANDIDATES = 80  # rewards drawn at random, of which the nearest floors lend their decks
CHANGE = 8.0  # the most one answer's change between decks may ask for (in log-probability)
LESSONS_PER_UPDATE = 16
ANCHORS = 4000  # other choices of the round that may be drawn to be held
ANCHORS_PER_UPDATE = 64
ANCHORS_PER_KIND = 1000  # main-v38: choices of every kind, a fifth of them only measured
WARM_UP = 16  # updates over which the learning rate rises: a new Adam's first steps are rough


@dataclass(frozen=True)
class Lesson:
    menus: tuple[Encoded, ...]  # the offer behind each deck, its own first
    answers: tuple[int, ...]  # the menu's Take and Skip answers
    forecasts: np.ndarray  # [deck, answer], averaged over the judges


@dataclass(frozen=True)
class Reward:
    game: int
    act: int
    floor: float
    blob: bytes  # the reward's own menu
    action: int
    screen: bytes  # the next map screen


def found_rewards(games: Sequence[dict[str, Any]], last_act: int) -> list[Reward]:
    out = []
    for n, game in enumerate(games):
        for t, u in rewards_of(game, last_act):
            facts = game["steps"][t]["facts"]
            blob, action = game["steps"][t]["factors"][0]
            floor = facts.get("floor")
            out.append(
                Reward(
                    n,
                    int(facts["act"]),
                    float(t if floor is None else floor),
                    blob,
                    int(action),
                    game["steps"][u]["factors"][0][0],
                )
            )
    return out


def with_deck(public: dict[str, Any], deck: dict[str, Any]) -> dict[str, Any]:
    """The same screen with another deck behind it; the recorded one stays as it was."""
    screen = copy.copy(public)
    screen["context"] = {
        **public["context"],
        "reads": [
            {**r, "content": deck} if r["kind"] == "run_deck" else r
            for r in public["context"]["reads"]
        ],
    }
    return screen


def after_each(
    public: dict[str, Any],
    deck: dict[str, Any],
    labels: Sequence[str],
    answers: Sequence[int],
    library: dict[str, Any],
) -> list[dict[str, Any]]:
    """The map screen with ``deck`` as it would be after each of these answers."""
    out = []
    for i in answers:
        held = list(deck["cards"])
        if labels[i] != SKIP:
            held.append({**library[labels[i][len(TAKE) :]], "entity_id": {"public_slot": NEW_SLOT}})
        out.append(with_deck(public, {**deck, "cards": held, "card_count": len(held)}))
    return out


def partners(own: Reward, pool: Sequence[Reward], count: int, rng: random.Random) -> list[Reward]:
    """Rewards of other games in the same act, at the nearest floors of a random draw."""
    drawn = rng.sample(pool, min(CANDIDATES, len(pool)))
    near = [r for r in drawn if r.game != own.game and r.act == own.act]
    return sorted(near, key=lambda r: abs(r.floor - own.floor))[:count]


def make_lessons(
    games: Sequence[dict[str, Any]],
    judges: Sequence[Callable[[list[Encoded]], list[float]]],
    encoder: Callable[[dict[str, Any]], Encoded],
    library: dict[str, Any],
    settings: Settings,
    seed: str,
) -> tuple[list[Lesson], dict[str, Any]]:
    """This round's lessons, at most ``settings.deck_offers``, and a report for the record."""
    from spireshift.entity_policy import unpack

    rng = random.Random(seed)
    pool = found_rewards([g for g in games if g.get("kind") == "run"], settings.deck_last_act)
    chosen = rng.sample(pool, min(settings.deck_offers, len(pool)))
    # The texts of the offered cards come from this round's own decks.
    for reward in chosen:
        deck = shown_deck(unpack(reward.screen))
        if deck is not None:
            learn_cards(library, deck)
    lessons: list[Lesson] = []
    waiting: list[tuple[tuple[Encoded, ...], tuple[int, ...]]] = []
    screens: list[Encoded] = []
    changes: list[np.ndarray] = []  # [judge, change of an answer between two decks]

    def read() -> None:
        found = np.array([judge(screens) for judge in judges], dtype=float)
        at = 0
        for menus, answers in waiting:
            size = len(menus) * len(answers)
            each = found[:, at : at + size].reshape(len(judges), len(menus), len(answers))
            lessons.append(Lesson(menus, answers, each.mean(0).astype(np.float32)))
            each = each - each.mean(2, keepdims=True)
            changes.append((each[:, 1:] - each[:, :1]).reshape(len(judges), -1))
            at += size
        waiting.clear()
        screens.clear()

    left_out = 0
    for reward in chosen:
        labels, menu, screen = offers(reward.blob), unpack(reward.blob), unpack(reward.screen)
        own = variants(screen, labels, reward.action, library)
        others = [
            deck
            for r in partners(reward, pool, settings.deck_others, rng)
            if (deck := shown_deck(unpack(r.blob))) is not None
        ]
        if own is None or shown_deck(menu) is None or not others:
            left_out += 1
            continue
        answers = tuple(i for i, _ in own)
        menus = [encoder(menu)]
        screens.extend(encoder(x) for _, x in own)
        for deck in others:
            menus.append(encoder(with_deck(menu, deck)))
            screens.extend(encoder(x) for x in after_each(screen, deck, labels, answers, library))
        waiting.append((tuple(menus), answers))
        if len(screens) >= CHUNK:
            read()
    if waiting:
        read()
    agree = None
    if len(judges) > 1 and changes:
        # How far the first forecaster and the others agree on what the deck changes.
        table = np.concatenate(changes, 1)
        first, rest = table[0], table[1:].mean(0)
        if first.std() > 0 and rest.std() > 0:
            agree = float(np.corrcoef(first, rest)[0, 1])
    return lessons, {
        "rewards": len(pool),
        "lessons": len(lessons),
        "left_out": left_out,
        "decks": sum(len(x.menus) for x in lessons),
        "judges": len(judges),
        "judges_agree": None if agree is None else round(agree, 4),
        "cards_known": len(library),
    }


def lesson_terms(
    logs: Tensor, forecasts: Tensor, answers: Sequence[int], temperature: float
) -> tuple[Tensor, Tensor]:
    """One offer behind each of its decks (rows): how far the odds are from the forecasts'
    own (KL, mean over decks), and how far the odds' change between decks is from the
    forecasts' change (squared, mean over decks and answers)."""
    own = logs[:, list(answers)]
    asked = forecasts / temperature
    # Among the taught answers only: any other answer keeps its share.
    apart = score_terms(own, torch.softmax(asked, -1)).mean()
    own = own - own.mean(1, keepdim=True)
    asked = asked - asked.mean(1, keepdim=True)
    wanted = (asked - asked.mean(0)).clamp(-CHANGE, CHANGE)
    return apart, ((own - own.mean(0)) - wanted).pow(2).mean()


def lesson_loss(
    model: EntityPolicy, turn: Sequence[Lesson], settings: Settings, device: torch.device
) -> tuple[Tensor, Tensor]:
    """The two terms' means over these lessons, unweighted."""
    menus = [m for lesson in turn for m in lesson.menus]
    logs = torch.log_softmax(forward_all(model, menus, device)[0].float(), -1)
    kept, change, at = [], [], 0
    for lesson in turn:
        rows = logs[at : at + len(lesson.menus)]
        at += len(lesson.menus)
        table = torch.from_numpy(lesson.forecasts).to(device)
        a, b = lesson_terms(rows, table, lesson.answers, settings.deck_temperature)
        kept.append(a)
        change.append(b)
    return torch.stack(kept).mean(), torch.stack(change).mean()


@dataclass(frozen=True)
class Anchor:
    """A choice of the round that the lessons must leave where it is."""

    menu: Encoded
    kind: str = "any"


def anchors_of(steps: Sequence[Prepared], count: int, rng: random.Random) -> list[Anchor]:
    """Menus of the round's other choices, drawn at random (main-v37)."""
    free = [s.factors[0][0] for s in steps if len(s.factors) == 1 and s.factors[0][0].answers > 1]
    return [Anchor(x.encoded()) for x in rng.sample(free, min(count, len(free)))]


def kind_of(facts: dict[str, Any], last_act: int) -> str | None:
    """The kind a choice is held as; None for the card rewards that are being taught."""
    later = int(facts.get("act") or 1) > last_act
    if facts.get("in_fight"):
        return "later fights" if later else "early fights"
    if facts.get("kind") == "card_reward_selection":
        return "later card rewards" if later else None
    return "shops" if facts.get("kind") == "shop_inventory" else "others"


def anchors_by_kind(
    games: Sequence[dict[str, Any]],
    encoder: Callable[[dict[str, Any]], Encoded],
    last_act: int,
    count: int,
    rng: random.Random,
) -> list[Anchor]:
    """main-v38: up to ``count`` choices of every kind. Drawn at random, few were shops or
    later card rewards, and those were what the lessons disturbed most."""
    from spireshift.entity_policy import unpack

    pools: dict[str, list[bytes]] = {}
    for game in games:
        if game.get("kind") != "run":
            continue
        for step in game["steps"]:
            if len(step["factors"]) == 1:
                kind = kind_of(step["facts"], last_act)
                if kind is not None:
                    pools.setdefault(kind, []).append(step["factors"][0][0])
    out = []
    for kind in sorted(pools):
        # Some menus have a single answer and nothing to hold: draw a few more than needed.
        drawn = rng.sample(pools[kind], min(2 * count, len(pools[kind])))
        found = 0
        for blob in drawn:
            menu = encoder(unpack(blob))
            if menu.action_tokens > 1:
                out.append(Anchor(menu, kind))
                found += 1
            if found == count:
                break
    return out


def fit_lessons(
    model: EntityPolicy,
    ema: EntityPolicy,
    lessons: Sequence[Lesson],
    anchors: Sequence[Anchor],
    settings: Settings,
    device: torch.device,
    seed: int,
) -> dict[str, Any]:
    """The lessons' own step after the round's update, with an optimizer of its own: mixed
    into the round's update their gradient was four times the rest's and crowded it out.
    ``anchors`` are pulled back to the odds they had when this step began.

    main-v38 (``deck_steady`` above 0): the step also may not make any kind of choice less sure
    on average, its learning rate fades out, and it closes with ``deck_closing``
    updates that only put the other choices back. A fifth of the anchors are kept out of
    the updates and measure what the step did to choices it was not shown."""
    from spireshift.entity_ppo import DRAIN_EVERY, drain, ema_update

    if not lessons or not settings.deck_rate:
        return {"lessons": 0, "updates": 0}
    began = time.monotonic()
    steady = settings.deck_steady > 0
    model.eval()
    before = lesson_report(model, lessons, device)
    rng = random.Random(f"decks-{seed}")
    kinds: dict[str, list[int]] = {}
    checks: list[int] = []
    for i, anchor in enumerate(anchors):
        if steady and i % 5 == 4:
            checks.append(i)
        else:
            kinds.setdefault(anchor.kind, []).append(i)
    start = odds(model, [a.menu for a in anchors], device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=settings.deck_rate, weight_decay=settings.weight_decay
    )
    per_kind = max(1, (2 if steady else 1) * ANCHORS_PER_UPDATE // max(1, len(kinds)))

    def hold(times: int = 1) -> Tensor:
        """Pull a draw of the anchors back; the drift alone is returned."""
        at = [
            i
            for k in sorted(kinds)
            for i in rng.sample(kinds[k], min(times * per_kind, len(kinds[k])))
        ]
        moved, looser = drift(model, [anchors[i] for i in at], [start[i] for i in at], device)
        (settings.deck_anchor * (moved + settings.deck_steady * looser)).backward()  # type: ignore[no-untyped-call]
        return moved

    def update(rate: float) -> Tensor:
        for group in optimizer.param_groups:
            group["lr"] = rate
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), settings.gradient_clip)
        if not bool(torch.isfinite(norm)):
            raise FloatingPointError("A deck lesson has no finite gradient")
        optimizer.step()
        ema_update(ema, model, settings.ema_decay)
        return norm

    model.train()
    found: list[Tensor] = []
    memory: dict[str, float] = {}  # reports only: the step's GPU memory
    planned = settings.deck_passes * -(-len(lessons) // LESSONS_PER_UPDATE)
    for _ in range(settings.deck_passes):
        order = list(lessons)
        rng.shuffle(order)
        for lo in range(0, len(order), LESSONS_PER_UPDATE):
            optimizer.zero_grad(set_to_none=True)
            turn = order[lo : lo + LESSONS_PER_UPDATE]
            apart, change = lesson_loss(model, turn, settings, device)
            (apart + settings.deck_change_weight * change).backward()  # type: ignore[no-untyped-call]
            moved = torch.zeros((), device=device)
            if kinds and settings.deck_anchor:
                moved = hold()
            rate = settings.deck_rate * min(1.0, (len(found) + 1) / WARM_UP)
            norm = update(rate * (1 - len(found) / planned) if steady else rate)
            found.append(torch.stack((apart, change, moved, norm)).detach())
            if len(found) % DRAIN_EVERY == 0:
                drain(device, memory)
    closing = settings.deck_closing if steady and kinds and settings.deck_anchor else 0
    for n in range(closing):
        optimizer.zero_grad(set_to_none=True)
        hold(times=2)
        update(settings.deck_rate * (1 - n / closing))
    model.eval()
    losses = torch.stack(found).cpu().double().mean(0).tolist()
    sample = checks or list(range(min(len(anchors), 512)))
    return {
        "lessons": len(lessons),
        "anchors": len(anchors),
        "updates": len(found),
        **({"closing_updates": closing} if steady else {}),
        "before": before,
        "mean_loss": round(losses[0], 5),
        "mean_change_loss": round(losses[1], 5),
        "mean_gradient_norm": round(losses[3], 4),
        **{k: round(v, 3) for k, v in memory.items()},
        **held_report(model, [anchors[i] for i in sample], [start[i] for i in sample], device),
        "seconds": round(time.monotonic() - began, 1),
    }


def odds(model: EntityPolicy, menus: Sequence[Encoded], device: torch.device) -> list[Tensor]:
    """The log-probabilities of every menu's answers."""
    out: list[Tensor] = []
    with torch.inference_mode():
        for lo in range(0, len(menus), 512):
            some = menus[lo : lo + 512]
            logs = torch.log_softmax(forward_all(model, some, device)[0].float(), -1).cpu()
            out.extend(row[: menu.action_tokens] for row, menu in zip(logs, some, strict=True))
    return out


def drift(
    model: EntityPolicy, anchors: Sequence[Anchor], start: Sequence[Tensor], device: torch.device
) -> tuple[Tensor, Tensor]:
    """How far these menus' odds are from the ones they started with (mean KL divergence),
    and how much less sure the kinds are that became less sure (mean rise in entropy)."""
    apart, rise = moves(model, anchors, start, device)
    looser = torch.zeros((), device=device)
    for kind in sorted({a.kind for a in anchors}):
        mine = torch.tensor([a.kind == kind for a in anchors], device=device)
        looser = looser + torch.relu(rise[mine].mean()) * mine.float().mean()
    return apart.mean(), looser


def moves(
    model: EntityPolicy, anchors: Sequence[Anchor], start: Sequence[Tensor], device: torch.device
) -> tuple[Tensor, Tensor]:
    """Each menu's KL divergence from its starting odds and its rise in entropy."""
    menus = [a.menu for a in anchors]
    logs = torch.log_softmax(forward_all(model, menus, device)[0].float(), -1)
    table = torch.full(logs.shape, float("-inf"))
    for row, old in enumerate(start):
        table[row, : len(old)] = old
    old_logs = table.to(device)
    real = torch.isfinite(old_logs)
    zero = torch.zeros_like(logs)
    then, now = torch.where(real, old_logs, zero), torch.where(real, logs, zero)
    p, q = torch.where(real, then.exp(), zero), torch.where(real, now.exp(), zero)
    return (p * (then - now)).sum(-1), (p * then).sum(-1) - (q * now).sum(-1)


def held_report(
    model: EntityPolicy, anchors: Sequence[Anchor], start: Sequence[Tensor], device: torch.device
) -> dict[str, Any]:
    """What the step did to other choices: how far they moved, and by kind how much less
    sure (above 0) or surer they became."""
    if not anchors:
        return {"other_choices_moved": None}
    apart, rise = [], []
    with torch.inference_mode():
        for lo in range(0, len(anchors), 256):
            a, b = moves(model, anchors[lo : lo + 256], start[lo : lo + 256], device)
            apart.extend(a.tolist())
            rise.extend(b.tolist())
    by_kind: dict[str, list[float]] = {}
    for anchor, x in zip(anchors, rise, strict=True):
        by_kind.setdefault(anchor.kind, []).append(x)
    return {
        "other_choices_moved": round(sum(apart) / len(apart), 5),
        "other_choices_looser": {k: round(sum(v) / len(v), 5) for k, v in sorted(by_kind.items())},
    }


def lesson_report(
    model: EntityPolicy, lessons: Sequence[Lesson], device: torch.device
) -> dict[str, Any]:
    """Before the update, on offers the player has not learned from: how its answers change
    with the deck, against the forecasts."""
    if not lessons:
        return {"lessons": 0}
    menus = [m for lesson in lessons for m in lesson.menus]
    table: list[np.ndarray] = []
    with torch.inference_mode():
        for lo in range(0, len(menus), 512):
            table.extend(forward_all(model, menus[lo : lo + 512], device)[0].float().cpu().numpy())
    at, own_change, asked_change = 0, [], []
    switched: list[bool] = []
    asked_switch: list[bool] = []
    same: list[bool] = []
    given_up: list[float] = []
    leads: list[float] = []
    for lesson in lessons:
        rows = np.stack([x[list(lesson.answers)] for x in table[at : at + len(lesson.menus)]])
        at += len(lesson.menus)
        rows = rows.astype(float) - rows.mean(1, keepdims=True)
        asked = lesson.forecasts.astype(float)
        asked = asked - asked.mean(1, keepdims=True)
        own_change.append((rows[1:] - rows[0]).ravel())
        asked_change.append((asked[1:] - asked[0]).ravel())
        mine, best = rows.argmax(1), asked.argmax(1)
        switched.extend(mine[1:] != mine[0])
        asked_switch.extend(best[1:] != best[0])
        same.extend(mine == best)
        given_up.extend(asked.max(1) - asked[np.arange(len(asked)), mine])
        order = np.sort(rows[0])
        leads.append(float(order[-1] - order[-2]))
    x, y = np.concatenate(own_change), np.concatenate(asked_change)
    agree = float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 and y.std() > 0 else None
    return {
        "lessons": len(lessons),
        "change_agrees": None if agree is None else round(agree, 4),
        "favourite_changes": round(float(np.mean(switched)), 4),
        "forecast_favourite_changes": round(float(np.mean(asked_switch)), 4),
        "same_favourite": round(float(np.mean(same)), 4),
        "favourite_gives_up": round(float(np.mean(given_up)), 5),
        "median_lead": round(float(np.median(leads)), 3),
    }


def keep_judges(path: Path, areas: Sequence[Path]) -> None:
    """Copy the last critics of these runs into this run's folder, once: the runs they come
    from can then be cleaned up."""
    if path.exists() or not areas:
        return
    kept = []
    for area in areas:
        # Mapped, not read: only the critic of the large saved state is needed.
        state = torch.load(
            area / "trainer-state.pt", map_location="cpu", weights_only=False, mmap=True
        )
        kept.append(
            {
                "area": str(area),
                "round": int(state["round"]),
                "critic": {k: v.clone() for k, v in state["critic"].items()},
            }
        )
        del state
    part = path.with_suffix(".part")
    torch.save(kept, part)
    part.replace(path)


def load_judges(path: Path, config: ModelConfig, device: torch.device) -> list[EntityPolicy]:
    if not path.exists():
        return []
    out = []
    for kept in torch.load(path, map_location="cpu", weights_only=True):
        judge = EntityPolicy(config)
        judge.load_state_dict(kept["critic"])
        out.append(judge.to(device).eval())
    return out
