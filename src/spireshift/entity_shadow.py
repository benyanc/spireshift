"""main-v27's shadow critic, which-is-better head and critic checks (docs/entity-learning-v27.md).

The shadow critic is a second value network that learns beside the critic and is
switched in for the credit outside fights only when it proves better (live setting
``credit_critic``). Until then nothing it says changes what the player learns.

* It starts from the critic's weights, pretrained on many more human games
  (``pretrain``: entity_human's v2 examples, which teach its value as well as its side
  predictions), then fine-tuned on this run's own choices outside fights with a held-back
  check. In the run it learns each round from the choices outside fights the critic
  learns from (fights are left out: its values are only read outside fights).
* It also predicts, at each choice outside fights, whether the run wins its next elite
  or boss fight and the HP it has left after it (side outputs; entity_ppo.next_big_results).
* Its answer scores (the network's otherwise unused policy output) become a
  which-is-better head: trained on the pair results (the score gap of a pair's two
  answers against their result gap), and checked each round on that round's new pairs
  before it learns from them. Live ``pair_head_mix`` mixes it into the credit of ordinary
  choices outside fights; 0 (the default) keeps it to reports.

Checks (reports only): the credit check (entity_ppo.credit_check) scores the shadow's
credit beside the critic's every round; ``hp_check`` reads both critics' values with
the player's HP raised by a tenth of its maximum at sampled menus outside fights (more
HP should be worth more).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import pickle
import random
import statistics
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from spireshift.entity_encoder import Encoded
from spireshift.entity_model import EXTRA_HEADS, EntityPolicy, chunks, collate, forward_all

SHADOW_HEADS = len(EXTRA_HEADS)  # every side prediction, the next elite/boss pair included
PAIR_DIR = "pair-examples"
PAIR_ROUNDS = 16  # rounds of pair examples the head learns from
PAIR_EPOCHS = 2
PAIR_MINIBATCH = 256
PAIR_LEARNING_RATE = 1e-4
HP_CHECK_MENUS = 256
HP_RAISE = 0.1  # of max HP


@dataclass
class PairExample:
    """One pair: its shared start menu's encoding (packed), its two answers and
    ``gap`` = R_a - R_b (the pair's scored results)."""

    menu: Any
    a: int
    b: int
    gap: float
    kind: str
    round: int


def pair_examples(pair_results: Sequence[dict[str, Any]], r: int) -> list[PairExample]:
    """The round's compared pairs whose two answers are single menu answers."""
    out = []
    for p in pair_results:
        (xa, xb), (ra, rb) = p["answers"], p["results"]
        if p.get("menu") is None or len(xa) != 1 or len(xb) != 1 or xa[0] == xb[0]:
            continue
        out.append(PairExample(p["menu"], int(xa[0]), int(xb[0]), float(ra - rb), p["kind"], r))
    return out


def save_pairs(folder: Path, r: int, examples: list[PairExample]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"r{r:04d}.pkl"
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as handle:
        pickle.dump(examples, handle, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(path)
    old = folder / f"r{r - PAIR_ROUNDS:04d}.pkl"
    if old.exists():
        old.unlink()


def load_pairs(folder: Path, r: int) -> list[PairExample]:
    """The pair examples of rounds r - PAIR_ROUNDS + 1 .. r (those saved)."""
    out: list[PairExample] = []
    for k in range(max(1, r - PAIR_ROUNDS + 1), r + 1):
        path = folder / f"r{k:04d}.pkl"
        if path.exists():
            with path.open("rb") as handle:
                out.extend(pickle.load(handle))
    return out


def scores(
    model: EntityPolicy, device: torch.device
) -> Callable[[list[Encoded]], tuple[list[float], list[list[float]]]]:
    """Values (output 0) and answer scores (finite logits, in menu order) per menu."""

    def read(items: list[Encoded]) -> tuple[list[float], list[list[float]]]:
        values: list[float] = []
        logits: list[list[float]] = []
        with torch.inference_mode():
            for lo in range(0, len(items), 1024):
                part = items[lo : lo + 1024]
                x, v = forward_all(model, part, device)
                values.extend(v[:, 0].tolist())
                for row in x.tolist():
                    logits.append(finite(row))
        return values, logits

    return read


def finite(row: list[float]) -> list[float]:
    out = []
    for x in row:
        if not math.isfinite(x):
            break
        out.append(x)
    return out


def head_gaps(
    model: EntityPolicy, examples: Sequence[PairExample], device: torch.device
) -> list[float]:
    """The head's predicted gap (score of a minus score of b) per pair."""
    if not examples:
        return []
    read = scores(model, device)
    _, logits = read([e.menu.encoded() for e in examples])
    return [row[e.a] - row[e.b] for e, row in zip(examples, logits, strict=True)]


def agreement(predicted: Sequence[float], actual: Sequence[float]) -> dict[str, Any]:
    """Correlation and sign agreement (non-tied pairs) of predicted and actual gaps."""
    n = len(actual)
    decided = [(p, y) for p, y in zip(predicted, actual, strict=True) if y != 0.0]
    agree = sum((p > 0) == (y > 0) for p, y in decided)
    corr = None
    if n >= 3 and statistics.pstdev(predicted) > 0 and statistics.pstdev(actual) > 0:
        corr = float(np.corrcoef(predicted, actual)[0, 1])
    return {
        "pairs": n,
        "decided": len(decided),
        "winner_agreement": round(agree / len(decided), 4) if decided else None,
        "correlation": None if corr is None else round(corr, 4),
    }


def check_head(
    model: EntityPolicy, examples: Sequence[PairExample], device: torch.device
) -> dict[str, Any]:
    """The head on pairs it has not learned from, overall and by menu (reports only)."""
    if not examples:
        return {"pairs": 0}
    predicted = head_gaps(model, examples, device)
    actual = [e.gap for e in examples]
    out = agreement(predicted, actual)
    kinds: dict[str, list[int]] = {}
    for i, e in enumerate(examples):
        kinds.setdefault(e.kind, []).append(i)
    out["by_menu"] = {
        k: agreement([predicted[i] for i in idx], [actual[i] for i in idx])
        for k, idx in sorted(kinds.items())
        if len(idx) >= 10
    }
    return out


def head_parameters(model: EntityPolicy) -> list[nn.Parameter]:
    """The answer-score layers only: the head learns without moving the shadow's values."""
    return list(model.policy.parameters())


def fit_head(
    model: EntityPolicy,
    optimizer: torch.optim.Optimizer,
    examples: list[PairExample],
    device: torch.device,
    seed: int,
) -> dict[str, Any]:
    """Score gap of a pair's two answers against its result gap (mean squared error),
    ``PAIR_EPOCHS`` passes; only the head's layers move."""
    if not examples:
        return {"pairs": 0}
    rng = random.Random(seed)
    order = list(range(len(examples)))
    losses: list[float] = []
    began = time.monotonic()
    training = model.training
    model.eval()  # no dropout or other training-time behaviour in the trunk
    trunk = [p for p in model.parameters() if all(p is not q for q in head_parameters(model))]
    flags = [p.requires_grad for p in trunk]
    for p in trunk:
        p.requires_grad_(False)
    try:
        for _ in range(PAIR_EPOCHS):
            rng.shuffle(order)
            for lo in range(0, len(order), PAIR_MINIBATCH):
                batch = [examples[i] for i in order[lo : lo + PAIR_MINIBATCH]]
                items = [e.menu.encoded() for e in batch]
                optimizer.zero_grad(set_to_none=True)
                total = 0.0
                for group in chunks(items):
                    logits, _ = model(collate([items[i] for i in group]).to(device))
                    a = torch.tensor([batch[i].a for i in group], device=device)
                    b = torch.tensor([batch[i].b for i in group], device=device)
                    y = torch.tensor([batch[i].gap for i in group], device=device)
                    rows = torch.arange(len(group), device=device)
                    gap = logits[rows, a] - logits[rows, b]
                    loss = ((gap - y) ** 2).sum() / len(batch)
                    loss.backward()
                    total += float(loss.detach())
                nn.utils.clip_grad_norm_(head_parameters(model), 1.0)
                optimizer.step()
                losses.append(total)
    finally:
        for p, flag in zip(trunk, flags, strict=True):
            p.requires_grad_(flag)
        model.train(training)
    return {
        "pairs": len(examples),
        "updates": len(losses),
        "mean_loss": round(statistics.fmean(losses), 6) if losses else None,
        "seconds": round(time.monotonic() - began, 1),
    }


def head_advantages(
    shadow_logits: Sequence[Sequence[float]],
    policy_logits: Sequence[Sequence[float]],
    chosen: Sequence[int],
) -> list[float]:
    """Per menu: the head's score of the chosen answer minus the policy's average score
    there (sum_i p_i s_i, with p the policy's probabilities)."""
    out = []
    for s, x, c in zip(shadow_logits, policy_logits, chosen, strict=True):
        top = max(x)
        weights = [math.exp(v - top) for v in x]
        total = math.fsum(weights)
        mean = math.fsum(w * v for w, v in zip(weights, s, strict=True)) / total
        out.append(s[c] - mean)
    return out


def raised(public: dict[str, Any], share: float = HP_RAISE) -> dict[str, Any] | None:
    """``public`` with the player's HP raised by ``share`` of max HP, or None when that
    would pass max HP."""
    player = public["context"]["persistent"]["player"]
    hp, top = int(player["hp"]), int(player["max_hp"])
    more = hp + max(1, round(share * top))
    if hp <= 0 or more > top:
        return None
    out = copy.deepcopy(public)
    out["context"]["persistent"]["player"]["hp"] = more
    return out


def hp_check(
    publics: Sequence[dict[str, Any]],
    encoder: Callable[[dict[str, Any]], Encoded],
    readers: dict[str, Callable[[list[Encoded]], list[float]]],
    seed: int,
) -> dict[str, Any]:
    """Each critic's value change when the HP at sampled menus outside fights is raised
    by ``HP_RAISE`` of max HP (reports only): the mean change and the share of menus
    where the value rose. A critic that reads HP well values more HP higher."""
    rng = random.Random(seed)
    pairs = []
    for public in rng.sample(list(publics), min(len(publics), 4 * HP_CHECK_MENUS)):
        more = raised(public)
        if more is not None:
            pairs.append((encoder(public), encoder(more)))
        if len(pairs) >= HP_CHECK_MENUS:
            break
    if not pairs:
        return {"menus": 0}
    out: dict[str, Any] = {"menus": len(pairs), "raise": HP_RAISE}
    for name, read in readers.items():
        before = read([p[0] for p in pairs])
        after = read([p[1] for p in pairs])
        change = [b - a for a, b in zip(before, after, strict=True)]
        out[name] = {
            "mean_change": round(statistics.fmean(change), 5),
            "rose": round(sum(x > 0 for x in change) / len(change), 4),
        }
    return out


# --- pretraining (run once, before main-v27 starts) -------------------------------------


def pretrain(
    plan_name: str,
    examples_path: Path,
    out: Path,
    epochs: int,
    seed: str,
) -> dict[str, Any]:
    """The shadow's starting weights: the run it continues from's critic, widened to
    every side prediction, then (1) learns from the human games' examples (value and
    side predictions, ``epochs`` passes) and (2) is fine-tuned on that run's kept own
    choices outside fights (critic-history), with its latest round held back as the check.
    The critic's held-back error on the same choices is reported beside it."""
    from spireshift.entity_ppo import Settings, fit_critic, value_function
    from spireshift.entity_training import HISTORY_DIR, PLANS, widen_value_head

    plan = PLANS[plan_name]
    origin = Path(plan["continue_from"]["area"])
    device = torch.device(
        "mps"
        if torch.backends.mps.is_available()
        else "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )
    saved = torch.load(origin / "trainer-state.pt", map_location="cpu", weights_only=False)
    from spireshift.entity_model import ModelConfig

    config = ModelConfig(**{**saved["config"], "encoder": plan["model"]["encoder"]})
    critic = EntityPolicy(replace(config, extra_heads=int(plan.get("critic_extra_heads") or 0)))
    critic.load_state_dict(saved["critic"])
    critic.to(device).eval()
    shadow = EntityPolicy(replace(config, extra_heads=SHADOW_HEADS))
    start, _ = widen_value_head(shadow, saved["critic"], None)
    shadow.load_state_dict(start)
    shadow.to(device)
    settings = Settings(**plan["ppo"])
    history = sorted((origin / HISTORY_DIR).glob("r*.pkl"))
    if len(history) < 2:
        raise ValueError(f"Need at least two rounds of kept choices in {origin / HISTORY_DIR}")
    own: list[Any] = []
    for path in history[:-1]:
        with path.open("rb") as handle:
            own.extend(pickle.load(handle))
    with history[-1].open("rb") as handle:
        held = pickle.load(handle)
    with examples_path.open("rb") as handle:
        human = pickle.load(handle)
    report: dict[str, Any] = {
        "plan": plan_name,
        "from": str(origin),
        "from_round": int(saved["round"]),
        "human_file": str(examples_path),
        "human_id": human.get("id"),
        "human_examples": len(human["steps"]),
        "own_choices": len(own),
        "held_back_round": history[-1].name,
        "held_back_choices": len(held),
    }
    encoded = [s.factors[0][0].encoded() for s in held]
    target = np.array([s.target for s in held], dtype=float)
    spread = float(target.var())

    def r2(model: EntityPolicy) -> float:
        values = np.array(value_function(model, device)(encoded), dtype=float)
        return round(1 - float(((target - values) ** 2).mean()) / spread, 4)

    report["critic_held_back_r2"] = r2(critic)
    report["shadow_start_held_back_r2"] = r2(shadow)
    rate = float(saved.get("critic_learning_rate") or 3e-5)
    optimizer = torch.optim.AdamW(shadow.parameters(), lr=rate, weight_decay=settings.weight_decay)
    rng = random.Random(seed)
    # (1) The human games: value and side predictions, checked on the own held-back round.
    steps = [copy.copy(s) for s in human["steps"]]
    for s in steps:
        s.big_picture = True
        s.value_mask = 1.0
    human_settings = replace(
        settings, human_value=True, critic_epochs=epochs, critic_patience=4 * epochs
    )
    report["human_phase"] = fit_critic(
        shadow, optimizer, steps, held, human_settings, device, seed=rng.randrange(1 << 30)
    )
    report["shadow_after_human_held_back_r2"] = r2(shadow)
    # (2) Fine-tuned on own choices outside fights.
    own_settings = replace(settings, critic_epochs=2, critic_patience=6)
    report["own_phase"] = fit_critic(
        shadow, optimizer, own, held, own_settings, device, seed=rng.randrange(1 << 30)
    )
    report["shadow_after_own_held_back_r2"] = r2(shadow)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    torch.save(
        {
            "config": shadow.config.__dict__,
            "shadow": {k: v.cpu() for k, v in shadow.state_dict().items()},
            "shadow_optimizer": optimizer.state_dict(),
            "report": report,
        },
        tmp,
    )
    tmp.replace(out)
    out.with_suffix(".json").write_text(json.dumps(report, indent=1) + "\n")
    return report


def main(argv: list[str] | None = None) -> int:
    from spireshift.entity_training import HUMAN_EXAMPLES_V2, SHADOW_START_V27

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    pre = sub.add_parser("pretrain", help="the shadow critic's starting weights")
    pre.add_argument("--plan", default="main-v27")
    pre.add_argument("--examples", default=HUMAN_EXAMPLES_V2)
    pre.add_argument("--out", default=SHADOW_START_V27)
    pre.add_argument("--epochs", type=int, default=2)
    args = parser.parse_args(argv)
    report = pretrain(
        args.plan, Path(args.examples), Path(args.out), args.epochs, f"shadow-{args.plan}"
    )
    json.dump(report, sys.stdout, indent=1)
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
