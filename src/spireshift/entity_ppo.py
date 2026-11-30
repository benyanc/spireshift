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
"""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from spireshift.entity_encoder import Encoded, encode
from spireshift.entity_model import VALUE_HEADS, EntityPolicy, forward_all
from spireshift.entity_policy import unpack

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


def reward_id(settings: Settings) -> str:
    return REWARD_ID if settings.hp_reward == "potential" else "entity-progress-reward-v2"


@dataclass
class Prepared:
    factors: list[tuple[Encoded, int]]
    old_log_probability: float
    behavior_value: float
    advantage: float = 0.0
    target: float = 0.0
    auxiliary: list[float] = field(default_factory=lambda: [0.0] * (len(VALUE_HEADS) - 1))
    auxiliary_mask: list[float] = field(default_factory=lambda: [0.0] * (len(VALUE_HEADS) - 1))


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


def prepare(
    episodes: Sequence[dict[str, Any]],
    value_of: Callable[[list[Encoded]], list[float]],
    settings: Settings,
) -> list[Prepared]:
    """Re-encode recorded menus exactly, then compute GAE advantages and returns."""
    from spireshift.entity_policy import public_facts

    prepared: list[Prepared] = []
    finals: list[Encoded] = []
    final_index: list[int] = []
    per_episode: list[tuple[list[Prepared], dict[str, Any], dict[str, Any] | None, int]] = []
    for i, episode in enumerate(episodes):
        steps = [
            Prepared(
                [(encode(unpack(blob)), action) for blob, action in s["factors"]],
                s["log_probability"],
                s["value"],
            )
            for s in episode["steps"]
        ]
        if not steps:
            continue
        final = episode.get("final_public")
        next_facts = None
        if final is not None and episode["status"] in {"fight_won", "capped"}:
            public = unpack(final)
            next_facts = {**public_facts(public), "in_fight": bool(episode.get("final_in_fight"))}
            finals.append(encode(public))
            final_index.append(i)
        per_episode.append((steps, episode, next_facts, i))
    bootstrap = dict(zip(final_index, value_of(finals) if finals else [], strict=True))
    for steps, episode, next_facts, index in per_episode:
        rewards = episode_rewards(episode, next_facts, settings.hp_reward)
        auxiliary = auxiliary_targets(episode, next_facts)
        values = [s.behavior_value for s in steps]
        last = bootstrap.get(index, 0.0) if episode["status"] in {"fight_won", "capped"} else 0.0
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


def evaluate(
    model: EntityPolicy, steps: Sequence[Prepared], device: torch.device
) -> tuple[Tensor, Tensor, Tensor]:
    """Joint log-probability of each step's answer, its entropy, and value outputs."""
    flat = [e for s in steps for e, _ in s.factors]
    owner = torch.tensor([i for i, s in enumerate(steps) for _ in s.factors], device=device)
    chosen = torch.tensor([a for s in steps for _, a in s.factors], device=device)
    first = torch.tensor(
        np.cumsum([0] + [len(s.factors) for s in steps])[:-1], dtype=torch.long, device=device
    )
    logits, values = forward_all(model, flat, device)
    logs = torch.log_softmax(logits, -1)
    picked = logs.gather(1, chosen.unsqueeze(1)).squeeze(1)
    probability = logs.exp()
    entropy = -(probability * logs.masked_fill(~torch.isfinite(logs), 0.0)).sum(-1)
    joint = torch.zeros(len(steps), device=device).index_add(0, owner, picked)
    spread = torch.zeros(len(steps), device=device).index_add(0, owner, entropy)
    return joint, spread, values[first]


def ema_update(ema: EntityPolicy, model: EntityPolicy, decay: float) -> None:
    with torch.no_grad():
        for a, b in zip(ema.parameters(), model.parameters(), strict=True):
            a.mul_(decay).add_(b.detach().to(a.device), alpha=1 - decay)


def fit(
    model: EntityPolicy,
    ema: EntityPolicy,
    optimizer: torch.optim.Optimizer,
    steps: list[Prepared],
    settings: Settings,
    device: torch.device,
    seed: int,
) -> dict[str, Any]:
    """PPO epochs over one round of steps; stop early if the policy moves too far."""
    if not steps:
        return {"steps": 0, "updates": 0, "stop_reason": "no_experience"}
    advantages = np.array([s.advantage for s in steps])
    mean, std = float(advantages.mean()), float(advantages.std()) + 1e-8
    rng = random.Random(seed)
    order = list(range(len(steps)))
    model.train()
    updates, stop = 0, "epoch_limit"
    totals: dict[str, float] = {"policy": 0.0, "value": 0.0, "auxiliary": 0.0, "entropy": 0.0}
    kl = 0.0
    for epoch in range(settings.epochs):
        rng.shuffle(order)
        kls = []
        for lo in range(0, len(order), settings.minibatch_steps):
            chunk = [steps[i] for i in order[lo : lo + settings.minibatch_steps]]
            joint, entropy, values = evaluate(model, chunk, device)
            old = torch.tensor([s.old_log_probability for s in chunk], device=device)
            adv = torch.tensor([(s.advantage - mean) / std for s in chunk], device=device)
            ratio = torch.exp(joint - old)
            surrogate = torch.min(
                ratio * adv, ratio.clamp(1 - settings.clip, 1 + settings.clip) * adv
            )
            policy_loss = -surrogate.mean()
            target = torch.tensor([s.target for s in chunk], device=device)
            value_loss = nn.functional.mse_loss(values[:, 0], target)
            aux_target = torch.tensor([s.auxiliary for s in chunk], device=device)
            aux_mask = torch.tensor([s.auxiliary_mask for s in chunk], device=device)
            aux = nn.functional.binary_cross_entropy_with_logits(
                values[:, 1:], aux_target, reduction="none"
            )
            aux_loss = (aux * aux_mask).sum() / aux_mask.sum().clamp(min=1)
            entropy_mean = entropy.mean()
            loss = (
                policy_loss
                + settings.value_coefficient * value_loss
                + settings.auxiliary_coefficient * aux_loss
                - settings.entropy * entropy_mean
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()  # type: ignore[no-untyped-call]
            nn.utils.clip_grad_norm_(model.parameters(), settings.gradient_clip)
            optimizer.step()
            ema_update(ema, model, settings.ema_decay)
            updates += 1
            with torch.no_grad():
                kls.append(float((old - joint).mean()))
            for name, value in (
                ("policy", policy_loss),
                ("value", value_loss),
                ("auxiliary", aux_loss),
                ("entropy", entropy_mean),
            ):
                totals[name] += float(value.detach())
        kl = sum(kls) / max(1, len(kls))
        if kl > settings.target_kl:
            stop = f"target_kl_after_epoch_{epoch + 1}"
            break
    model.eval()
    return {
        "steps": len(steps),
        "factors": sum(len(s.factors) for s in steps),
        "updates": updates,
        "stop_reason": stop,
        "approximate_kl": kl,
        "advantage_mean": mean,
        "advantage_std": std,
        **{f"mean_{k}_loss": v / max(1, updates) for k, v in totals.items()},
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
