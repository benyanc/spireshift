"""Saved-data check: does the new item input carry fight facts better than the old hash?

From saved, sealed full-run journals (public inputs only), each combat-turn
decision gets three public targets: the total announced incoming attack, the
HP the player loses before the next round, and whether the player survives the
fight. Two predictors learn the same targets from the same games: the new
entity transformer over item tokens, and a two-layer MLP (256 units, eight
times the old actor's width) over the old 512-slot hashed state. Games are
split into training and held-out sets; only held-out scores are reported.

This trains predictors on saved data only. It plays no game, makes no choice,
produces no policy and changes no checkpoint.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from spireshift.engine_neural import encode_public_input
from spireshift.entity_encoder import encode
from spireshift.entity_model import ModelConfig, collate, new_model

SCALE = 30.0


def incoming(public: dict[str, Any]) -> float:
    from spireshift.native_combat_intent_model import intent_total

    context = public["context"]["interaction"]["content"]["context"]
    total = 0
    for enemy in context.get("enemies", []):
        if 0 < enemy.get("hp", 0) < 100_000:
            total += sum(intent_total(i) for i in enemy.get("intents", []))
    return float(total)


def game_rows(path: Path) -> list[dict[str, Any]]:
    """Combat-turn inputs with their targets, from one sealed journal."""
    publics = []
    final_terminal = False
    with gzip.open(path, "rt") as stream:
        for line in stream:
            row = json.loads(line)
            if row["kind"] == "policy_input":
                publics.append(row["frame"]["public_input"])
            elif row["kind"] == "final_observation":
                final_terminal = True
    rows: list[dict[str, Any]] = []
    fight: list[int] = []

    fight_number = 0

    def close(won: bool) -> None:
        nonlocal fight_number
        fight_number += 1
        for i in fight:
            rows[i]["fight_win"] = 1.0 if won else 0.0
        fight.clear()

    previous_combat = False
    for public in publics:
        interaction = public["context"]["interaction"]
        is_combat = interaction["kind"] == "combat_turn"
        if previous_combat and not is_combat and interaction["kind"] != "card_selection":
            close(True)
        if is_combat:
            context = interaction["content"]["context"]
            rows.append(
                {
                    "public": public,
                    "incoming": incoming(public),
                    "hp": public["context"]["persistent"]["player"]["hp"],
                    "round": context.get("round", 0),
                    "fight": fight_number,
                    "fight_win": None,
                }
            )
            fight.append(len(rows) - 1)
        previous_combat = is_combat or (previous_combat and interaction["kind"] == "card_selection")
    if fight:
        close(not final_terminal)
    # HP lost before the next round, within the same fight.
    for i, row in enumerate(rows):
        row["hp_lost"] = None
        for later in rows[i + 1 :]:
            if later["fight"] != row["fight"] or later["round"] < row["round"]:
                break
            if later["round"] > row["round"]:
                row["hp_lost"] = float(max(0, row["hp"] - later["hp"]))
                break
    return [r for r in rows if r["fight_win"] is not None]


class OldProbe(nn.Module):
    def __init__(self, dimension: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dimension, 256), nn.Tanh(), nn.Linear(256, 256), nn.Tanh(), nn.Linear(256, 3)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.net(x)
        return out


def targets(rows: list[dict[str, Any]]) -> tuple[torch.Tensor, torch.Tensor]:
    values = []
    masks = []
    for r in rows:
        lost = r["hp_lost"]
        values.append([r["incoming"] / SCALE, r["fight_win"], (lost or 0.0) / SCALE])
        masks.append([1.0, 1.0, 0.0 if lost is None else 1.0])
    return torch.tensor(values), torch.tensor(masks)


def loss_of(out: torch.Tensor, y: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    regression = ((out[:, [0, 2]] - y[:, [0, 2]]) ** 2) * m[:, [0, 2]]
    classify = nn.functional.binary_cross_entropy_with_logits(out[:, 1], y[:, 1])
    return regression.sum() / m[:, [0, 2]].sum().clamp(min=1) + classify


def scores(out: torch.Tensor, y: torch.Tensor, m: torch.Tensor) -> dict[str, float]:
    def r2(i: int) -> float:
        keep = m[:, i] > 0
        a, b = out[keep, i], y[keep, i]
        return float(1 - ((a - b) ** 2).sum() / ((b - b.mean()) ** 2).sum())

    p, label = out[:, 1].sigmoid(), y[:, 1]
    positives, negatives = p[label > 0.5], p[label < 0.5]
    auc = float((positives[:, None] > negatives[None, :]).float().mean())
    return {"incoming_attack_r2": r2(0), "hp_lost_next_round_r2": r2(2), "fight_survival_auc": auc}


def run(paths: list[Path], epochs: int, seed: int, held_out_fraction: float) -> dict[str, Any]:
    torch.manual_seed(seed)
    rng = random.Random(seed)
    games = sorted(paths)
    rng.shuffle(games)
    cut = max(1, int(len(games) * held_out_fraction))
    test_games, train_games = games[:cut], games[cut:]
    train = [r for g in train_games for r in game_rows(g)]
    test = [r for g in test_games for r in game_rows(g)]
    y_train, m_train = targets(train)
    y_test, m_test = targets(test)
    report: dict[str, Any] = {
        "schema_version": "entity-input-probe-v1",
        "train_games": len(train_games),
        "held_out_games": len(test_games),
        "train_decisions": len(train),
        "held_out_decisions": len(test),
        "held_out_survival_rate": float(y_test[:, 1].mean()),
        "epochs": epochs,
    }

    # Old input: the 512-slot hashed state the old actor and critic read.
    def old(rows: list[dict[str, Any]]) -> torch.Tensor:
        return torch.tensor(
            np.array([encode_public_input(r["public"], 512)[1][:512] for r in rows]),
            dtype=torch.float32,
        )

    x_train, x_test = old(train), old(test)
    probe = OldProbe(512)
    optimizer = torch.optim.Adam(probe.parameters(), lr=1e-3)
    for _ in range(epochs * 4):
        order = torch.randperm(len(train))
        for lo in range(0, len(train), 128):
            i = order[lo : lo + 128]
            loss = loss_of(probe(x_train[i]), y_train[i], m_train[i])
            optimizer.zero_grad()
            loss.backward()  # type: ignore[no-untyped-call]
            optimizer.step()
    with torch.no_grad():
        report["old_hashed_input"] = scores(probe(x_test), y_test, m_test)

    # New input: item tokens through the entity transformer's value heads.
    config = ModelConfig(width=128, layers=4, heads=4, feedforward=512)
    model = new_model(config, seed)
    e_train = [encode(r["public"]) for r in train]
    e_test = [encode(r["public"]) for r in test]
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    model.train()
    for _ in range(epochs):
        shuffled: list[int] = torch.randperm(len(train)).tolist()
        for lo in range(0, len(train), 64):
            batch = shuffled[lo : lo + 64]
            _, values = model(collate([e_train[j] for j in batch]))
            loss = loss_of(values[:, :3], y_train[batch], m_train[batch])
            optimizer.zero_grad()
            loss.backward()  # type: ignore[no-untyped-call]
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
    model.eval()
    with torch.no_grad():
        outs = [model(collate(e_test[lo : lo + 128]))[1][:, :3] for lo in range(0, len(test), 128)]
        report["new_item_input"] = scores(torch.cat(outs), y_test, m_test)
    report["new_model_config"] = config.as_dict()
    report["new_model_parameters"] = model.parameter_count()
    report["old_probe_parameters"] = sum(p.numel() for p in probe.parameters())
    report["finite"] = all(
        math.isfinite(v) for k in ("old_hashed_input", "new_item_input") for v in report[k].values()
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("journals", type=Path, nargs="+", help="shared-public.jsonl.gz files")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--held-out", type=float, default=0.2)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = run(args.journals, args.epochs, args.seed, args.held_out)
    text = json.dumps(report, indent=1)
    if args.out:
        args.out.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
