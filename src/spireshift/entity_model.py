"""Transformer policy and value model over public game items (PyTorch).

Each token is the weighted sum of its attribute rows from one large learned
table, plus fixed random vectors for the public slots it owns, belongs to or
points at. A learned summary token and every state and action token pass
through pre-norm transformer layers with full attention. Each action token is
scored from its own output and the summary. The summary also feeds the value
heads: the run value used for credit, plus side predictions (fight win, HP kept
after the fight, floor reached, run win) that shape the shared representation.

No head ever chooses an action. Only the sampled softmax over the legal,
guarded menu does.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor, nn

from spireshift.core.manifest import manifest_identifier
from spireshift.entity_encoder import ENCODER_ID, SLOT_ROWS, TABLE_ROWS, Encoded

MODEL_SCHEMA = "entity-transformer-policy-v1"
VALUE_HEADS = ("value", "fight_win", "fight_hp", "run_floor", "run_win")


@dataclass(frozen=True)
class ModelConfig:
    width: int = 256
    layers: int = 6
    heads: int = 8
    feedforward: int = 1024
    slot_seed: int = 20261130

    def as_dict(self) -> dict[str, Any]:
        return {**asdict(self), "encoder_id": ENCODER_ID, "table_rows": TABLE_ROWS}


@dataclass
class Batch:
    rows: Tensor  # flat table rows for every bag
    weights: Tensor
    offsets: Tensor  # one bag per padded position, B * T
    kind: Tensor  # [B, T] 0 pad, 1 summary, 2 state, 3 action
    own_slot: Tensor  # [B, T] (-1 none)
    owner_slot: Tensor
    reference: Tensor  # [R] flat padded position
    reference_slot: Tensor  # [R]
    action_position: Tensor  # [B, A] padded position of each action (-1 pad)
    action_mask: Tensor  # [B, A] bool, True for legal actions

    def to(self, device: torch.device) -> Batch:
        return Batch(**{k: v.to(device) for k, v in self.__dict__.items()})


def collate(items: Sequence[Encoded]) -> Batch:
    """Pad decisions into one batch: [summary, state tokens..., action tokens...]."""
    if not items:
        raise ValueError("Empty batch")
    length = max(1 + e.state_tokens + e.action_tokens for e in items)
    actions = max(e.action_tokens for e in items)
    count = len(items)
    counts = np.zeros((count, length), dtype=np.int64)
    kind = np.zeros((count, length), dtype=np.int64)
    own = np.full((count, length), -1, dtype=np.int64)
    owner = np.full((count, length), -1, dtype=np.int64)
    action_position = np.full((count, actions), -1, dtype=np.int64)
    action_mask = np.zeros((count, actions), dtype=bool)
    references: list[NDArray[np.int64]] = []
    for b, item in enumerate(items):
        tokens = item.state_tokens + item.action_tokens
        counts[b, 1 : 1 + tokens] = np.bincount(item.token_index, minlength=tokens)[:tokens]
        kind[b, 0] = 1
        kind[b, 1 : 1 + item.state_tokens] = 2
        kind[b, 1 + item.state_tokens : 1 + tokens] = 3
        own[b, 1 : 1 + tokens] = item.own_slot
        owner[b, 1 : 1 + tokens] = item.owner_slot
        references.append(b * length + 1 + item.reference_token.astype(np.int64))
        first = 1 + item.state_tokens
        action_position[b, : item.action_tokens] = np.arange(first, first + item.action_tokens)
        action_mask[b, : item.action_tokens] = True
    offsets = np.concatenate(([0], np.cumsum(counts.reshape(-1))[:-1]))
    return Batch(
        torch.from_numpy(np.concatenate([e.table_row for e in items]).astype(np.int64)),
        torch.from_numpy(np.concatenate([e.weight for e in items]).astype(np.float32)),
        torch.from_numpy(offsets.astype(np.int64)),
        torch.from_numpy(kind),
        torch.from_numpy(own),
        torch.from_numpy(owner),
        torch.from_numpy(np.concatenate(references)),
        torch.from_numpy(np.concatenate([e.reference_slot for e in items]).astype(np.int64)),
        torch.from_numpy(action_position),
        torch.from_numpy(action_mask),
    )


class EntityPolicy(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        d = config.width
        self.table = nn.EmbeddingBag(TABLE_ROWS, d, mode="sum")
        nn.init.normal_(self.table.weight, std=0.02)
        generator = torch.Generator().manual_seed(config.slot_seed)
        slots = torch.randn((SLOT_ROWS, d), generator=generator) / math.sqrt(d)
        self.register_buffer("slots", slots, persistent=True)
        self.slot_gain = nn.Parameter(torch.ones(3))  # own, owner, reference
        self.kind = nn.Embedding(4, d)
        self.token_norm = nn.LayerNorm(d)
        layer = nn.TransformerEncoderLayer(
            d,
            config.heads,
            config.feedforward,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, config.layers, enable_nested_tensor=False)
        self.final_norm = nn.LayerNorm(d)
        self.policy = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 1))
        self.values = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, len(VALUE_HEADS)))

    def forward(self, batch: Batch) -> tuple[Tensor, Tensor]:
        """Masked action logits [B, A] and value-head outputs [B, heads]."""
        count, length = batch.kind.shape
        d = self.config.width
        bags = self.table(batch.rows, batch.offsets, per_sample_weights=batch.weights)
        x = bags.view(count, length, d)
        slots: Tensor = self.slots  # type: ignore[assignment]
        for gain, index in zip(self.slot_gain[:2], (batch.own_slot, batch.owner_slot), strict=True):
            present = index >= 0
            x = x + gain * slots[index.clamp(min=0)] * present.unsqueeze(-1)
        if batch.reference.numel():
            flat = x.reshape(count * length, d)
            added = torch.zeros_like(flat).index_add(
                0, batch.reference, slots[batch.reference_slot] * self.slot_gain[2]
            )
            x = (flat + added).view(count, length, d)
        x = self.token_norm(x) + self.kind(batch.kind)
        padding = batch.kind == 0
        h = self.final_norm(self.encoder(x, src_key_padding_mask=padding))
        summary = h[:, 0]
        state = (batch.kind == 2).unsqueeze(-1)
        pooled = (h * state).sum(1) / state.sum(1).clamp(min=1)
        context = torch.cat((summary, pooled), -1)
        index = batch.action_position.clamp(min=0)
        acts = torch.gather(h, 1, index.unsqueeze(-1).expand(-1, -1, d))
        joined = torch.cat((acts, summary.unsqueeze(1).expand_as(acts)), -1)
        logits = self.policy(joined).squeeze(-1)
        logits = logits.masked_fill(~batch.action_mask, float("-inf"))
        return logits, self.values(context)

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


def model_identity(model: EntityPolicy) -> str:
    """Content identity of the exact weights and configuration."""
    digest = hashlib.sha256()
    for key, value in sorted(model.state_dict().items()):
        digest.update(key.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return manifest_identifier(
        {
            "schema_version": MODEL_SCHEMA,
            "config": model.config.as_dict(),
            "weights_sha256": digest.hexdigest(),
        }
    )


def new_model(config: ModelConfig, seed: int) -> EntityPolicy:
    torch.manual_seed(seed)
    return EntityPolicy(config)
