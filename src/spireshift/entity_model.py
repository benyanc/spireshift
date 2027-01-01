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
from spireshift.entity_encoder import (
    ENCODER_ID,
    ENCODERS,
    FACT_ROWS,
    SLOT_ROWS,
    TABLE_ROWS,
    Encoded,
)

MODEL_SCHEMA = "entity-transformer-policy-v1"
VALUE_HEADS = ("value", "fight_win", "fight_hp", "run_floor", "run_win")
# main-v21: side predictions a network may add after VALUE_HEADS (``extra_heads``); the
# critic of main-v21 learns the share of the enemies' HP left when each fight ends.
# main-v27: the shadow critic also learns, at each choice outside fights, whether the
# run wins its next elite or boss fight and its share of HP left after that fight.
EXTRA_HEADS = ("fight_enemy_left", "next_big_win", "next_big_hp")
# Width of every recorded side-prediction target (VALUE_HEADS after the value, then
# EXTRA_HEADS); a network with fewer outputs learns only its own leading columns.
SIDE_TARGETS = len(VALUE_HEADS) - 1 + len(EXTRA_HEADS)


@dataclass(frozen=True)
class ModelConfig:
    width: int = 256
    layers: int = 6
    heads: int = 8
    feedforward: int = 1024
    slot_seed: int = 20261130
    # Which encoder reads the public input (same table and slots; see entity_encoder_v2).
    # Kept out of the field list of the identity so v1 models keep their recorded ids.
    encoder: str = ENCODER_ID
    # main-v21: side predictions after VALUE_HEADS (EXTRA_HEADS, in order). Kept out of
    # the identity when 0, so every earlier model keeps its recorded id.
    extra_heads: int = 0
    # main-v31: table rows for facts added after training began (FACT_ROWS, else 0). Kept
    # out of the identity when 0, so every earlier model keeps its recorded id.
    fact_rows: int = 0

    def as_dict(self) -> dict[str, Any]:
        fields = asdict(self)
        encoder = fields.pop("encoder")
        extra = fields.pop("extra_heads")
        facts = fields.pop("fact_rows")
        if encoder not in ENCODERS:
            raise ValueError(f"Unknown entity encoder: {encoder}")
        if not 0 <= extra <= len(EXTRA_HEADS):
            raise ValueError(f"At most {len(EXTRA_HEADS)} extra heads")
        if facts not in (0, FACT_ROWS):
            raise ValueError(f"A network has {FACT_ROWS} rows for added facts, or none")
        return {
            **fields,
            "encoder_id": encoder,
            "table_rows": TABLE_ROWS,
            **({"extra_heads": extra} if extra else {}),
            **({"fact_rows": facts} if facts else {}),
        }

    @property
    def outputs(self) -> int:
        """Value-head outputs: the value, the side predictions and any extra heads."""
        return len(VALUE_HEADS) + self.extra_heads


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


LENGTH_STEP = 32
ACTION_STEP = 16
ROW_STEP = 4096
REFERENCE_STEP = 256
# Per forward pass: positions x max(positions, 256) summed over decisions, so the
# attention memory of rare huge menus stays bounded (about 96 typical decisions).
PASS_BUDGET = 24_576 * 256


def step_up(n: int, step: int) -> int:
    return -(-n // step) * step


def padded_length(item: Encoded) -> int:
    """Padded positions for one decision; always leaves at least one padding position."""
    return step_up(2 + item.state_tokens + item.action_tokens, LENGTH_STEP)


def collate(
    items: Sequence[Encoded], row_step: int = ROW_STEP, reference_step: int = REFERENCE_STEP
) -> Batch:
    """Pad decisions into one batch: [summary, state tokens..., action tokens...].

    Sizes are rounded up to fixed steps so the accelerator sees few distinct
    shapes. Padding never changes an output: padded positions are masked keys,
    extra table rows carry zero weight in the last (padding) bag, and extra
    references land on a padding position.
    """
    if not items:
        raise ValueError("Empty batch")
    length = max(padded_length(e) for e in items)
    actions = step_up(max(e.action_tokens for e in items), ACTION_STEP)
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
    rows = np.concatenate([e.table_row for e in items]).astype(np.int64)
    weights = np.concatenate([e.weight for e in items]).astype(np.float32)
    extra = step_up(max(1, len(rows)), row_step) - len(rows)
    rows = np.concatenate((rows, np.zeros(extra, dtype=np.int64)))
    weights = np.concatenate((weights, np.zeros(extra, dtype=np.float32)))
    reference = np.concatenate(references)
    reference_slot = np.concatenate([e.reference_slot for e in items]).astype(np.int64)
    extra = step_up(max(1, len(reference)), reference_step) - len(reference)
    reference = np.concatenate((reference, np.full(extra, length - 1, dtype=np.int64)))
    reference_slot = np.concatenate((reference_slot, np.zeros(extra, dtype=np.int64)))
    return Batch(
        torch.from_numpy(rows),
        torch.from_numpy(weights),
        torch.from_numpy(offsets.astype(np.int64)),
        torch.from_numpy(kind),
        torch.from_numpy(own),
        torch.from_numpy(owner),
        torch.from_numpy(reference),
        torch.from_numpy(reference_slot),
        torch.from_numpy(action_position),
        torch.from_numpy(action_mask),
    )


def chunks(items: Sequence[Encoded]) -> list[list[int]]:
    """Group decisions of similar size so each forward pass stays within the token budget."""
    order = sorted(range(len(items)), key=lambda i: padded_length(items[i]))
    groups: list[list[int]] = []
    current: list[int] = []
    for i in order:
        length = padded_length(items[i])
        if current and (len(current) + 1) * length * max(length, 256) > PASS_BUDGET:
            groups.append(current)
            current = []
        current.append(i)
    if current:
        groups.append(current)
    return groups


def forward_all(
    model: EntityPolicy, items: Sequence[Encoded], device: torch.device
) -> tuple[Tensor, Tensor]:
    """Logits [N, A] (padded with -inf) and values [N, heads] in the items' own order."""
    parts = []
    for group in chunks(items):
        logits, values = model(collate([items[i] for i in group]).to(device))
        parts.append((group, logits, values))
    width = max(p[1].shape[1] for p in parts)
    order = torch.tensor([i for g, _, _ in parts for i in g], device=device)
    logits = torch.cat(
        [nn.functional.pad(x, (0, width - x.shape[1]), value=float("-inf")) for _, x, _ in parts]
    )
    values = torch.cat([v for _, _, v in parts])
    inverse = torch.empty_like(order)
    inverse[order] = torch.arange(len(order), device=device)
    return logits[inverse], values[inverse]


class EntityPolicy(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        d = config.width
        self.table = nn.EmbeddingBag(TABLE_ROWS + config.fact_rows, d, mode="sum")
        nn.init.normal_(self.table.weight, std=0.02)
        if config.fact_rows:
            nn.init.zeros_(self.table.weight[TABLE_ROWS:])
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
        self.values = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, config.outputs))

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
