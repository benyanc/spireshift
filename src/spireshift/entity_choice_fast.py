"""Exact, faster bookkeeping around each entity choice (game speedups v1).

Nothing here changes what the player sees, draws or records. Three costs per decision
are cut, each with an exact equivalent of the original computation:

* The trial copy. Before each choice the core copies its chooser so an unconfirmed
  choice can be dropped. ``copy.deepcopy`` copies the cycle guard's whole memory and
  the previous choice's scored input, which the trial overwrites before anything reads
  it. ``trial_copy`` copies only the state a choice can change: the guard's two
  memories (dicts of sets) and the chooser's own scalar fields. It refuses a chooser or
  guard with any field it does not know, so new state can never be copied partly.
* Screen ids. Each decision hashed the same screen up to four times
  (``manifest_identifier``: the guard's view and advance, and the chooser's public and
  effective ids). ``ScreenIds`` remembers the last few results by object identity,
  holding each object so its id cannot be reused. The guard also skips hashing each
  candidate when it withholds nothing at that screen, where the original hashed every
  candidate only to test membership in an empty set.
* Replay digests. A replayed menu was checked with ``effective_digest(pack(menu))``:
  compress, decompress, then hash. ``json_digest`` hashes the same JSON bytes directly.

The converter side of the speedups is engine-shared-input-v18 (with layout v14); see
``EntityConverterBridge``. docs/entity-game-speedups-v1.md has the equivalence checks.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

from spireshift.core.manifest import manifest_identifier
from spireshift.entity_policy import (
    Chooser,
    Core,
    HoldPairChooser,
    PairChooser,
    PickPairChooser,
    Player,
    ReplayChooser,
    pair_chooser,
    replay_identity,
)
from spireshift.native_cycle_guard_v2 import candidate_key, is_exit
from spireshift.native_cycle_guard_v3 import CycleGuardV3
from spireshift.native_shared_transport import JsonLines

SPEEDUPS = "entity_game_speedups_v1"
CONVERTER = "engine-shared-input-v18.mjs"
# main-v31 (docs/entity-learning-v31.md): the same, and in games that keep no record the
# converter builds no audit evidence (v19); a menu with one answer is not scored.
SPEEDUPS_V2 = "entity_game_speedups_v2"
CONVERTER_V2 = "engine-shared-input-v19.mjs"
# main-v32 (docs/entity-learning-v32.md): v2, and each game process keeps one game program
# for all its games, with one exchange per choice (entity_pooled_game).
SPEEDUPS_V3 = "entity_game_speedups_v3"
# main-v40 (docs/entity-learning-v40.md): v3, and each screen is read, checked and laid out for
# the player with less bookkeeping, to the same bytes (entity_reading_fast).
SPEEDUPS_V4 = "entity_game_speedups_v4"
POOLED = (SPEEDUPS_V3, SPEEDUPS_V4)
UNSCORED_SINGLES = (SPEEDUPS_V2, *POOLED)
EVIDENCE_FIELDS = ("layout_evidence", "scalar_normalization_evidence")


class ScreenIds:
    """``manifest_identifier`` with a small identity memo (the last few screens).

    A hit requires the very same object, which the memo keeps alive, so an id can
    never be reused by another object while it is remembered. Screens are never
    changed after they are built (the converter's answer is parsed fresh each step), so
    a remembered id is the id the original would compute. ``verify`` recomputes every
    hit and fails on any difference (used by the checks)."""

    LIMIT = 8

    def __init__(self, verify: bool = False) -> None:
        self.known: dict[int, tuple[Any, str]] = {}
        self.verify = verify
        self.hits = 0

    def __call__(self, value: Any) -> str:
        hit = self.known.get(id(value))
        if hit is not None and hit[0] is value:
            self.hits += 1
            if self.verify and manifest_identifier(value) != hit[1]:
                raise ValueError("A screen changed after its id was computed")
            return hit[1]
        if len(self.known) >= self.LIMIT:
            self.known.clear()
        identity = manifest_identifier(value)
        self.known[id(value)] = (value, identity)
        return identity

    def clear(self) -> None:
        self.known.clear()

    def __deepcopy__(self, memo: dict[int, Any]) -> ScreenIds:
        # A copy is an empty memo: remembered screens are never part of a game's state.
        return ScreenIds(self.verify)


def json_digest(effective: dict[str, Any]) -> str:
    """``effective_digest(pack(effective))`` without the compression round trip:
    ``pack`` compresses exactly these bytes, and the digest hashes them decompressed."""
    raw = json.dumps(effective, separators=(",", ":")).encode()
    return hashlib.sha256(replay_identity(raw)).hexdigest()[:24]


class FastGuardV3(CycleGuardV3):
    """Cycle guard v3 (same contract and decisions) with screen ids from ``identify``.

    ``view`` and ``advance`` are v3's, with two exact changes: the screen id comes from
    the shared memo, and candidates are hashed only when the screen has withheld
    actions (a candidate key is only ever tested against that set)."""

    def __init__(self, identify: ScreenIds, minimum_left: int = 1) -> None:
        super().__init__(minimum_left)
        self.identify = identify

    def view(self, public: dict[str, Any]) -> tuple[dict[str, Any], list[int], bool]:
        state = self.identify(public)
        if state in self.taken and self.current != state:
            self.withheld.setdefault(state, set()).update(self.taken[state])
        self.current = state
        candidates = public["candidates"]
        blocked = self.withheld.get(state)
        if not blocked:
            indices = list(range(len(candidates)))
        else:
            indices = [
                i for i, c in enumerate(candidates) if is_exit(c) or candidate_key(c) not in blocked
            ]
        if len(indices) < self.minimum_left:
            indices = list(range(len(candidates)))
        if len(indices) == len(candidates):
            return public, indices, False
        return {**public, "candidates": [candidates[i] for i in indices]}, indices, False

    def advance(self, public: dict[str, Any], action: int) -> None:
        state = self.identify(public)
        self.taken.setdefault(state, set()).add(candidate_key(public["candidates"][action]))
        self.current = None


GUARD_FIELDS = frozenset({"reinspect", "taken", "withheld", "current", "minimum_left", "identify"})
CHOOSER_FIELDS = frozenset(
    {
        "model",
        "seed",
        "navigation",
        "draws",
        "last",
        "potions",
        "removals",
        "purchases",
        "explore_removal",
        "finish_removal",
        "removing",
        "finish_rate",
        "explore_any",
        "explore_menus",
        "theme",
        "theme_rate",
        "theme_seen",
        "theme_pick",
        "fighting",
        "skip_single",
        "rests",
        "skips",
        "smiths",
        "temperature",
        "situated",
        "seen",
        "seen_where",
        "label",
        "shares",
        "identify",
        "menu_digest",
    }
)
# A pair's own fields (main-v23 adds the committed-Smith flags: booleans; main-v25 the
# committed removal, no-cancel, buy-vs-buy and three-way pick fields: scalars or None).
PAIR_FIELDS = frozenset(
    {
        "pair",
        "side",
        "weight",
        "group",
        "commit_upgrade",
        "upgrading",
        "first_answered",
        "commit_removal",
        "no_cancel",
        "among",
        "partner",
        "pick_pending",
        "pick_draw",
        "pick_answer",
        "pick_card",
        "pick_weight",
        "pick_prob",
        "finished",
        "carded",
        "must_confirm",
        "smith_only",
        "no_reclaim",
        "reclaiming",
        "withheld_claims",
        "pair_probs",
        "no_potions",
    }
)
KNOWN_FIELDS: dict[type, frozenset[str]] = {
    Chooser: CHOOSER_FIELDS,
    PairChooser: CHOOSER_FIELDS | PAIR_FIELDS,
    PickPairChooser: CHOOSER_FIELDS | PAIR_FIELDS,
    HoldPairChooser: CHOOSER_FIELDS
    | PAIR_FIELDS
    | {
        "held",
        "kept",
        "withheld",
        "fought",
        "inside",
        "here",
        "until",
        "fight_rule",
    },
    ReplayChooser: CHOOSER_FIELDS | {"recorded", "position"},
}


def copy_guard(guard: FastGuardV3) -> FastGuardV3:
    """The same state as ``copy.deepcopy(guard)``: its memories copied, scalars shared
    (strings, ints, tuples and None), the screen-id memo shared (it holds no state)."""
    if type(guard) is not FastGuardV3 or set(vars(guard)) != GUARD_FIELDS:
        raise ValueError("Unknown cycle guard state: refuse to copy it partly")
    out = copy.copy(guard)
    out.taken = {key: set(value) for key, value in guard.taken.items()}
    out.withheld = {key: set(value) for key, value in guard.withheld.items()}
    return out


def trial_copy(chooser: Chooser) -> Chooser:
    """The same state as ``copy.deepcopy(chooser, {id(model): model})`` for every field a
    choice reads, without copying what it overwrites first.

    Every field other than the guard is immutable (strings, numbers, tuples, None) or
    shared on purpose (the model, the id and digest functions). ``last`` is set by
    every model choice before it is read; a replay never sets it."""
    known = KNOWN_FIELDS.get(type(chooser))
    if known is None or set(vars(chooser)) != known:
        raise ValueError("Unknown chooser state: refuse to copy it partly")
    if not isinstance(chooser.navigation, FastGuardV3):
        raise ValueError("The fast choice path needs its own cycle guard")
    out = copy.copy(chooser)
    out.navigation = copy_guard(chooser.navigation)
    if type(chooser) is ReplayChooser:
        if chooser.last is not None:
            raise ValueError("A replay chooser never scores a menu")
    else:
        out.last = None
    return out


class FastCore(Core):
    """``Core`` with the trial copy above; the screen-id memo is emptied around each
    choice, so nothing is remembered from one screen to the next."""

    def __init__(self, model: Player, seed: str, navigation: FastGuardV3, ids: ScreenIds):
        super().__init__(model, seed, navigation)
        self.ids = ids
        self.chooser = Chooser(model, seed, navigation, identify=ids, menu_digest=json_digest)

    def trial_chooser(self) -> Chooser:
        return trial_copy(self.chooser)

    def choose(self, frame: dict[str, Any]) -> dict[str, Any]:
        self.ids.clear()
        try:
            return super().choose(frame)
        finally:
            self.ids.clear()


def new_fast_guard(version: str, ids: ScreenIds) -> FastGuardV3:
    if version != "v3":
        raise ValueError("The game speedups need cycle guard v3")
    return FastGuardV3(ids)


def own_guard(guard: Any, ids: ScreenIds) -> FastGuardV3:
    """A guard handed over at a start (a deep copy of the replay's): bound to ``ids``."""
    if not isinstance(guard, FastGuardV3):
        raise ValueError("The fast choice path needs its own cycle guard")
    guard.identify = ids
    return guard


def fast_core(model: Player, seed: str, guard: FastGuardV3, ids: ScreenIds) -> FastCore:
    return FastCore(model, seed, own_guard(guard, ids), ids)


def fast_replay_core(
    model: Player, guard: FastGuardV3, recorded: list[tuple[str, int]], ids: ScreenIds
) -> FastCore:
    """``replay_core`` on the fast path."""
    core = FastCore(model, "recorded-replay", own_guard(guard, ids), ids)
    core.chooser = ReplayChooser(
        model,
        "recorded-replay",
        guard,
        identify=ids,
        menu_digest=json_digest,
        recorded=tuple(recorded),
    )
    return core


def fast_pair_core(
    model: Player, job: dict[str, Any], guard: FastGuardV3, ids: ScreenIds
) -> FastCore:
    """``entity_game.branch_answer``'s core on the fast path."""
    core = FastCore(model, job["stream"], own_guard(guard, ids), ids)
    core.chooser = pair_chooser(model, job, guard, identify=ids, menu_digest=json_digest)
    return core


class EntityConverterBridge(JsonLines):
    """The shared-input converter v18, asked for answers without their audit evidence
    (``evidence: "digest"``). The model input, actions and binding are v17's exactly.

    ``evidence`` "none" (main-v31, converter v19): the same answers from a conversion that
    builds no evidence, for games that keep no record."""

    def __init__(
        self,
        root: Path,
        node: str,
        log: Path,
        converter: str = CONVERTER,
        evidence: str = "digest",
    ) -> None:
        if evidence not in ("digest", "none") or (evidence == "none") > (converter != CONVERTER):
            raise ValueError("Only converter v19 answers without evidence")
        self.evidence = evidence
        super().__init__(root, [node, str(root / "scripts" / converter)], log)

    def send(self, value: dict[str, Any]) -> None:
        if "command" not in value:
            value = {**value, "evidence": self.evidence}
        super().send(value)

    def project(
        self,
        snapshot: dict[str, Any],
        reads: list[dict[str, Any]],
        navigation: dict[str, Any] | None,
        deadline: float,
    ) -> dict[str, Any]:
        frame = super().project(snapshot, reads, navigation, deadline)
        digest = frame.get("evidence_digest")
        if self.evidence == "none":
            if digest is not None or any(key in frame for key in EVIDENCE_FIELDS):
                raise ValueError("The converter sent evidence it was not asked for")
            return frame
        if (
            any(key in frame for key in EVIDENCE_FIELDS)
            or not isinstance(digest, str)
            or len(digest) != 64
            or any(c not in "0123456789abcdef" for c in digest)
        ):
            raise ValueError("The converter did not send the evidence-digest answer")
        return frame
