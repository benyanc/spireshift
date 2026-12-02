"""Cycle guard v3: also cut proven round trips on menus that have no exit control.

Evidence (main-v5 development round 40, ``trace --dev-capped``): 5 of 128 greedy
games looped Smith -> Cancel selection -> the identical rest-site input about
1,400 times each, until the 3,000-decision cap. v2 saw the identical input but
withholds only while an exit/decline control stays on offer, and a rest site
has none (Rest, Smith, potion discards). Sampled play leaves such a loop by
chance; greedy play never does.

V3 keeps every v2 safeguard except that one condition:

- Exit and decline controls are never withheld.
- Only an action the model took from this exact public input, which then came
  back to the identical input, is withheld, and only at that input. Any public
  change restores the full menu.
- Withholding happens only while at least ``minimum_left`` actions stay on offer
  (default 1). Below that the full menu is kept.

Every outcome behind a withheld action was offered on the identical sub-menu the
model already visited and left (for Smith: every upgrade, declined by Cancel).
With ``minimum_left=1`` a menu may come down to a single remaining action when
every other one is a proven round trip; that is the only way such a game moves on.
"""

from __future__ import annotations

from typing import Any

from spireshift.core.manifest import manifest_identifier
from spireshift.native_cycle_guard_v2 import CycleGuard, candidate_key, is_exit

CONTRACT = "native_a8_all_actions_effect_free_cycle_guard_v3"


class CycleGuardV3(CycleGuard):
    """Public-only memory of effect-free round trips, also on menus without an exit."""

    def __init__(self, minimum_left: int = 1) -> None:
        super().__init__()
        if minimum_left < 1:
            raise ValueError("At least one action must stay on offer")
        self.minimum_left = minimum_left

    def view(self, public: dict[str, Any]) -> tuple[dict[str, Any], list[int], bool]:
        state = manifest_identifier(public)
        if state in self.taken and self.current != state:
            self.withheld.setdefault(state, set()).update(self.taken[state])
        self.current = state
        candidates = public["candidates"]
        blocked = self.withheld.get(state, set())
        indices = [
            i for i, c in enumerate(candidates) if is_exit(c) or candidate_key(c) not in blocked
        ]
        if len(indices) < self.minimum_left:
            indices = list(range(len(candidates)))
        if len(indices) == len(candidates):
            return public, indices, False
        return {**public, "candidates": [candidates[i] for i in indices]}, indices, False


def new_guard(version: str) -> CycleGuard:
    """The declared guard for an entity episode: "v2" (default so far) or "v3"."""
    if version == "v2":
        return CycleGuard()
    if version == "v3":
        return CycleGuardV3()
    raise ValueError("Declare a known cycle guard")
