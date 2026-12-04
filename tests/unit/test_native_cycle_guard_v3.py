"""Cycle guard v3: proven round trips are cut on menus without an exit control too."""

from __future__ import annotations

from typing import Any

import pytest

from spireshift.native_cycle_guard_v2 import CycleGuard
from spireshift.native_cycle_guard_v3 import CycleGuardV3, new_guard


def menu(kind: str, labels: list[tuple[str, str]], floor: int = 7) -> dict[str, Any]:
    return {
        "context": {"interaction": {"kind": kind}, "persistent": {"run": {"floor": floor}}},
        "candidates": [{"verb": verb, "label": label} for verb, label in labels],
    }


REST = menu(
    "rest_site",
    [("activate", "Discard Attack Potion"), ("activate", "Rest"), ("activate", "Smith")],
)
SMITH = menu("card_selection", [("cancel", "Cancel selection"), ("confirm", "Confirm Strike")])


def labels(public: dict[str, Any]) -> list[str]:
    return [c["label"] for c in public["candidates"]]


def smith_then_cancel(guard: CycleGuard, rest: dict[str, Any]) -> dict[str, Any]:
    """The traced loop: Smith, Cancel selection, back to the identical rest site."""
    effective, indices, _ = guard.view(rest)
    guard.advance(rest, indices[labels(effective).index("Smith")])
    guard.view(SMITH)
    guard.advance(SMITH, 0)
    return guard.view(rest)[0]


def test_v2_never_cuts_the_rest_site_loop_but_v3_does() -> None:
    assert labels(smith_then_cancel(CycleGuard(), REST)) == labels(REST)  # the traced bug
    assert labels(smith_then_cancel(CycleGuardV3(), REST)) == ["Discard Attack Potion", "Rest"]


def test_v3_may_leave_one_action_but_never_withholds_an_exit() -> None:
    bare = menu("rest_site", [("activate", "Rest"), ("activate", "Smith")])
    assert labels(smith_then_cancel(CycleGuardV3(), bare)) == ["Rest"]
    assert labels(smith_then_cancel(CycleGuardV3(minimum_left=2), bare)) == ["Rest", "Smith"]
    # The card list's Cancel is an exit: returning to it never withholds Cancel.
    guard = CycleGuardV3()
    smith_then_cancel(guard, REST)
    effective, _, _ = guard.view(SMITH)
    assert "Cancel selection" in labels(effective)


def test_v3_restores_the_full_menu_after_any_public_change() -> None:
    guard = CycleGuardV3()
    smith_then_cancel(guard, REST)
    later = menu("rest_site", [("activate", "Rest"), ("activate", "Smith")])  # potion discarded
    assert labels(guard.view(later)[0]) == ["Rest", "Smith"]


def test_new_guard_declares_versions() -> None:
    assert type(new_guard("v2")) is CycleGuard
    assert type(new_guard("v3")) is CycleGuardV3
    with pytest.raises(ValueError):
        new_guard("v9")
    with pytest.raises(ValueError):
        CycleGuardV3(minimum_left=0)
