"""Entity training starts only if the native inputs its guard pins are byte-for-byte
unchanged (``EntityTrainer.guards`` loads ``native_normalization_inputs_v2``, which checks
the whole chain of pinned implementation files). A change to one of those files stops the
next control or restart before it plays, so keep new code in new modules."""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CHAIN = (
    "native_qualified_learning_inputs_v2",
    "native_qualified_learning_inputs_v3",
    "native_qualified_learning_readiness_v2",
    "native_qualified_learning_inputs_v4",
    "native_capacity_inputs_v1",
    "native_capacity_inputs_v2",
    "native_normalization_inputs_v1",
    "native_normalization_inputs_v2",
)


@pytest.mark.parametrize("name", CHAIN)
def test_the_guarded_implementation_files_are_unchanged(name: str) -> None:
    module = importlib.import_module(f"spireshift.{name}")
    recipe = json.loads((ROOT / module.RECIPE).read_text())
    pinned, current = recipe["implementation"], module.implementation(ROOT)
    changed = sorted(k for k in {*pinned, *current} if pinned.get(k) != current.get(k))
    assert not changed, f"pinned files changed: {changed}"
