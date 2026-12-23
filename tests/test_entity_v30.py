"""Fixes prepared for main-v30: game build v67 (the host's queue is safe for two threads),
and that going back to the critic's best weights restores the whole optimizer state."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from spireshift import entity_adapter, entity_game_build  # noqa: E402
from spireshift.entity_model import new_model  # noqa: E402
from spireshift.entity_policy import Player  # noqa: E402
from spireshift.entity_ppo import Settings, fit_critic, prepare, value_function  # noqa: E402
from spireshift.entity_training import (  # noqa: E402
    ADAPTER_V6,
    GAME_BUILD_V66,
    GAME_BUILD_V67,
    PLANS,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from test_entity_learning import SMALL  # noqa: E402
from test_entity_v9 import recorded_run  # noqa: E402


def test_game_build_v67_declares_the_queue_lock_on_top_of_v66() -> None:
    spec = entity_game_build.SPECS[entity_game_build.QUEUE_PATCH]
    assert spec["patches"] == (
        *entity_game_build.SPECS[entity_game_build.PARASOL_PATCH]["patches"],
        entity_game_build.QUEUE_PATCH,
    )
    doc = entity_game_build.declaration(ROOT, GAME_BUILD_V67)  # checks the patch bytes
    earlier = entity_game_build.declaration(ROOT, GAME_BUILD_V66)
    assert doc["replaces"] == earlier["replaces"] and doc["build"]["report_id"]
    assert doc["build"]["report"] == spec["workspace"] + "/report.json"
    adapter = entity_adapter.declaration(ROOT, ADAPTER_V6)
    assert adapter["build"]["report"] == entity_adapter.WORKSPACE_V6 + "/report.json"
    assert adapter["build"]["report_id"]


def test_the_queue_lock_changes_only_the_queue_class() -> None:
    patch = (ROOT / entity_game_build.QUEUE_PATCH).read_text().splitlines()
    files = {line[6:] for line in patch if line.startswith(("--- a/", "+++ b/"))}
    assert files == {"src/Sts2Headless/RunSimulator.cs"}
    removed = [x for x in patch if x.startswith("-") and not x.startswith("---")]
    added = [x for x in patch if x.startswith("+") and not x.startswith("+++")]
    # Every step on the shared queue goes through the locked TryDequeue, Enqueue or Clear.
    assert any("_queue.Dequeue()" in x for x in removed)
    assert not any("_queue.Dequeue()" in x or "_queue.Count" in x for x in added)
    # Nothing outside the queue class is touched: its hunks end before line 160.
    starts = [int(x.split("+")[1].split(",")[0]) for x in patch if x.startswith("@@")]
    assert max(starts) < 160


def test_rejected_critic_updates_leave_no_trace_in_a_used_optimizer() -> None:
    """The optimizer comes from earlier rounds with its averages and step counts, and gets
    exactly those back when none of this round's updates helped."""
    model = new_model(SMALL, 51)
    runs = [recorded_run(Player(model), f"W{i}") for i in range(4)]
    settings = Settings(
        **{
            **PLANS["main-v17"]["ppo"],
            "minibatch_steps": 8,
            "decoupled": False,
            "critic_epochs": 3,
            "critic_patience": 1,
        }
    )
    critic, cpu = new_model(SMALL, 52), torch.device("cpu")
    steps = prepare(runs, value_function(critic, cpu), settings)
    held = [s for s in steps if s.episode == 3 and s.big_picture]
    train = [s for s in steps if s.episode != 3]
    optimizer = torch.optim.AdamW(critic.parameters(), lr=1e-4)
    for p in critic.parameters():
        p.grad = torch.ones_like(p)
    optimizer.step()
    for group in optimizer.param_groups:
        group["lr"] = 3.0  # every update now makes the held-back error worse
    weights = copy.deepcopy(critic.state_dict())
    state = copy.deepcopy(optimizer.state_dict()["state"])
    work = fit_critic(critic, optimizer, train, held, settings, cpu, seed=1)
    assert work["updates"] > 0 and work["holdout_mse_best"] == work["holdout_mse_before"]
    assert all(torch.equal(weights[k], v) for k, v in critic.state_dict().items())
    after = optimizer.state_dict()["state"]
    assert after.keys() == state.keys() and state
    for key, held_state in state.items():
        assert set(held_state) == {"step", "exp_avg", "exp_avg_sq"} == set(after[key])
        assert all(torch.equal(held_state[name], after[key][name]) for name in held_state)
