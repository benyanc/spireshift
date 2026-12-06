"""main-v11: larger minibatches, a separate value network, split entropy, game build
v64 and a Trial-safe replay identity."""

from __future__ import annotations

import hashlib
import json
import sys
import zlib
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from spireshift.entity_model import new_model  # noqa: E402
from spireshift.entity_policy import Player, effective_digest, pack  # noqa: E402
from spireshift.entity_ppo import (  # noqa: E402
    Settings,
    fit,
    minibatch,
    prepare,
    value_function,
)
from spireshift.entity_training import (  # noqa: E402
    ADAPTER_V3,
    GAME_BUILD_V64,
    PLANS,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from test_entity_learning import SMALL, fake_trainer  # noqa: E402
from test_entity_v9 import recorded_run  # noqa: E402


def test_main_v11_is_main_v10_with_bigger_steps_a_critic_split_entropy_and_build_v64() -> None:
    v10, v11 = PLANS["main-v10"], PLANS["main-v11"]
    different = {k for k in set(v10) | set(v11) if v10.get(k) != v11.get(k)}
    assert different == {
        "area",
        "train_prefix",
        "continue_from",
        "runs_per_round",
        "game_build",
        "adapter",
        "ppo",
    }
    assert v11["continue_from"] == {"area": "artifacts/entity-learning/main-v10", "round": "latest"}
    assert v11["runs_per_round"] == v11["max_runs_per_round"] == 384
    assert (v11["game_build"], v11["adapter"]) == (GAME_BUILD_V64, ADAPTER_V3)
    # main-v10 inherited main-v8's schedule (3.75e-5); main-v11 sets its own rate.
    assert (
        v10["continue_from"]["inherit_schedule"] and "inherit_schedule" not in v11["continue_from"]
    )
    assert v11["ppo"]["learning_rate"] == 1.5e-4
    assert {k: v for k, v in v11["ppo"].items() if v10["ppo"].get(k) != v} == {
        "minibatch_steps": 4096,
        "ema_decay": 0.92,
        "fight_entropy": 0.003,
        "separate_critic": True,
    }
    # The learning rate grows with the square root of the batch; the test-weights
    # average keeps about the same share of a round (0.995 over 16x the updates).
    assert v11["ppo"]["learning_rate"] == pytest.approx(3.75e-5 * (4096 / 256) ** 0.5)
    assert pytest.approx(v11["ppo"]["ema_decay"], abs=0.005) == 0.995**16
    control = PLANS["control-v11"]
    assert control["ppo"] == v11["ppo"]
    assert (control["game_build"], control["adapter"]) == (GAME_BUILD_V64, ADAPTER_V3)
    assert control["continue_from"] == v11["continue_from"]
    prefixes = [p["train_prefix"] for p in PLANS.values()]
    assert len(prefixes) == len(set(prefixes))
    Settings(**v11["ppo"])


def trial_menu(entrant: int, accept: str = "Accept") -> dict[str, Any]:
    text = f"“Entrant {entrant}, you are the DECIDER for today's Trial.”"
    option = {
        "text_key": "TRIAL.pages.INITIAL.options.ACCEPT",
        "variables": {"EntrantNumber": entrant},
    }
    return {
        "context": {
            "interaction": {
                "prompt": text,
                "content": {
                    "context": {"event_id": "TRIAL"},
                    "surface": {"description": text, "options": [option]},
                },
            },
            "referents": [{"properties": option}],
        },
        "candidates": [{"label": accept, "subject": {"properties": option}}],
    }


def test_trial_entrant_number_does_not_change_the_replay_identity() -> None:
    first, second = effective_digest(pack(trial_menu(261))), effective_digest(pack(trial_menu(904)))
    assert first == second
    # Anything else in a Trial menu still counts.
    assert effective_digest(pack(trial_menu(261, "Reject"))) != first

    # Other menus keep exactly the old identity: the hash of their packed bytes.
    def other(entrant: int) -> dict[str, Any]:
        menu = trial_menu(entrant)
        menu["context"]["interaction"]["content"]["context"]["event_id"] = "OTHER"
        return menu

    blob = pack(other(261))
    assert effective_digest(blob) == hashlib.sha256(zlib.decompress(blob)).hexdigest()[:24]
    assert effective_digest(blob) != effective_digest(pack(other(905)))
    # The player's own input is never changed by the mask.
    menu = trial_menu(261)
    effective_digest(pack(menu))
    assert menu["candidates"][0]["subject"]["properties"]["variables"]["EntrantNumber"] == 261
    assert json.dumps(menu).count("Entrant 261") == 2


def test_fight_steps_get_their_own_entropy_weight() -> None:
    model = new_model(SMALL, 41)
    steps = prepare(
        [recorded_run(Player(model))],
        value_function(model, torch.device("cpu")),
        Settings(credit="two_level"),
    )
    assert {s.big_picture for s in steps} == {True, False}
    split = Settings(credit="two_level", entropy=0.01, fight_entropy=0.003)
    scale = {True: (0.0, 1.0), False: (0.0, 1.0)}
    batch = minibatch(steps, split, scale, True)
    assert batch.entropy_weight is not None
    assert batch.entropy_weight.tolist() == pytest.approx(
        [0.01 if s.big_picture else 0.003 for s in steps]
    )
    assert minibatch(steps, Settings(credit="two_level"), scale, True).entropy_weight is None


def test_a_separate_critic_learns_values_and_the_player_learns_only_the_policy() -> None:
    model = new_model(SMALL, 42)
    runs = [recorded_run(Player(model), f"W{i}") for i in range(3)]
    settings = Settings(
        credit="two_level", minibatch_steps=64, separate_critic=True, fight_entropy=0.003
    )
    critic = new_model(SMALL, 43)
    # Step values come from the critic when a round is prepared, not from the recording.
    steps = prepare(runs, lambda items: [0.25] * len(items), settings)
    assert {s.behavior_value for s in steps} == {0.25}
    steps = prepare(runs, value_function(critic, torch.device("cpu")), settings)
    ema = new_model(SMALL, 42)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    critic_before = {k: v.clone() for k, v in critic.state_dict().items()}
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    critic_optimizer = torch.optim.AdamW(critic.parameters(), lr=1e-3)
    with pytest.raises(ValueError, match="separate critic"):
        fit(model, ema, optimizer, steps, settings, torch.device("cpu"), seed=1)
    work = fit(
        model,
        ema,
        optimizer,
        steps,
        settings,
        torch.device("cpu"),
        seed=1,
        critic=critic,
        critic_optimizer=critic_optimizer,
    )
    assert work["critic"] == "separate" and work["fight_entropy"] == 0.003

    def moved(old: dict[str, Any], new: dict[str, Any], prefix: str) -> bool:
        return any(not torch.equal(old[k], new[k]) for k in old if k.startswith(prefix))

    after, critic_after = model.state_dict(), critic.state_dict()
    assert moved(before, after, "policy.") and moved(before, after, "encoder.")
    assert not moved(before, after, "values.")  # the player's value outputs get no gradient
    assert moved(critic_before, critic_after, "values.") and moved(
        critic_before, critic_after, "encoder."
    )
    assert not moved(critic_before, critic_after, "policy.")


def test_rounds_save_and_resume_the_critic(tmp_path: Path, monkeypatch: Any) -> None:
    ppo = {
        "minibatch_steps": 8,
        "decoupled": True,
        "credit": "two_level",
        "separate_critic": True,
        "fight_entropy": 0.003,
    }
    trainer = fake_trainer(tmp_path, monkeypatch, rounds=2, overlap=True, ppo=ppo)
    progress = trainer.train()
    assert all(r["fit"]["critic"] == "separate" for r in progress["rounds"])
    state = torch.load(tmp_path / "area/trainer-state.pt", weights_only=False)
    assert set(state) >= {"critic", "critic_optimizer"}
    # The critic starts as a copy of the playing network and has moved away from it.
    assert progress["critic"]["start_id"]
    assert any(not torch.equal(state["critic"][k], state["model"][k]) for k in state["model"])
    saved_critic = state["critic"]
    trainer = fake_trainer(tmp_path, monkeypatch, rounds=3, overlap=True, ppo=ppo)
    seen: list[Any] = []
    from spireshift.entity_ppo import fit as real_fit

    def recording_fit(*args: Any, **kwargs: Any) -> dict[str, Any]:
        critic = kwargs["critic"]
        seen.append({k: v.detach().cpu().clone() for k, v in critic.state_dict().items()})
        return real_fit(*args, **kwargs)

    monkeypatch.setattr("spireshift.entity_training.fit", recording_fit)
    progress = trainer.train()
    assert len(progress["rounds"]) == 3 and len(seen) == 1
    assert all(torch.equal(seen[0][k], saved_critic[k]) for k in saved_critic)
