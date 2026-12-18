"""main-v9: own-run practice fights, value units and paired branches, and their plan."""

from __future__ import annotations

import copy
import gzip
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from spireshift.entity_game import (  # noqa: E402
    BranchAnswer,
    Switch,
    branch_answer,
    recorded_source,
)
from spireshift.entity_model import SIDE_TARGETS, model_identity, new_model  # noqa: E402
from spireshift.entity_policy import (  # noqa: E402
    Chooser,
    Core,
    EntityAnswer,
    Player,
    ReplayChooser,
    effective_digest,
    pair_weight,
    replay_core,
    sample,
)
from spireshift.entity_ppo import (  # noqa: E402
    Prepared,
    Settings,
    branch_credit,
    fit,
    level_weights,
    prepare,
    value_check,
    value_function,
)
from spireshift.entity_sources import (  # noqa: E402
    BRANCH_KINDS,
    fight_starts,
    frame_offsets,
    load_sources,
    make_start,
    save_sources,
    select_sources,
)
from spireshift.native_cycle_guard_v3 import new_guard  # noqa: E402
from spireshift.native_win4_plan import AnswerPolicy  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from test_entity_learning import (  # noqa: E402
    SMALL,
    combat,
    episode_from,
    fake_trainer,
    frame,
    receipt,
)


def menu(kind: str, floor: int, act: int = 1) -> dict[str, Any]:
    """A menu outside fights with two answers (a card reward by default)."""
    public = combat(60, 0, 0, floor=floor)
    public["context"]["interaction"] = {"kind": kind, "content": {}}
    public["context"]["persistent"]["run"]["act"] = act
    public["context"]["reads"] = []
    public["candidates"] = [
        {"verb": "activate", "label": "Take Pommel Strike", "arguments": [], "subject": None},
        {"verb": "activate", "label": "Skip", "arguments": [], "subject": None},
    ]
    return public


def fight(hp: int, floor: int, encounter: str, act: int = 1) -> dict[str, Any]:
    public = combat(hp, 30, 6, floor=floor)
    public["context"]["interaction"]["content"]["context"]["encounter_type"] = encounter
    public["context"]["persistent"]["run"]["act"] = act
    return public


def script(act: int = 1) -> list[tuple[dict[str, Any], bool]]:
    """A short recorded run: reward, map, elite fight, reward, boss fight, reward."""
    return [
        (menu("card_reward_selection", 1, act), False),
        (menu("map_navigation", 2, act), False),
        (fight(70, 3, "elite", act), True),
        (fight(64, 3, "elite", act), True),
        (menu("card_reward_selection", 4, act), False),
        (menu("rest_site", 5, act), False),
        (fight(60, 6, "boss", act), True),
        (fight(52, 6, "boss", act), True),
        (menu("card_reward_selection", 7, act), False),
    ]


def drive(policy: Any, frames: list[tuple[dict[str, Any], bool]]) -> list[int]:
    """Feed public menus to a policy as the game would, returning the chosen indices."""
    chosen = []
    for n, (public, fighting) in enumerate(frames):
        f = frame(public, n)
        choice = policy.choose(f)
        player = policy.player if isinstance(policy, Switch) else policy
        if isinstance(player, EntityAnswer):
            player.facts.setdefault("in_fight", fighting)
        policy.acknowledge(receipt(f, choice, n))
        chosen.append(choice["action_index"])
    return chosen


def recorded_run(player: Player, seed: str = "W1", act: int = 1) -> dict[str, Any]:
    answer = EntityAnswer(Core(player, f"{seed}|run", new_guard("v3")))
    drive(answer, script(act))
    episode = episode_from(answer, "died", kind="run")
    return {**episode, "seed": seed, "tag": f"r0001-run-{seed}"}


def test_a_recorded_run_replays_exactly_and_a_changed_menu_is_refused() -> None:
    player = Player(new_model(SMALL, 21))
    run = recorded_run(player)
    recorded = [(effective_digest(b), a) for s in run["steps"] for b, a in s["factors"]]
    original = EntityAnswer(Core(player, "W1|run", new_guard("v3")))
    replay = AnswerPolicy(replay_core(player, new_guard("v3"), recorded))  # type: ignore[arg-type]
    assert drive(replay, script()) == drive(original, script())
    chooser = replay.core.chooser
    assert isinstance(chooser, ReplayChooser) and chooser.position == len(recorded)
    # The guard remembers exactly what the recorded game's guard remembered.
    assert vars(chooser.navigation) == vars(original.core.chooser.navigation)
    changed = script()
    changed[3] = (fight(1, 3, "elite"), True)
    with pytest.raises(ValueError, match="differs from the recorded game"):
        drive(AnswerPolicy(replay_core(player, new_guard("v3"), recorded)), changed)


def test_own_practice_starts_at_the_fight_and_the_player_owns_every_later_choice() -> None:
    player = Player(new_model(SMALL, 22))
    run = recorded_run(player)
    boss = [t for t in fight_starts(run) if run["steps"][t]["facts"]["encounter"] == "boss"]
    assert fight_starts(run) == [2, 6] and boss == [6]
    start = make_start(run, 6, type="boss")
    assert start["index"] == frame_offsets(run)[6] == 6 and len(start["recorded"]) == 6
    job = {"start": start, "cycle_guard": "v3"}
    switch = Switch(
        recorded_source(player, job),
        start,
        lambda guard: EntityAnswer(Core(player, "practice", guard)),
    )
    drive(switch, script())
    assert switch.player is not None and len(switch.player.steps) == 3
    assert [s.facts["kind"] for s in switch.player.steps][:2] == ["combat_turn"] * 2
    # A start whose menu differs from the recorded one is refused before the player starts.
    bad = {**start, "effective_digest": "0" * 24}
    switch = Switch(recorded_source(player, {**job, "start": bad}), bad, lambda g: None)
    with pytest.raises(ValueError, match="differs from the recorded game"):
        drive(switch, script())


def branch_job(pair: str, side: int) -> dict[str, Any]:
    return {
        "stream": f"{pair}-x{side}",
        "pair_streams": [f"{pair}-x0", f"{pair}-x1"],
        "common_stream": f"{pair}-common",
        "branch": {"pair": pair, "side": side},
    }


def test_branches_draw_two_different_first_answers_then_share_draws() -> None:
    player = Player(new_model(SMALL, 23))
    for pair in ("a", "b", "c", "d"):
        answers: list[BranchAnswer] = []
        for side in range(2):
            branch = branch_answer(player, branch_job(pair, side), new_guard("v3"))
            drive(branch, script()[:3])
            chooser = branch.core.chooser
            assert isinstance(chooser, Chooser) and chooser.seed == f"{pair}-common"
            assert chooser.draws == 2  # two later answers, both from the shared stream
            assert branch.weight is not None and 0 < branch.weight <= 0.5
            answers.append(branch)
        first = [a.steps[0].factors[0][1] for a in answers]
        assert first[0] != first[1]  # drawn without replacement
        # Side 0's answer is exactly what an independent draw from its stream gives.
        alone = BranchAnswer(Core(player, f"{pair}-x0", new_guard("v3")), "other")
        drive(alone, script()[:1])
        assert alone.steps[0].factors[0][1] == first[0]
        # Same model, same menus after the first answer: the shared draws agree.
        later = [[s.factors[0][1] for s in a.steps[1:]] for a in answers]
        assert later[0] == later[1]


def test_pair_credit_is_an_unbiased_policy_gradient() -> None:
    probabilities = [0.7, 0.2, 0.08, 0.02]
    logs = [math.log(p) for p in probabilities]
    results = [1.0, -2.0, 3.5, 0.25]
    n = len(logs)
    # The true gradient of sum_a pi(a) R(a) with respect to the logits.
    mean = math.fsum(p * r for p, r in zip(probabilities, results, strict=True))
    truth = [probabilities[j] * (results[j] - mean) for j in range(n)]
    # The expected pair update over every ordered draw without replacement.
    expected = [0.0] * n
    for a in range(n):
        for b in range(n):
            if a == b:
                continue
            chance = probabilities[a] * probabilities[b] / (1 - probabilities[a])
            w = pair_weight(logs, a, b)
            for side, other in ((a, b), (b, a)):
                advantage = w * (results[side] - results[other])
                for j in range(n):  # d log pi(side) / d logit j
                    expected[j] += chance * advantage * ((j == side) - probabilities[j])
    for got, want in zip(expected, truth, strict=True):
        assert math.isclose(got, want, abs_tol=1e-12)
    # The sampler draws two different answers with the declared probabilities.
    rng = random.Random(5)
    counts = [[0] * n for _ in range(n)]
    trials = 40_000
    for _ in range(trials):
        first = sample(logs, rng.random())
        second = sample(logs, rng.random(), excluded=first)
        counts[first][second] += 1
    for a in range(n):
        for b in range(n):
            chance = 0.0 if a == b else probabilities[a] * probabilities[b] / (1 - probabilities[a])
            assert abs(counts[a][b] / trials - chance) < 0.01


def test_sources_follow_the_declared_counts_with_shortfalls_recorded(tmp_path: Path) -> None:
    player = Player(new_model(SMALL, 24))
    runs = [recorded_run(player, f"W{i}", act=1 + i % 2) for i in range(4)]
    runs.append({**runs[0], "status": "failed"})  # never a source
    plan = {
        "own_fight_starts": {"boss": {"1": 1, "2": 5}, "elite": {"1": 2}},
        "branch_points": {"card_reward_selection": 3, "rest_site": 9},
    }
    first = select_sources(runs, plan, random.Random("s"), 7)
    again = select_sources(runs, plan, random.Random("s"), 7)
    assert first == again
    fights = first["own_fights"]
    assert [(f["type"], f["act"]) for f in fights] == [("boss", 1), ("boss", 2), ("boss", 2)] + [
        ("elite", 1)
    ] * 2
    assert first["shortfall"] == {"boss:act2": 3, "branch:rest_site": 5}
    assert (
        sorted(b["kind"] for b in first["branches"])
        == ["card_reward_selection"] * 3 + ["rest_site"] * 4
    )
    assert first["games"] == 4  # the failed game is never a source
    save_sources(tmp_path, first)
    assert load_sources(tmp_path, 8) == first and load_sources(tmp_path, 7) is None
    raw = json.loads(gzip.decompress((tmp_path / "r0007.json.gz").read_bytes()))
    assert raw["schema_version"] == "entity-own-sources-v1"
    assert set(BRANCH_KINDS) >= {"card_reward_selection", "rest_site", "shop_inventory"}


def branch_episode(player: Player, side: int, pair: str, status: str) -> dict[str, Any]:
    branch = branch_answer(player, branch_job(pair, side), new_guard("v3"))
    drive(branch, script()[4:8])
    episode = episode_from(branch, status, kind="branch")
    episode["steps"] = episode["steps"][:1] + [{"facts": s["facts"]} for s in episode["steps"][1:]]
    return {**episode, "branch": {"pair": pair, "side": side, "weight": branch.weight}}


def test_branch_credit_compares_the_two_sides_and_nothing_else() -> None:
    player = Player(new_model(SMALL, 25))
    pair = 3
    episodes = [branch_episode(player, s, f"p{i}", "horizon") for i in range(pair) for s in (0, 1)]
    episodes.append(branch_episode(player, 0, "lonely", "died"))  # its pair failed
    report: dict[str, Any] = {}
    settings = Settings(credit="two_level", branch_share=0.1)
    steps = prepare(episodes, lambda items: [0.25] * len(items), settings, report=report)
    assert report["pairs"] == pair + 1 and report["missing_side"] == 1
    assert report["compared"] == pair and report["same_answer"] == 0
    assert len(steps) == 2 * pair
    for x, y in zip(steps[::2], steps[1::2], strict=True):
        assert x.branch and y.branch and x.big_picture
        assert x.advantage == -y.advantage
        assert x.value_mask == y.value_mask == 0.0 and x.auxiliary_mask == [0.0] * SIDE_TARGETS
    # Each side's result: its declared rewards plus the judge's value after the boss.
    side = episodes[0]
    from spireshift.entity_ppo import episode_rewards

    facts = {"floor": 4, "hp": 50, "max_hp": 80, "in_fight": False, "kind": "reward_claim"}
    result = math.fsum(episode_rewards(side, facts)) + 0.25
    other = math.fsum(episode_rewards(episodes[1], facts)) + 0.25
    prepared = branch_credit(
        [([Prepared([], 0.0, 0.0)], e, facts, i) for i, e in enumerate(episodes[:2])],
        {0: 0.25, 1: 0.25},
        settings,
    )
    a, b = prepared
    weight = side["branch"]["weight"]
    assert weight == episodes[1]["branch"]["weight"]  # both sides computed the same pair
    assert math.isclose(a.advantage, weight * (result - other), abs_tol=1e-12)
    assert b.advantage == -a.advantage
    # A draw that was not made as a pair (no weight recorded) carries no credit.
    plain = {**side, "branch": {"pair": "p0", "side": 0}}
    none = branch_credit([([Prepared([], 0.0, 0.0)], plain, facts, 0)], {0: 0.25}, settings)
    assert none == []


def test_value_scale_multiplies_credit_and_the_head_conversion_keeps_predictions() -> None:
    player = Player(new_model(SMALL, 26))
    run = recorded_run(player)
    for step in run["steps"]:
        step["value"] = 0.0
    zero = lambda items: [0.0] * len(items)  # noqa: E731
    plain = prepare([run], zero, Settings(credit="two_level"))
    scaled = prepare([run], zero, Settings(credit="two_level", value_scale=10.0))
    for a, b in zip(plain, scaled, strict=True):
        assert math.isclose(10 * a.advantage, b.advantage, rel_tol=1e-12, abs_tol=1e-15)
    from spireshift.entity_model import collate
    from spireshift.entity_training import convert_value_head, value_conversion

    model = new_model(SMALL, 27)
    model.eval()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    batch = collate([player.encode(menu("rest_site", 3))])
    logits, values = model(batch)
    (values.sum() + logits[0, 0]).backward()
    optimizer.step()
    logits, before = model(batch)
    last = model.values[-1]
    moments = {k: v[0].clone() for k, v in optimizer.state[last.weight].items() if k != "step"}
    convert_value_head(model, optimizer, 10.0)
    after_logits, after = model(batch)
    assert torch.allclose(after[:, 0], 10 * before[:, 0], atol=1e-5)
    assert torch.equal(after[:, 1:], before[:, 1:]) and torch.equal(after_logits, logits)
    state = optimizer.state[last.weight]
    assert torch.allclose(state["exp_avg"][0], 10 * moments["exp_avg"])
    assert torch.allclose(state["exp_avg_sq"][0], 100 * moments["exp_avg_sq"])
    assert value_conversion({"value_scale": 1.0}, Settings(value_scale=10.0)) == {
        "from_scale": 1.0,
        "to_scale": 10.0,
        "factor": 10.0,
    }
    assert value_conversion({}, Settings()) is None


def test_without_branches_weights_and_value_terms_are_the_v8_ones() -> None:
    settings = Settings(credit="two_level", run_share=0.5)
    chunk = [Prepared([], 0.0, 0.0, big_picture=i % 3 == 0) for i in range(10)]
    big = sum(s.big_picture for s in chunk)
    expected = [0.5 / big if s.big_picture else 0.5 / (10 - big) for s in chunk]
    assert level_weights(chunk, settings) == expected
    weighted = copy.deepcopy(chunk)
    weighted[0].weight = 9.0
    shares = level_weights(weighted, settings)
    assert shares is not None and math.isclose(sum(shares), 1.0)
    assert math.isclose(sum(w for w, s in zip(shares, weighted, strict=True) if s.big_picture), 0.5)
    for s, target in zip(chunk, range(10), strict=True):
        s.target, s.behavior_value = float(target), float(target) + (0.5 if target % 2 else -0.5)
    checked = value_check(chunk)
    assert set(checked) == {"big_picture", "fight"}
    assert checked["fight"]["value_rmse"] == 0.5


def test_fit_gives_branch_decisions_their_declared_share() -> None:
    model = new_model(SMALL, 28)
    player = Player(model)
    runs = [recorded_run(player, f"W{i}") for i in range(3)]
    pairs = [branch_episode(player, s, f"p{i}", "horizon") for i in range(6) for s in (0, 1)]
    settings = Settings(credit="two_level", branch_share=0.1, minibatch_steps=8)
    steps = prepare(runs + pairs, value_function(model, torch.device("cpu")), settings)
    paired = [s for s in steps if s.branch]
    assert len(paired) == 12
    ema = new_model(SMALL, 28)
    ema.load_state_dict(model.state_dict())
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    before = model_identity(model)
    work = fit(model, ema, optimizer, steps, settings, torch.device("cpu"), seed=3)
    ordinary = sum(s.big_picture and not s.branch for s in steps)
    assert work["branch"]["steps"] == len(paired)
    expected = min(64.0, 0.1 / 0.9 * ordinary / len(paired))
    assert math.isclose(work["branch"]["weight_multiplier"], round(expected, 3))
    assert math.isclose(work["branch"]["share_of_big_picture_loss"], 0.1, abs_tol=1e-3)
    assert "big_picture" in work["value_check"] and model_identity(model) != before


def own_game(job: dict[str, Any], module: Any, model_id: str) -> dict[str, Any]:
    """Offline stand-ins for the three job kinds, played by the real player and guard."""
    player = Player(module)
    common = {
        "tag": job["tag"],
        "seed": job["seed"],
        "stream": job["stream"],
        "model_id": model_id,
        "fights": [],
        "rest_sites": {},
        "choices": {"card_reward_offered": 2, "card_reward_skipped": 1},
        "completed_acts": 0,
        "seconds": 0.5,
        "timing": {},
        "prefix_decisions": 0,
    }
    if job["kind"] == "run":
        answer = EntityAnswer(Core(player, job["stream"], new_guard(job["cycle_guard"])))
        drive(answer, script(act=1 + int(job["seed"][-1]) % 2))
        return {**episode_from(answer, "died", kind="run"), **common, "decisions": 9}
    start = job["start"]
    replayed = script(act=start["act"])
    if job["kind"] == "own_fight":
        switch = Switch(
            recorded_source(player, job),
            start,
            lambda g: EntityAnswer(Core(player, job["stream"], g)),
        )
        drive(switch, replayed[: start["index"] + 2])
        assert switch.player is not None
        return {**episode_from(switch.player, "fight_won"), **common, "decisions": 2}
    assert job["kind"] == "branch"
    switch = Switch(recorded_source(player, job), start, lambda g: branch_answer(player, job, g))
    drive(switch, replayed)
    branched = switch.player
    assert isinstance(branched, BranchAnswer) and branched.weight is not None
    episode = episode_from(branched, "horizon", kind="branch")
    episode["steps"] = episode["steps"][:1] + [{"facts": s["facts"]} for s in episode["steps"][1:]]
    branch = {**job["branch"], "weight": branched.weight}
    return {**episode, **common, "branch": branch, "decisions": 3}


def test_rounds_add_own_practice_and_branches_on_top_of_full_runs(
    tmp_path: Path, monkeypatch: Any
) -> None:
    from spireshift import entity_game
    from spireshift.entity_model import EntityPolicy, ModelConfig

    trainer = fake_trainer(
        tmp_path,
        monkeypatch,
        rounds=3,
        overlap=True,
        own_fight_starts={"boss": {"1": 1, "2": 1}, "elite": {"1": 1}},
        own_fight_attempts={"boss": 2, "elite": 1},
        branch_points={"card_reward_selection": 2, "rest_site": 1},
        ppo={"minibatch_steps": 8, "decoupled": True, "credit": "two_level", "branch_share": 0.1},
    )
    played: list[str] = []

    def game(job: dict[str, Any]) -> dict[str, Any]:
        saved = torch.load(job["model_path"], weights_only=False)
        module = EntityPolicy(ModelConfig(**saved["config"]))
        module.load_state_dict(saved["weights"])
        played.append(job["kind"])
        return own_game(job, module, saved["model_id"])

    monkeypatch.setattr(entity_game, "episode", game)
    progress = trainer.train()
    rounds = progress["rounds"]
    assert [r["runs"]["games"] for r in rounds] == [3, 3, 3]  # full runs never crowded out
    assert rounds[0]["sources_played"] is None  # nothing earlier to practice from
    assert rounds[0]["own_fights"] == {} and rounds[0]["branches"]["games"] is None
    for r in rounds[1:]:
        assert r["sources_played"]["from_round"] == r["round"] - 1
        assert r["own_fights"]["boss"] == {
            "act1": {"fights": 2, "failed": 0, "won": 2},
            "act2": {"fights": 2, "failed": 0, "won": 2},
        }
        assert r["branches"]["games"]["games"] == 6 and r["branches"]["pairs"] == 3
        assert r["branches"]["compared"] == 3 and r["branches"]["same_answer"] == 0
        assert set(r["seconds_by_kind"]) == {"run", "own_fight", "branch"}
        assert r["runs"]["deck"]["card_reward_skip_rate"] == 0.5
        assert "big_picture" in r["fit"]["value_check"]
    assert all(r["sources_taken"]["own_fights"] == 3 for r in rounds)
    assert played.count("run") == 9 and played.count("own_fight") == 10
    assert played.count("branch") == 12
    assert sorted(p.name for p in (tmp_path / "area" / "sources").iterdir()) == [
        "r0001.json.gz",
        "r0002.json.gz",
        "r0003.json.gz",
    ]


def test_main_v9_is_main_v8_with_the_three_switches() -> None:
    from spireshift.entity_training import PLANS

    v8, v9 = PLANS["main-v8"], PLANS["main-v9"]
    different = {k for k in set(v8) | set(v9) if v8.get(k) != v9.get(k)}
    assert different == {
        "area",
        "train_prefix",
        "continue_from",
        "fight_starts",
        "own_fight_starts",
        "own_fight_attempts",
        "branch_points",
        "ppo",
    }
    assert v9["continue_from"] == {**v8["continue_from"], "area": v8["area"]}
    assert v9["fight_starts"] == {}
    assert {k: v for k, v in v9["ppo"].items() if v8["ppo"].get(k) != v} == {
        "value_scale": 10.0,
        "branch_share": 0.1,
    }
    assert v9["branch_points"] == BRANCH_KINDS and sum(BRANCH_KINDS.values()) == 32
    prefixes = [p["train_prefix"] for p in PLANS.values()]
    assert len(prefixes) == len(set(prefixes))
    Settings(**v9["ppo"])  # every switch is a declared setting


def test_round_and_test_lines_show_when_they_finished() -> None:
    import time

    from spireshift.entity_training import clock, round_line, test_banner, test_line

    at = time.mktime((2026, 12, 4, 21, 3, 0, 0, 0, -1))
    entry = {"round": 61, "runs": {"mean_floor": 23.4}, "finished_at": at}
    line = round_line({**entry, "round_interval_seconds": 1500.0})
    assert list(line)[:3] == ["round", "finished", "next_round_about"]
    assert line["finished"] == clock(at) and line["finished"].startswith("2026-12-04 21:03")
    assert line["next_round_about"].startswith("2026-12-04 21:28")
    assert "finished_at" not in line
    assert round_line({"round": 1, "runs": {}})["finished"] is None  # older records
    development = {"round": 60, "games": 128, "finished_at": at}
    assert test_line(development)["finished"] == clock(at)
    assert "[2026-12-04 21:03" in test_banner(development)
