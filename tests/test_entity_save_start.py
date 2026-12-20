"""Side games started from room-entry saves (entity_save_start)."""

from __future__ import annotations

import json
import time
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any

import pytest

from spireshift import entity_save_start as ss
from spireshift.entity_sources import make_start


def step(kind: str, factors: int = 1) -> dict[str, Any]:
    return {"facts": {"kind": kind}, "factors": [("x", 0)] * factors}


def test_map_row_is_the_last_map_screen_before_the_step() -> None:
    episode = {
        "steps": [
            step("event_option"),
            step("map_navigation"),
            step("combat_turn", 3),
            step("card_reward_selection"),
            step("map_navigation", 2),
            step("rest_site"),
        ]
    }
    assert ss.map_row(episode, 0) is None  # nothing before the first room
    assert ss.map_row(episode, 1) is None
    assert ss.map_row(episode, 2) == 1  # frame index of the map screen
    assert ss.map_row(episode, 3) == 1
    assert ss.map_row(episode, 4) == 1
    assert ss.map_row(episode, 5) is None  # a map step with two answer factors


def test_make_start_names_its_map_row() -> None:
    from spireshift.entity_policy import pack

    menu = {"candidates": [{"label": "a"}]}
    episode = {
        "seed": "S",
        "tag": "t",
        "steps": [
            {"facts": {"kind": "map_navigation"}, "factors": [(pack(menu), 0)]},
            {"facts": {"kind": "combat_turn"}, "factors": [(pack(menu), 0)]},
        ],
    }
    assert make_start(episode, 1)["map_row"] == 0
    assert make_start(episode, 0)["map_row"] is None


def test_entry_save_adds_the_chosen_point_and_clears_the_finished_room() -> None:
    saved = json.dumps(
        {
            "visited_map_coords": [{"col": 1, "row": 0}],
            "pre_finished_room": {"room_type": "monster", "is_pre_finished": True},
            "rng": {"counter": 4},
        }
    )
    chosen = {"label": "Choose shop at (3,1)", "subject": {"properties": {"col": 3, "row": 1}}}
    doc = json.loads(ss.entry_save(saved, chosen))
    assert doc["visited_map_coords"] == [{"col": 1, "row": 0}, {"col": 3, "row": 1}]
    assert doc["pre_finished_room"] is None
    assert doc["rng"] == {"counter": 4}  # everything else as saved on the map
    # The first map move of an act: the save has no visited points yet.
    fresh = json.loads(ss.entry_save(json.dumps({"pre_finished_room": {}}), chosen))
    assert fresh["visited_map_coords"] == [{"col": 3, "row": 1}]
    with pytest.raises(ValueError):
        ss.entry_save(saved, {"label": "Use potion", "subject": {"properties": {}}})


class Model:
    pass


class Ids:
    def __init__(self) -> None:
        self.cleared = 0

    def clear(self) -> None:
        self.cleared += 1


def test_state_carries_over_without_the_model_or_screen_memo() -> None:
    model, ids = Model(), Ids()
    state = {"source": {"model": model, "ids": ids, "taken": {"a": {1, 2}}}, "inside": True}
    blob = ss.pack_state(state, model, ids)
    other_model, other_ids = Model(), Ids()
    back = ss.unpack_state(blob, other_model, other_ids)
    assert back["source"]["model"] is other_model
    assert back["source"]["ids"] is other_ids
    assert back["source"]["taken"] == {"a": {1, 2}} and back["inside"] is True
    assert other_ids.cleared == 1


def side(seed: str, index: int, row: int | None, kind: str = "branch") -> dict[str, Any]:
    recorded = [[f"d{k}", 0] for k in range(index)]
    return {
        "kind": kind,
        "seed": seed,
        "speedups": "entity_game_speedups_v1",
        "start": {"seed": seed, "index": index, "recorded": recorded, "map_row": row},
        "model_path": "m.pt",
        "out": "/out",
        "cycle_guard": "v3",
        "tag": f"{seed}-{index}",
    }


def test_prefix_jobs_replay_the_longest_prefix_once_per_source_game() -> None:
    jobs = [
        {"kind": "run", "seed": "R"},
        side("A", 10, 4),
        side("A", 30, 20, "own_fight"),
        side("A", 12, 4),
        side("B", 7, None),  # no map before: plays in full
        side("C", 9, 2),
    ]
    prefixes, owner = ss.prefix_jobs(jobs, "r0004", "tok")
    assert [p["seed"] for p in prefixes] == ["A", "C"]
    assert prefixes[0]["map_rows"] == [4, 20]
    assert len(prefixes[0]["start"]["recorded"]) == 30
    assert owner == {1: 0, 2: 0, 3: 0, 5: 1}
    bad = side("A", 5, 1)
    bad["start"]["recorded"][0] = ["other", 0]
    with pytest.raises(ValueError):
        ss.prefix_jobs([side("A", 10, 4), bad], "r0004", "tok")


def test_resumed_uses_the_save_of_its_own_map_row() -> None:
    job = side("A", 10, 4)
    saves = {4: {"row": 5, "save": "{}", "state": b""}}
    assert ss.resumed(job, saves)["resume"] == saves[4]
    assert "resume" not in ss.resumed(job, None)  # prefix job failed: in full
    assert "resume" not in ss.resumed(side("A", 10, 6), saves)
    assert "resume" not in job


def test_dispatch_keeps_declared_order_and_falls_back_to_full_replay() -> None:
    played: list[dict[str, Any]] = []

    def episode(job: dict[str, Any]) -> dict[str, Any]:
        played.append(job)
        return {"tag": job["tag"], "resume": job.get("resume")}

    def prefix(job: dict[str, Any]) -> dict[int, dict[str, Any]]:
        time.sleep(0.05)
        if job["seed"] == "C":
            raise ValueError("prefix failed")
        return {r: {"row": r + 1, "save": "{}", "state": b""} for r in job["map_rows"]}

    jobs = [
        {"kind": "run", "seed": "R", "tag": "run"},
        side("A", 10, 4),
        side("A", 30, 20),
        side("C", 9, 2),
        side("B", 7, None),
    ]
    with ThreadPoolExecutor(2) as pool:
        dispatch = ss.SaveStartDispatch(pool, episode, prefix)  # type: ignore[arg-type]
        futures = dispatch.submit(dict(enumerate(jobs)), "r0004")
        results = [futures[i].result(timeout=10) for i in range(len(jobs))]
    assert [r["tag"] for r in results] == [j["tag"] for j in jobs]
    assert results[1]["resume"]["row"] == 5 and results[2]["resume"]["row"] == 21
    assert results[3]["resume"] is None  # its prefix job failed
    assert results[4]["resume"] is None and results[0]["resume"] is None
    assert dispatch.stats == {"prefix_jobs": 2, "from_saves": 2, "in_full": 1, "prefix_failed": 1}


def test_dispatch_passes_on_a_side_game_failure() -> None:
    def episode(job: dict[str, Any]) -> dict[str, Any]:
        raise RuntimeError("game failed")

    def prefix(job: dict[str, Any]) -> dict[int, dict[str, Any]]:
        return {4: {"row": 5, "save": "{}", "state": b""}}

    with ThreadPoolExecutor(1) as pool:
        futures = ss.SaveStartDispatch(pool, episode, prefix).submit(  # type: ignore[arg-type]
            {0: side("A", 10, 4)}, "r0004"
        )
        future: Future[Any] = futures[0]
        with pytest.raises(RuntimeError):
            future.result(timeout=10)


def test_a_side_game_cancelled_by_a_stop_still_finishes_its_future() -> None:
    # main-v23 hung at its requested stop after round 33: side games cancelled by
    # pool.shutdown(cancel_futures=True) left their proxy futures unfinished, and the
    # round's game writer waited for them forever.
    inner: Future[Any] = Future()
    proxy: Future[Any] = Future()
    proxy.set_running_or_notify_cancel()
    inner.add_done_callback(partial(ss._chain, proxy=proxy))  # noqa: SLF001
    assert inner.cancel()
    assert proxy.done()
    assert isinstance(proxy.exception(timeout=0), CancelledError)


def test_a_side_game_failing_after_a_load_plays_again_in_full(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from spireshift import entity_game
    from spireshift.entity_round_games import unpack

    played: list[dict[str, Any]] = []

    def episode(job: dict[str, Any]) -> dict[str, Any]:
        played.append(job)
        if "resume" in job:
            probe = tmp_path / "probes" / job["tag"]
            probe.mkdir(parents=True)
            (probe / "failure.json").write_text("{}")
            return {"tag": job["tag"], "status": "failed", "error": "ValueError: loaded"}
        return {"tag": job["tag"], "status": "died", "steps": [1, 2]}

    monkeypatch.setattr(entity_game, "episode", episode)
    job = {**side("A", 10, 4), "out": str(tmp_path)}
    resumed_job = {**job, "resume": {"row": 5, "save": "{}", "state": b""}}
    result = unpack(ss.episode_from_save(resumed_job))
    assert result == {"tag": job["tag"], "status": "died", "steps": [1, 2]}
    assert [("resume" in j) for j in played] == [True, False]
    assert played[1] == job  # exactly the declared job
    aside = ss.failure_folder(job)
    assert (aside / "probe" / "failure.json").exists()
    assert json.loads((aside / "failure.json").read_text())["error"] == "ValueError: loaded"
    assert not (tmp_path / "probes" / job["tag"]).exists()
    # A game that does not fail keeps its result and sets nothing aside.
    played.clear()
    other = {**side("B", 10, 4), "out": str(tmp_path)}
    monkeypatch.setattr(entity_game, "episode", lambda j: {"tag": j["tag"], "status": "won"})
    assert unpack(ss.episode_from_save({**other, "resume": {}}))["status"] == "won"
    assert not ss.failure_folder(other).exists()


def test_a_replayed_side_game_keeps_its_stopped_trys_failure_apart(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """main-v27 resume: a round stopped and played again meets the failure folder its first
    try left. The earlier one is renamed beside it instead of crashing the round."""
    from spireshift import entity_game
    from spireshift.entity_round_games import unpack

    def episode(job: dict[str, Any]) -> dict[str, Any]:
        if "resume" in job:
            return {"tag": job["tag"], "status": "failed", "error": "ValueError: again"}
        return {"tag": job["tag"], "status": "died", "steps": [1]}

    monkeypatch.setattr(entity_game, "episode", episode)
    job = {**side("A", 10, 4), "out": str(tmp_path), "tag": "r0017-b052-x0"}
    earlier = ss.failure_folder(job)
    earlier.mkdir(parents=True)
    (earlier / "failure.json").write_text('{"error": "first try"}')
    resumed_job = {**job, "resume": {"row": 5, "save": "{}", "state": b""}}
    assert unpack(ss.episode_from_save(resumed_job))["status"] == "died"
    renamed = earlier.with_name(f"{job['tag']}-earlier")
    assert json.loads((renamed / "failure.json").read_text())["error"] == "first try"
    assert json.loads((earlier / "failure.json").read_text())["error"] == "ValueError: again"
    # The training loop renames it before the replay too; a further try gets -earlier-2.
    assert ss.rename_earlier_failure(tmp_path, job["tag"])
    assert earlier.with_name(f"{job['tag']}-earlier-2").is_dir() and not earlier.exists()
    assert not ss.rename_earlier_failure(tmp_path, job["tag"])
    # Renamed folders keep their round prefix, so earlier rounds' tidying still finds them.
    (renamed / "probe").mkdir()
    assert ss.tidy_failures(tmp_path, 10**4) == 1


def test_the_save_start_control_is_control_v23_with_save_starts() -> None:
    from spireshift.entity_training import PLANS, control_verdict

    control, base = PLANS["control-v23s"], PLANS["control-v23"]
    changed = {k for k in {*control, *base} if control.get(k) != base.get(k)}
    assert changed == {"area", "train_prefix", "save_starts"}
    prefixes = [p["train_prefix"] for p in PLANS.values()]
    assert prefixes.count(control["train_prefix"]) == 1
    plan = {"rounds": 1, "save_starts": True}

    def problems(starts: dict[str, int] | None) -> list[str]:
        round_ = {"round": 1, **({} if starts is None else {"save_starts": starts})}
        return list(control_verdict(plan, {"rounds": [round_]})["problems"])

    assert "no side game started from a save" in problems(None)
    assert "no side game started from a save" in problems({"from_saves": 0})
    assert "1 prefix jobs failed" in problems({"from_saves": 3, "prefix_failed": 1})
    assert not any("save" in p or "prefix" in p for p in problems({"from_saves": 3}))
    many = {"from_saves": 64, "failed_from_save_then_in_full": 48}
    assert "48 of 64 save starts fell back" in problems(many)
    few = {"from_saves": 64, "failed_from_save_then_in_full": 3}
    assert not any("fell back" in p for p in problems(few))


def carried_replay(recorded: list[tuple[str, int]], position: int) -> Any:
    from types import SimpleNamespace

    from spireshift.entity_policy import ReplayChooser

    chooser = ReplayChooser.__new__(ReplayChooser)
    chooser.recorded, chooser.position = tuple(recorded), position
    return SimpleNamespace(core=SimpleNamespace(chooser=chooser))


def test_a_carried_replay_takes_the_side_games_own_prefix() -> None:
    from spireshift.entity_save_start import adopt_prefix

    longest = [("a", 0), ("b", 1), ("c", 2), ("d", 0), ("e", 1)]
    # A prefix job replayed the longest prefix to row 2; this side game starts at row 3.
    source = carried_replay(longest, 2)
    adopt_prefix(source, [["a", 0], ["b", 1], ["c", 2]])
    chooser = source.core.chooser
    assert chooser.recorded == (("a", 0), ("b", 1), ("c", 2)) and chooser.position == 2
    with pytest.raises(ValueError, match="differs from its side game's prefix"):
        adopt_prefix(carried_replay(longest, 2), [["a", 0], ["x", 1], ["c", 2]])
    with pytest.raises(ValueError, match="differs from its side game's prefix"):
        adopt_prefix(carried_replay(longest, 4), [["a", 0], ["b", 1], ["c", 2]])
    with pytest.raises(ValueError, match="no recorded replay"):
        from types import SimpleNamespace

        adopt_prefix(SimpleNamespace(core=SimpleNamespace(chooser=object())), [])


def test_fallbacks_at_unsafe_events_are_counted_apart(tmp_path: Path) -> None:
    """main-v27: a control's fallbacks at Crystal Sphere (a game loaded from any save
    fails there) do not fail the control check; other fallbacks still do."""
    from spireshift.entity_save_start import FAILURES, unsafe_fallbacks
    from spireshift.entity_training import control_verdict

    def fail(tag: str, error: str) -> None:
        folder = tmp_path / FAILURES / tag
        folder.mkdir(parents=True)
        (folder / "failure.json").write_text(json.dumps({"tag": tag, "error": error}))

    sphere = (
        "ValueError: Native worker failed: Native choose_option: Event "
        "EVENT.CRYSTAL_SPHERE option 0 failed: NullReferenceException"
    )
    for k in range(22):
        fail(f"r0002-b{k:03d}-x0", sphere)
    fail("r0001-b000-x0", sphere)  # another round's
    fail("r0002-b100-x0", "ValueError: Native worker failed: something else")
    assert unsafe_fallbacks(tmp_path, "r0002") == 22
    assert unsafe_fallbacks(tmp_path / "missing", "r0002") == 0

    plan = {"rounds": 1, "save_starts": True, "area": str(tmp_path)}

    def problems(fell_back: int) -> list[str]:
        starts = {"from_saves": 74, "failed_from_save_then_in_full": fell_back}
        progress = {"rounds": [{"round": 2, "save_starts": starts}]}
        return [p for p in control_verdict(plan, progress)["problems"] if "fell back" in p]

    assert problems(23) == []
    assert problems(23 + 19) == ["20 of 74 save starts fell back"]
    no_area = {k: v for k, v in plan.items() if k != "area"}
    starts = {"from_saves": 74, "failed_from_save_then_in_full": 22}
    verdict = control_verdict(no_area, {"rounds": [{"round": 2, "save_starts": starts}]})
    assert "22 of 74 save starts fell back" in verdict["problems"]
