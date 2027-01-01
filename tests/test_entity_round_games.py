"""Saved games of a round (entity_round_games) and the stop request (entity_tuning)."""

from __future__ import annotations

import gc
import json
import weakref
from concurrent.futures import Future
from pathlib import Path
from typing import Any

import pytest
import torch

from spireshift import entity_round_games as rg
from spireshift import entity_training, entity_tuning
from spireshift.entity_training import PLANS, Trainer

PLAY = "sha256:play"


def jobs(n: int) -> list[dict[str, Any]]:
    return [
        {"kind": "run", "seed": f"S{i}", "stream": f"S{i}|x", "tag": f"r0002-run-{i:03d}"}
        for i in range(n)
    ]


def game(job: dict[str, Any], status: str = "ok", model: str = PLAY) -> dict[str, Any]:
    return {"tag": job["tag"], "status": status, "model_id": model, "steps": [1, 2, 3]}


def test_pack_round_trip_and_damage() -> None:
    result = {"tag": "t", "steps": list(range(1000))}
    data = rg.pack(result)
    assert rg.unpack(data) == result
    with pytest.raises(ValueError):
        rg.unpack(data[:-1])  # cut off
    damaged = bytearray(data)
    damaged[40] ^= 1
    with pytest.raises(ValueError):
        rg.unpack(bytes(damaged))
    with pytest.raises(ValueError):
        rg.unpack(b"")


def test_load_uses_only_whole_matching_games(tmp_path: Path) -> None:
    declared = jobs(5)
    games = rg.RoundGames.create(tmp_path, "r0002", 2, PLAY, declared, ["run"] * 5, None)
    declaration = games.declaration()
    games.save(0, game(declared[0]))
    games.save(1, game(declared[1], status="failed", model="none"))  # failed stays failed
    games.save(2, game(declared[3]))  # another job's game
    games.save(3, game(declared[3], model="sha256:other"))  # other weights
    (games.folder / rg.game_name(4)).write_bytes(b"x" * 50)  # a damaged write
    (games.folder / ".game-0004.bin.1.2.tmp").write_bytes(b"half")  # never renamed
    saved, aside = games.load(declaration)
    assert sorted(saved) == [0, 1]
    assert saved[1]["status"] == "failed"
    assert len(aside) == 3
    kept = tmp_path / rg.SET_ASIDE / "r0002"
    assert sorted(p.name for p in kept.iterdir()) == [rg.game_name(i) for i in (2, 3, 4)]


def test_declaration_digest_is_checked(tmp_path: Path) -> None:
    games = rg.RoundGames.create(tmp_path, "r0002", 2, PLAY, jobs(2), ["run"] * 2, None)
    path = games.folder / rg.DECLARATION
    data = json.loads(path.read_text())
    data["jobs"][0]["seed"] = "changed"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        games.declaration()


def test_a_second_folder_never_mixes_with_the_first(tmp_path: Path) -> None:
    first = rg.RoundGames.create(tmp_path, "r0002", 2, PLAY, jobs(1), ["run"], None)
    first.save(0, game(jobs(1)[0]))
    second = rg.RoundGames.create(tmp_path, "r0002", 2, PLAY, jobs(1), ["run"], None)
    assert not (second.folder / rg.game_name(0)).exists()
    assert (tmp_path / rg.SET_ASIDE / "r0002" / rg.game_name(0)).exists()


def test_writer_saves_returned_games_only(tmp_path: Path) -> None:
    declared = jobs(3)
    games = rg.RoundGames.create(tmp_path, "r0002", 2, PLAY, declared, ["run"] * 3, None)
    futures: list[Future[dict[str, Any]]] = [Future(), Future(), Future()]
    writer = rg.GameWriter(games, {f: i for i, f in enumerate(futures)})
    writer.start()
    futures[0].set_result(game(declared[0]))
    futures[1].set_exception(RuntimeError("worker died"))
    futures[2].cancel()
    writer.join(10)
    assert not writer.is_alive()
    assert writer.saved == 1 and writer.problems == []
    saved, _ = games.load(games.declaration())
    assert list(saved) == [0]


def test_packed_games_are_saved_as_they_are_and_unpack_to_the_game(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from spireshift import entity_game

    declared = jobs(1)
    whole = {**game(declared[0]), "nested": {"floats": [0.1, 1e-300], "none": None}}
    monkeypatch.setattr(entity_game, "episode", lambda job: whole)
    packed = entity_game.packed_episode(declared[0])
    assert isinstance(packed, bytes) and rg.unpack(packed) == whole
    games = rg.RoundGames.create(tmp_path, "r0002", 2, PLAY, declared, ["run"], None)
    future: Future[Any] = Future()
    writer = rg.GameWriter(games, {future: 0})
    writer.start()
    future.set_result(packed)
    writer.join(10)
    assert (games.folder / rg.game_name(0)).read_bytes() == packed
    assert games.load(games.declaration())[0] == {0: whole}


def test_cut_off_probe_is_moved_unread(tmp_path: Path) -> None:
    probe = tmp_path / "probes" / "r0002-run-001"
    probe.mkdir(parents=True)
    (probe / "converter.log").write_text("cut off")
    assert rg.move_cut_off_probe(tmp_path, "r0002", "r0002-run-001")
    assert not probe.exists()
    moved = tmp_path / rg.CUT_OFF_PROBES / "r0002" / "r0002-run-001" / "converter.log"
    assert moved.read_text() == "cut off"
    assert not rg.move_cut_off_probe(tmp_path, "r0002", "r0002-run-002")


class FakePool:
    def __init__(self) -> None:
        self.submitted: list[str] = []

    def submit(self, fn: Any, job: dict[str, Any]) -> Future[Any]:
        # Training rounds submit packed games (entity_game.packed_episode).
        assert fn.__name__ == "packed_episode"
        self.submitted.append(job["tag"])
        future: Future[Any] = Future()
        future.set_result(rg.pack(game(job, model=job["model"])))
        return future


def stopped_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Trainer, dict[str, Any]]:
    """A control-journal run stopped after round 1: round 2 (in progress) has 3 of 5
    games saved, round 3 (ahead) 1 of 2."""
    monkeypatch.setattr(entity_training, "model_identity", lambda _m: "sha256:now")
    trainer = Trainer(tmp_path, "control-journal-v1")
    trainer.out.mkdir(parents=True)
    (trainer.out / "weights").mkdir()
    progress: dict[str, Any] = {"rounds": [{"round": 1, "label": "r0001", "play_model_id": "x"}]}
    for r, key, play, n, done in (
        (2, "round_in_progress", "sha256:before", 5, 3),
        (3, "round_ahead", "sha256:now", 2, 1),
    ):
        label = f"r{r:04d}"
        declared = [
            {**j, "tag": f"{label}-run-{i:03d}", "model": play} for i, j in enumerate(jobs(n))
        ]
        games = rg.RoundGames.create(trainer.out, label, r, play, declared, ["run"] * n, None)
        for i in range(done):
            games.save(i, game(declared[i], model=play))
        torch.save({"model_id": play}, trainer.out / "weights" / f"play-r{r:04d}.pt")
        progress[key] = {
            "round": r,
            "worlds": [10 * r, 10 * r + n - 1],
            "label": label,
            "play_id": play,
            "saved_games": rg.SCHEMA,
        }
    return trainer, progress


def test_resume_plays_only_unfinished_jobs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    trainer, progress = stopped_run(tmp_path, monkeypatch)
    trainer.resuming = trainer.resumable(progress, None)  # type: ignore[arg-type]
    assert sorted(trainer.resuming) == [2, 3]
    cut = trainer.out / "probes" / "r0002-run-004"
    cut.mkdir(parents=True)
    pool = FakePool()
    path = trainer.out / "progress.json"
    launched = trainer.launch(pool, progress, path, None, {}, 2)  # type: ignore[arg-type]
    assert pool.submitted == ["r0002-run-003", "r0002-run-004"]
    results = launched.results()
    assert [x["tag"] for x in results] == [f"r0002-run-{i:03d}" for i in range(5)]
    assert {x["model_id"] for x in results} == {"sha256:before"}
    assert launched.resumed is not None
    assert launched.resumed["saved_games_used"] == 3 and launched.resumed["played_again"] == 2
    assert launched.resumed["cut_off_probe_folders_moved"] == 1
    assert launched.writer is not None and launched.writer.saved == 2  # now on disk too
    assert launched.games is not None
    assert len(launched.games.load(launched.games.declaration())[0]) == 5
    ahead = trainer.launch(pool, progress, path, None, {}, 3, True)  # type: ignore[arg-type]
    assert pool.submitted[2:] == ["r0003-run-001"]
    assert ahead.label == "r0003" and ahead.first == 30 and ahead.count == 2
    assert json.loads(path.read_text())["round_ahead"]["resumes"][0]["played_again"] == 1


def test_resume_refuses_mismatches(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    trainer, progress = stopped_run(tmp_path, monkeypatch)
    torch.save({"model_id": "sha256:other"}, trainer.out / "weights" / "play-r0002.pt")
    # Round 2 cannot continue, so round 3 cannot either (it would be two updates behind).
    assert trainer.resumable(progress, None) == {}  # type: ignore[arg-type]
    trainer, progress = stopped_run(tmp_path / "b", monkeypatch)
    progress["round_in_progress"]["failure_errors"] = {"boom": 3}
    assert trainer.resumable(progress, None) == {}  # type: ignore[arg-type]
    trainer, progress = stopped_run(tmp_path / "c", monkeypatch)
    progress["round_ahead"]["play_id"] = "sha256:before"  # not the weights before the update
    assert sorted(trainer.resumable(progress, None)) == [2]  # type: ignore[arg-type]
    trainer, progress = stopped_run(tmp_path / "d", monkeypatch)
    del progress["round_in_progress"]["saved_games"]  # launched before saving existed
    assert trainer.resumable(progress, None) == {}  # type: ignore[arg-type]


def test_tidy_deletes_used_and_sets_aside_the_rest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trainer, progress = stopped_run(tmp_path, monkeypatch)
    rg.RoundGames.create(trainer.out, "r0001", 1, "x", jobs(1), ["run"], None)  # used
    rg.RoundGames.create(trainer.out, "r0001t2", 1, "y", jobs(1), ["run"], None)  # never used
    trainer.resuming = trainer.resumable(progress, None)  # type: ignore[arg-type]
    del trainer.resuming[3]
    trainer.tidy_round_games(progress)
    left = sorted(p.name for p in (trainer.out / rg.FOLDER).iterdir())
    assert left == ["r0002"]
    aside = sorted(p.name for p in (trainer.out / rg.SET_ASIDE).iterdir())
    assert aside == ["r0001t2", "r0003"]


def test_stop_request(tmp_path: Path) -> None:
    path = tmp_path / "tuning.json"
    for value, expected in ((True, True), (False, None), (7, 7), (0, None), ("yes", None)):
        path.write_text(json.dumps({"schema": "x", entity_tuning.STOP_FIELD: value}))
        assert entity_tuning.stop_request(path)[0] == expected
    assert entity_tuning.stop_request(path)[1] is not None  # "yes" is a problem
    path.write_text("{}")
    assert entity_tuning.stop_request(path) == (None, None)
    assert entity_tuning.stop_request(tmp_path / "missing.json")[0] is None


def test_stop_field_is_not_a_setting_problem() -> None:
    previous = {"entropy": 0.01}
    values, problems = entity_tuning.check(
        {"entropy": 0.02, entity_tuning.STOP_FIELD: True}, previous
    )
    assert values["entropy"] == 0.02 and entity_tuning.STOP_FIELD not in values
    assert problems == []


def test_stop_switch_applies_and_true_is_used_once(tmp_path: Path) -> None:
    trainer = Trainer(tmp_path, "control-journal-v1")
    trainer.out.mkdir(parents=True)
    path = trainer.out / entity_training.TUNING_FILE
    path.write_text(json.dumps({"entropy": 0.01, entity_tuning.STOP_FIELD: 3}))
    assert trainer.stop_requested(2) is None and trainer.stop_requested(3) == 3
    trainer.clear_stop_request(3)  # a round number stays as written
    assert json.loads(path.read_text())[entity_tuning.STOP_FIELD] == 3
    path.write_text(json.dumps({"entropy": 0.01, entity_tuning.STOP_FIELD: True}))
    assert trainer.stop_requested(5) is True
    trainer.clear_stop_request(5)
    assert json.loads(path.read_text()) == {"entropy": 0.01, entity_tuning.STOP_FIELD: False}
    assert trainer.stop_requested(6) is None


def test_plans() -> None:
    assert PLANS["main-v21"]["game_journal"] is True
    control = PLANS["control-journal-v1"]
    assert control["game_journal"] is True and control["rounds"] == 4
    assert control["continue_from"]["area"] == PLANS["main-v21"]["area"]
    prefixes = [p["train_prefix"] for n, p in PLANS.items() if n != "control-journal-v1"]
    assert control["train_prefix"] not in prefixes


def test_a_game_damaged_in_memory_is_read_from_its_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    declared = jobs(3)
    games = rg.RoundGames.create(tmp_path, "r0002", 2, PLAY, declared, ["run"] * 3, None)
    packed = [rg.pack(game(job)) for job in declared]
    for index, data in enumerate(packed):
        games.save(index, data)
    broken = bytearray(packed[1])
    broken[40] ^= 1
    packed[1] = bytes(broken)

    def launched() -> entity_training.Launched:
        futures: list[Future[Any]] = [Future() for _ in packed]
        for future, data in zip(futures, packed, strict=True):
            future.set_result(data)
        return entity_training.Launched(
            2, "r0002", PLAY, 1, 3, ["run"] * 3, futures, 0.0, games=games
        )

    assert launched().results() == [game(job) for job in declared]
    said = capsys.readouterr().out
    assert "game 1 was damaged in memory" in said and "1 bytes and 1 bits differ" in said
    # Neither copy whole: the run still stops, and nothing damaged is learned from.
    (games.folder / rg.game_name(1)).write_bytes(packed[1])
    with pytest.raises(ValueError, match="checksum"):
        launched().results()


def test_saved_games_are_released_from_memory_and_read_from_their_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    declared = jobs(3)
    games = rg.RoundGames.create(tmp_path, "r0002", 2, PLAY, declared, ["run"] * 3, None)
    futures: list[Future[Any]] = [Future() for _ in declared]
    waiting = weakref.WeakSet(futures)
    writer = rg.GameWriter(games, {f: i for i, f in enumerate(futures)}, futures)
    writer.start()
    for index, job in enumerate(declared):
        data = rg.pack(game(job))
        # Game 2 comes back already damaged: it is never swapped for its file.
        futures[index].set_result(data if index != 2 else data[:-1] + bytes([data[-1] ^ 1]))
    writer.join(timeout=30)
    assert (writer.saved, writer.released, writer.problems) == (3, 2, [])
    assert [f.result() for f in futures[:2]] == [rg.SavedGame(0), rg.SavedGame(1)]
    assert isinstance(futures[2].result(), bytes)
    gc.collect()
    assert len(waiting) == 1  # the first two games' memory is free

    launched = entity_training.Launched(
        2, "r0002", PLAY, 1, 2, ["run"] * 2, futures[:2], 0.0, games=games, writer=writer
    )
    assert launched.results() == [game(job) for job in declared[:2]]
    assert "ALERT" not in capsys.readouterr().out
    # One bad reading of a whole file is read again; a file damaged for good still stops.
    whole, readings = rg.RoundGames.packed, iter([True])
    monkeypatch.setattr(
        rg.RoundGames,
        "packed",
        lambda self, i: b"x" * 40 if next(readings, False) else whole(self, i),
    )
    assert launched.results() == [game(job) for job in declared[:2]]
    assert "a second reading of its file is whole" in capsys.readouterr().out
    (games.folder / rg.game_name(1)).write_bytes(b"x" * 40)
    with pytest.raises(ValueError, match="checksum"):
        launched.results()
