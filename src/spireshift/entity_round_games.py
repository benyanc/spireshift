"""A round's finished games, saved one by one as they return (``game_journal`` plans).

Without this, a run stopped between a round's games and its saved update loses the
whole round: its games live only in memory, and the next start retires the round
(its worlds stay used, its games never become experience) and plays a new one.

With it, each round keeps a folder ``round-games/<label>/`` in the run's area:

- ``round.json``, written before any game starts: the round, its label, the identity
  of the play weights, and every declared job with its kind, exactly as submitted.
- one file per finished game, written while the round plays: a temporary file that
  is renamed into place only when complete. Each starts with the SHA-256 of the rest
  (a compressed pickle of the game's result), so a cut-off or damaged write is never
  read as a game.

A restart reuses the folder only for the round(s) the stopped run had launched, when
the folder's declaration matches the run's record and the saved play weights still
carry the recorded identity. Then every saved game is used as it is (failed games
stay failed) and only the jobs without a saved game are submitted again, each exactly
as declared: same world, same random streams, from its very beginning. Nothing a
cut-off game did is ever read; its leftover probe folder is moved aside unread. Two
sides of a pair share random numbers by design, which is why an unfinished job is
played from its own declaration rather than from a fresh world.

A round's folder is deleted once its update and trainer state are saved. A folder the
next start cannot use (a round retired after too many failures, a mismatch, a damaged
file) is moved to ``round-games-set-aside/`` unread, never deleted, for inspection.
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
import pickle
import queue
import shutil
import threading
import zlib
from collections.abc import Sequence
from concurrent.futures import Future
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SCHEMA = "entity-round-games-v1"
FOLDER = "round-games"
SET_ASIDE = "round-games-set-aside"
CUT_OFF_PROBES = "probes-cut-off"
DECLARATION = "round.json"
LEVEL = 1  # zlib level: games are written while the round plays, so speed comes first


def game_name(index: int) -> str:
    return f"game-{index:04d}.bin"


def jobs_digest(jobs: Sequence[dict[str, Any]], kinds: Sequence[str]) -> str:
    text = json.dumps({"jobs": list(jobs), "kinds": list(kinds)}, sort_keys=True)
    return "sha256:" + hashlib.sha256(text.encode()).hexdigest()


def pack(result: dict[str, Any]) -> bytes:
    body = zlib.compress(pickle.dumps(result, protocol=pickle.HIGHEST_PROTOCOL), LEVEL)
    return hashlib.sha256(body).digest() + body


def is_whole(data: bytes) -> bool:
    """Whether packed bytes match the checksum they start with."""
    return len(data) > 32 and hashlib.sha256(memoryview(data)[32:]).digest() == data[:32]


def unpack(data: bytes) -> dict[str, Any]:
    """The saved result, or ValueError when the file is not a whole game."""
    digest, body = data[:32], data[32:]
    if len(data) <= 32 or hashlib.sha256(body).digest() != digest:
        raise ValueError("checksum does not match")
    result = pickle.loads(zlib.decompress(body))
    if not isinstance(result, dict):
        raise ValueError("not a game result")
    return result


def difference(held: bytes, saved: bytes) -> str:
    """How a damaged copy differs from the whole one, to tell a flipped bit from an
    overwritten stretch of memory."""
    if len(held) != len(saved):
        return f"{len(held)} bytes instead of {len(saved)}"
    places = [i for i, (a, b) in enumerate(zip(held, saved, strict=True)) if a != b]
    if not places:
        return "the same bytes: the check itself failed once"
    bits = sum((held[i] ^ saved[i]).bit_count() for i in places)
    return (
        f"{len(places)} bytes and {bits} bits differ, "
        f"places {places[0]} to {places[-1]} of {len(saved)}"
    )


def write_atomic(path: Path, data: bytes) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    with open(tmp, "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


@dataclass(frozen=True)
class SavedGame:
    """Stands in for a finished game whose whole file is on disk: the round no longer
    holds the game in memory while it waits for its update."""

    index: int


class RoundGames:
    """One round's folder of declared jobs and finished games."""

    def __init__(self, area: Path, label: str) -> None:
        self.area = area
        self.label = label
        self.folder = area / FOLDER / label

    @classmethod
    def create(
        cls,
        area: Path,
        label: str,
        round_number: int,
        play_id: str,
        jobs: Sequence[dict[str, Any]],
        kinds: Sequence[str],
        sources: dict[str, Any] | None,
    ) -> RoundGames:
        games = cls(area, label)
        if games.folder.exists():
            # Never mix two tries' games: an earlier folder under this label is kept aside.
            set_aside(area, games.folder, "an earlier folder with this label")
        games.folder.mkdir(parents=True)
        declaration = {
            "schema": SCHEMA,
            "round": round_number,
            "label": label,
            "play_id": play_id,
            "jobs_digest": jobs_digest(jobs, kinds),
            "jobs": list(jobs),
            "kinds": list(kinds),
            "sources": sources,
        }
        write_atomic(games.folder / DECLARATION, json.dumps(declaration).encode())
        return games

    def declaration(self) -> dict[str, Any]:
        data: dict[str, Any] = json.loads((self.folder / DECLARATION).read_text())
        if data.get("schema") != SCHEMA:
            raise ValueError("unknown round-games schema")
        if jobs_digest(data["jobs"], data["kinds"]) != data["jobs_digest"]:
            raise ValueError("the declared jobs do not match their digest")
        return data

    def save(self, index: int, result: dict[str, Any] | bytes) -> None:
        """A game's result, or the same already packed (``entity_game.packed_episode``)."""
        data = result if isinstance(result, bytes) else pack(result)
        write_atomic(self.folder / game_name(index), data)

    def packed(self, index: int) -> bytes:
        """A saved game's file as it is; ``unpack`` checks it."""
        return (self.folder / game_name(index)).read_bytes()

    def whole(self, index: int) -> dict[str, Any]:
        """A saved game, read a second time when the first reading is not whole."""
        try:
            return unpack(self.packed(index))
        except ValueError:
            result = unpack(self.packed(index))
            print(
                f"ALERT {self.label}: game {index} was damaged in memory while it was read, "
                "a second reading of its file is whole",
                flush=True,
            )
            return result

    def load(self, declaration: dict[str, Any]) -> tuple[dict[int, dict[str, Any]], list[str]]:
        """Every whole, matching saved game by job index, and what was set aside unread."""
        saved: dict[int, dict[str, Any]] = {}
        aside: list[str] = []
        jobs = declaration["jobs"]
        for index, job in enumerate(jobs):
            path = self.folder / game_name(index)
            if not path.exists():
                continue
            try:
                result = unpack(path.read_bytes())
                if result.get("tag") != job["tag"]:
                    raise ValueError("the game is not this job's")
                if (
                    result.get("status") != "failed"
                    and result.get("model_id") != declaration["play_id"]
                ):
                    raise ValueError("the game was played by other weights")
            except Exception as error:  # noqa: BLE001 - a damaged file is a game not finished
                bad = self.area / SET_ASIDE / self.label
                bad.mkdir(parents=True, exist_ok=True)
                os.replace(path, bad / path.name)
                aside.append(f"{path.name}: {type(error).__name__}: {error}")
                continue
            saved[index] = result
        return saved, aside

    def remove(self) -> None:
        if self.folder.exists():
            shutil.rmtree(self.folder)


def set_aside(area: Path, folder: Path, reason: str) -> Path:
    """Move a folder that will not be used to ``round-games-set-aside``, unread."""
    target = area / SET_ASIDE / folder.name
    n = 1
    while target.exists():
        n += 1
        target = area / SET_ASIDE / f"{folder.name}-{n}"
    target.parent.mkdir(parents=True, exist_ok=True)
    os.replace(folder, target)
    (target / "set-aside.txt").write_text(reason + "\n")
    return target


def move_cut_off_probe(area: Path, label: str, tag: str) -> bool:
    """A cut-off game's probe folder, moved aside unread before its job plays again."""
    probe = area / "probes" / tag
    if not probe.exists():
        return False
    target = area / CUT_OFF_PROBES / label / tag
    n = 1
    while target.exists():
        n += 1
        target = area / CUT_OFF_PROBES / label / f"{tag}-{n}"
    target.parent.mkdir(parents=True, exist_ok=True)
    os.replace(probe, target)
    return True


class GameWriter(threading.Thread):
    """Saves each game of a round as soon as it returns (a background thread).

    Every future reports itself when it is done, cancelled or failed (a done callback),
    so the writer also ends when a stop cancels games that never started.

    ``held`` is the round's own list of futures, by job index. A game whose file reads
    back exactly as it was returned is replaced there by a ``SavedGame``, which frees its
    memory: a round's finished games otherwise wait up to a round in memory (about
    1.7 GB, mostly swapped out), where two were found damaged in main-v33."""

    def __init__(
        self,
        games: RoundGames,
        futures: dict[Future[Any], int],
        held: list[Future[Any]] | None = None,
    ) -> None:
        super().__init__(name=f"round-games-{games.label}", daemon=True)
        self.games = games
        self.held = held
        self.released = 0
        self.expected = len(futures)
        self.saved = 0
        self.problems: list[str] = []
        self.returned: queue.Queue[tuple[int, Future[Any]]] = queue.Queue()
        for future, index in futures.items():
            future.add_done_callback(functools.partial(self.report, index))

    def report(self, index: int, future: Future[Any]) -> None:
        self.returned.put((index, future))

    def run(self) -> None:
        for _ in range(self.expected):
            index, future = self.returned.get()
            if future.cancelled() or future.exception() is not None:
                continue  # never returned a game: played again from its declaration
            result: Any = None
            try:
                result = future.result()
                self.games.save(index, result)
                self.saved += 1
                if (
                    self.held is not None
                    and isinstance(result, bytes)
                    and self.games.packed(index) == result
                    and is_whole(result)
                ):
                    on_disk: Future[Any] = Future()
                    on_disk.set_result(SavedGame(index))
                    self.held[index] = on_disk
                    self.released += 1
            except Exception as error:  # noqa: BLE001 - the round itself goes on
                self.problems.append(f"{type(error).__name__}: {error}"[:200])
            finally:
                result = None
                del future  # the queue's next wait must not keep this game in memory
