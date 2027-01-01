"""One long-lived game program per game process (speedup v3, main-v32).

Every game used to start its own two helpers and its own copy of the game, play, and shut
all of it down. With speedup v3 a game process keeps one helper
(``scripts/engine-pooled-learning-worker-v1.mjs``) with one game program and plays its
games in it one after another: the helper resets the host between games, and each choice
is one exchange (deliver the action, return the next converted screen).

``PooledGame`` stands in for both the game worker and the converter of ``entity_game``'s
loop, so the loop itself is the same on every path.

What never changes: a game that fails, times out or ends uncertainly takes its program
with it. The helper is stopped, its folder is moved beside the failed game's record, and
the next game starts a fresh program. A program is also replaced after ``GAMES`` games, so
its memory stays bounded. Folders live in ``<out>/hosts`` and are deleted when their
program ends; ``tidy`` removes those left by processes that no longer exist.
"""

from __future__ import annotations

import os
import shutil
import time
from multiprocessing import util
from pathlib import Path
from typing import Any
from unittest.mock import patch

SCRIPT = "engine-pooled-learning-worker-v1.mjs"
FOLDER = "hosts"
# A program is replaced after this many games (about one training round's share).
GAMES = 40
# The program this game process keeps between games.
HELD: dict[str, Any] = {}


def pooled_worker(ctx: dict[str, Any], target: Path) -> Any:
    """The qualified learning worker's checked launch, with the pooled helper."""
    from spireshift import native_lifecycle_worker
    from spireshift.native_lifecycle_worker import LifecycleWorker
    from spireshift.native_qualified_learning_worker_v1 import LearningWorker

    class PooledLearningWorker(LearningWorker):
        def __init__(self, ctx: dict[str, Any], target: Path) -> None:
            with patch.object(native_lifecycle_worker, "SCRIPT", SCRIPT):
                LifecycleWorker.__init__(self, ctx, target, fixture=False)

    return PooledLearningWorker(ctx, target)


def discard() -> None:
    """End the held program (cleanly when it can be) and delete its folder."""
    worker = HELD.pop("worker", None)
    HELD.clear()
    if worker is None:
        return
    try:
        worker.close()
    except Exception:  # noqa: BLE001 - it is being thrown away; stop() ends it either way
        worker.stop()
    shutil.rmtree(worker.workspace, ignore_errors=True)


class PooledGame:
    """One game in the held program: the loop's game worker and its converter."""

    def __init__(self, ctx: dict[str, Any], out: Path, aside: Path) -> None:
        """``aside`` is where the program's folder goes if this game fails."""
        self.aside = aside
        self.frame: dict[str, Any] | None = None
        self.done = False
        held = HELD.get("worker")
        if held is not None and (
            HELD["games"] >= GAMES
            or HELD["out"] != out
            or held.closed
            or held.child.poll() is not None
        ):
            discard()
        if "worker" not in HELD:
            serial = HELD_SERIAL[0] = HELD_SERIAL[0] + 1
            folder = out / FOLDER / f"{os.getpid()}-{serial}"
            folder.parent.mkdir(parents=True, exist_ok=True)
            HELD.update(worker=pooled_worker(ctx, folder), games=0, out=out, cpu=0.0)
            if "finalizer" not in REGISTERED:
                # Pool processes leave through multiprocessing's own exit, not atexit.
                REGISTERED["finalizer"] = util.Finalize(None, discard, exitpriority=10)
        HELD["games"] += 1
        self.worker = HELD["worker"]

    @staticmethod
    def needs_start(out: Path) -> bool:
        """Whether the next game starts a program (then it waits for a startup slot)."""
        return "worker" not in HELD or HELD["games"] >= GAMES or HELD["out"] != out

    def request(self, command: str, *, timeout: float = 20, **values: Any) -> dict[str, Any]:
        value: dict[str, Any] = self.worker.request(command, timeout=timeout, **values)
        if command in ("mount", "load", "step"):
            self.frame = value["frame"]
            value.setdefault("reads", None)
        return value

    def project(
        self,
        snapshot: dict[str, Any],
        reads: Any,
        navigation: Any,
        deadline: float,
    ) -> dict[str, Any]:
        """The converted screen that came with the last answer; each is read once."""
        frame, self.frame = self.frame, None
        if (
            frame is None
            or reads is not None
            or navigation is not None
            or frame["observation"]["snapshot_id"] != snapshot["snapshot_id"]
        ):
            raise ValueError("The pooled helper's screen is not the one just delivered")
        if time.monotonic() > deadline:
            raise TimeoutError("Whole-episode wall cap")
        return frame

    def commit(self, choice: dict[str, Any], receipt: dict[str, Any], deadline: float) -> None:
        """The helper recorded the delivered choice for its next conversion already."""

    def finish(self) -> float:
        """End this game and keep the program. Returns the game's processor seconds."""
        total = float(self.worker.request("finish", timeout=20)["usage"]["native_cpu_seconds"])
        used = total - float(HELD["cpu"])
        HELD["cpu"] = total
        self.done = True
        return used

    def stop(self) -> None:
        """After a game that did not finish: its program ends with it, its files are kept."""
        if self.done:
            return
        self.done = True
        HELD.clear()
        self.worker.stop()
        if self.worker.workspace.exists():
            self.aside.parent.mkdir(parents=True, exist_ok=True)
            os.replace(self.worker.workspace, self.aside)


HELD_SERIAL = [0]
REGISTERED: dict[str, Any] = {}


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def tidy(out: Path) -> int:
    """Delete program folders whose game process is gone (a stopped or killed run)."""
    folder = Path(out) / FOLDER
    if not folder.is_dir():
        return 0
    gone = 0
    for path in folder.iterdir():
        owner = path.name.split("-", 1)[0]
        if owner.isdigit() and not alive(int(owner)):
            shutil.rmtree(path, ignore_errors=True)
            gone += 1
    return gone
