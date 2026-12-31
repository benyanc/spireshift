"""Side games started from the game's own room-entry save (speedup: save starts).

A branch side or own practice fight starts at a step of a recorded source game. Without
save starts each such game replays the source game's whole recorded prefix in its own
fresh game. With them, one prefix job per source game replays that prefix once and saves
the game on the map screen just before the room each start lies in. The save is turned
into the save the game itself writes when it enters a map room (the chosen room added to
the visited map coordinates, no finished room pending), so loading it in a fresh process
enters that room exactly as the game's own Continue does. The side game then replays only
the rest of that room up to its start.

Nothing a side game plays or records changes:

* The replay bookkeeping at the save point (the recorded replay's position and cycle
  guard, the act-map memory and the in-fight tracking) is carried over from the prefix job
  as it stood there, so the side game continues from exactly the state a full replay has.
* Every replayed screen after the load is still checked against the recorded game's
  answer digests, and the start screen against the recorded start, as in a full replay.
  A loaded game that differs fails loudly. A side game that fails after a load is set aside
  (``save-start-failures``) and played again in full, exactly as it would have been played
  without save starts; its record is the full game's.
* Before use, whole recorded games were replayed continuously and reloaded from map saves
  at sampled points; every reloaded game showed the same screens to its ending.

A start with no usable map save before it (in the first room, or a map row whose answer
was not a map move) replays in full as before; so does every start of a prefix job that
failed.
"""

from __future__ import annotations

import io
import json
import os
import pickle
import shutil
import threading
import time
from collections.abc import Callable
from concurrent.futures import CancelledError, Future, ProcessPoolExecutor
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from typing import Any
from unittest.mock import patch

SAVE_SCRIPT = "engine-qualified-learning-save-worker-v1.mjs"


def saving_worker(ctx: dict[str, Any], target: Path) -> Any:
    """The qualified learning worker that can also save the running game and load a save
    into a fresh process. Same contract and normal start otherwise. Kept here so the pinned
    learning-worker module stays byte-for-byte unchanged."""
    from spireshift import native_lifecycle_worker
    from spireshift.native_lifecycle_worker import LifecycleWorker
    from spireshift.native_qualified_learning_worker_v1 import LearningWorker

    class SavingLearningWorker(LearningWorker):
        def __init__(self, ctx: dict[str, Any], target: Path) -> None:
            with patch.object(native_lifecycle_worker, "SCRIPT", SAVE_SCRIPT):
                LifecycleWorker.__init__(self, ctx, target, fixture=False)

    return SavingLearningWorker(ctx, target)


SAVE_STARTS = "entity_save_starts_v1"
FAILURES = "save-start-failures"
SIDE_KINDS = ("branch", "own_fight")
MAP_KIND = "map_navigation"


# main-v26: events whose room-entry save loads into a game that fails at the event's
# options (EVENT.CRYSTAL_SPHERE: 96% of save-start fallbacks in main-v23 to main-v25, a
# native NullReferenceException at option 1). Starts in such a room replay in full at once.
UNSAFE_SAVE_EVENTS = frozenset({"CRYSTAL_SPHERE"})


def unsafe_fallbacks(out: Path, label: str) -> int:
    """main-v27: save-start fallbacks of round ``label`` (its failure.json files in
    ``out``) whose game failed at an UNSAFE_SAVE_EVENTS event. A game loaded from any
    earlier save also fails there when it later reaches that event, not only when its
    start room is one (main-v26 skips those starts); such a game replays in full, the
    same game it would have been."""
    folder = out / FAILURES
    if not folder.is_dir():
        return 0
    marks = tuple(f"EVENT.{name} " for name in UNSAFE_SAVE_EVENTS)
    count = 0
    for path in sorted(folder.glob(f"{label}-*/failure.json")):
        try:
            error = str(json.loads(path.read_text()).get("error") or "")
        except (OSError, ValueError):
            continue
        count += any(mark in error for mark in marks)
    return count


def event_id(step: dict[str, Any]) -> str | None:
    """The public event id of a recorded step's first menu, if it is an event."""
    if step["facts"].get("kind") != "event_option" or not step["factors"]:
        return None
    from spireshift.entity_policy import unpack

    public = unpack(step["factors"][0][0])
    context = (public["context"]["interaction"].get("content") or {}).get("context") or {}
    value = context.get("event_id") if isinstance(context, dict) else None
    return None if value is None else str(value)


def map_row(episode: dict[str, Any], t: int) -> int | None:
    """The frame index of the last map screen before step t whose room step t lies in.

    None when no map screen comes before step t, that map step has more than one answer
    factor, or the room is an event whose save does not load safely (UNSAFE_SAVE_EVENTS):
    a save start then does not apply."""
    from spireshift.entity_sources import frame_offsets

    offsets = frame_offsets(episode)
    for u in range(t - 1, -1, -1):
        step = episode["steps"][u]
        if step["facts"].get("kind") == MAP_KIND:
            if any(
                event_id(episode["steps"][v]) in UNSAFE_SAVE_EVENTS for v in range(u + 1, t + 1)
            ):
                return None
            return offsets[u] if len(step["factors"]) == 1 else None
    return None


def tidy_failures(out: Path, before_round: int) -> int:
    """main-v26: delete the game logs (``probe``) of save-start failures from rounds before
    ``before_round``, keeping each failure.json (what failed). Returns folders tidied."""
    folder = Path(out) / FAILURES
    if not folder.is_dir():
        return 0
    tidied = 0
    for aside in folder.iterdir():
        name = aside.name
        if not (name.startswith("r") and name[1:5].isdigit() and int(name[1:5]) < before_round):
            continue
        probe = aside / "probe"
        if probe.is_dir():
            shutil.rmtree(probe)
            tidied += 1
    return tidied


def entry_save(map_save: str, chosen: dict[str, Any]) -> str:
    """The game's room-entry save, made from a save taken on the map before the move.

    ``chosen`` is the map candidate the recorded game answered. The game writes its own
    save when a map point is entered, before the room is made: the run as it was on the
    map, with the new point visited and no finished room pending."""
    properties = (chosen.get("subject") or {}).get("properties") or {}
    col, row = properties.get("col"), properties.get("row")
    if type(col) is not int or type(row) is not int:
        raise ValueError("The recorded map answer is not a move to a map point")
    doc = json.loads(map_save)
    if not isinstance(doc, dict) or "pre_finished_room" not in doc:
        raise ValueError("Unexpected continue save")
    doc.setdefault("visited_map_coords", []).append({"col": col, "row": row})
    doc["pre_finished_room"] = None
    return json.dumps(doc)


class _Pickler(pickle.Pickler):
    """Pickles replay state without the player's model or the screen-id memo: both are
    the side game's own (same weights file, and the memo only caches screen ids)."""

    def __init__(self, file: io.BytesIO, player: Any, ids: Any) -> None:
        super().__init__(file, protocol=pickle.HIGHEST_PROTOCOL)
        self.player, self.ids = player, ids

    def persistent_id(self, obj: Any) -> str | None:
        if obj is self.player:
            return "player"
        if obj is self.ids:
            return "ids"
        return None


class _Unpickler(pickle.Unpickler):
    def __init__(self, file: io.BytesIO, player: Any, ids: Any) -> None:
        super().__init__(file)
        self.player, self.ids = player, ids

    def persistent_load(self, pid: Any) -> Any:
        if pid == "player":
            return self.player
        if pid == "ids":
            return self.ids
        raise pickle.UnpicklingError("Unknown persistent reference in a save start")


def pack_state(state: dict[str, Any], player: Any, ids: Any) -> bytes:
    buffer = io.BytesIO()
    _Pickler(buffer, player, ids).dump(state)
    return buffer.getvalue()


def unpack_state(blob: bytes, player: Any, ids: Any) -> dict[str, Any]:
    ids.clear()
    state: dict[str, Any] = _Unpickler(io.BytesIO(blob), player, ids).load()
    return state


def adopt_prefix(source: Any, recorded: list[Any]) -> None:
    """Give a carried replay the side game's own recorded prefix.

    A prefix job replays the longest prefix of its source game's side games, so the
    replay it carries lists answers past a shorter side game's start. Everything it has
    replayed must agree with the side game's own record; from here on it replays that
    record, so the start check (every recorded answer replayed) holds as in a full replay."""
    from spireshift.entity_policy import ReplayChooser

    chooser = source.core.chooser
    own = tuple((str(d), int(a)) for d, a in recorded)
    if not isinstance(chooser, ReplayChooser):
        raise ValueError("A save start carries no recorded replay")
    if (
        chooser.position > len(own)
        or chooser.recorded[: chooser.position] != own[: chooser.position]
    ):
        raise ValueError("A save start's replay differs from its side game's prefix")
    chooser.recorded = own


def prefix_saves(job: dict[str, Any]) -> dict[int, dict[str, Any]]:
    """Replay a source game's recorded prefix once; save at each declared map row.

    Returns {map row: {"row": first row after the move, "save": room-entry save,
    "state": replay bookkeeping}}. Runs in a game process (entity_game.init_worker)."""
    from spireshift.entity_choice_fast import (
        CONVERTER_V2,
        SPEEDUPS_V2,
        SPEEDUPS_V3,
        EntityConverterBridge,
        ScreenIds,
    )
    from spireshift.entity_encoder import ENCODER_V3
    from spireshift.entity_fight import fight_rule
    from spireshift.entity_game import WORKER, load_player, recorded_source, startup_slot
    from spireshift.entity_map import MapMemory
    from spireshift.entity_pooled_game import PooledGame
    from spireshift.native_lookahead_diagnostic_v1 import STARTUP

    ctx, root = WORKER["ctx"], WORKER["root"]
    fight_step = fight_rule(job.get("fight_rule"))
    rows = sorted(int(m) for m in job["map_rows"])
    recorded = job["start"]["recorded"]
    if not rows or rows[-1] >= len(recorded):
        raise ValueError("Declare map rows inside the recorded prefix")
    player = load_player(job["model_path"], False)
    memory = (
        MapMemory(bool(job.get("damage_facts")))
        if player.module.config.encoder == ENCODER_V3
        else None
    )
    ids = ScreenIds(job.get("verify_screen_ids", False))
    source = recorded_source(player, job, ids)
    target = Path(job["out"]) / "probes" / job["tag"]
    target.mkdir(parents=True)
    saves: dict[int, dict[str, Any]] = {}
    out = Path(job["out"])
    pooled = job.get("speedups") == SPEEDUPS_V3
    native: Any
    converter: Any
    held: PooledGame | None = None
    waits = not pooled or PooledGame.needs_start(out)
    with startup_slot(out / "startup-slots") if waits else nullcontext(), STARTUP:
        if pooled:
            native = converter = held = PooledGame(ctx, out, target / "worker")
        else:
            native = saving_worker(ctx, target / "worker")
            converter = EntityConverterBridge(
                root,
                ctx["node"],
                target / "converter.log",
                *((CONVERTER_V2, "none") if job.get("speedups") == SPEEDUPS_V2 else ()),
            )
    boundary = time.monotonic() + job.get("wall_seconds", 900)
    try:
        current = native.request("mount", seed=job["seed"], timeout=25)
        inside, here, encounter = False, None, None
        for row in range(rows[-1] + 1):
            frame = converter.project(current["snapshot"], current["reads"], None, boundary)
            if frame["terminal"]:
                raise ValueError("The recorded prefix ended early")
            public = frame["public_input"]
            now, here = fight_step(public, inside, here)
            if memory is not None:
                frame = memory.frame(frame, now)
                public = frame["public_input"]
            if now and not inside:
                encounter = (public["context"]["interaction"]["content"].get("context") or {}).get(
                    "encounter_type"
                )
            inside = now
            map_save = None
            if row in rows:
                if public["context"]["interaction"]["kind"] != MAP_KIND:
                    raise ValueError("A declared map row is not a map screen")
                map_save = native.request("save", timeout=20)["save_json"]
            choice = source.choose(frame)
            if memory is not None:
                memory.chosen(public, choice["action_index"])
            binding = frame["actions"][choice["action_index"]]
            successor = native.request(
                "step",
                snapshot_id=current["snapshot"]["snapshot_id"],
                action_index=binding["raw_index"],
                timeout=20,
            )
            receipt = {
                "binding_id": frame["binding_id"],
                "delivery": "delivered",
                "delivery_domain": successor["delivery_domain"],
                "bound_action_id": binding["bound_action_id"],
                "runtime_instance_id": frame["observation"]["runtime_instance_id"],
                "before_snapshot_id": frame["observation"]["snapshot_id"],
                "successor_snapshot_id": successor["snapshot"]["snapshot_id"],
            }
            source.acknowledge(receipt)
            converter.commit(choice, receipt, boundary)
            current = successor
            if map_save is not None:
                chosen = public["candidates"][choice["action_index"]]
                try:
                    save = entry_save(map_save, chosen)
                except ValueError:
                    continue  # not a map move: its starts replay in full
                state = {
                    "source": source,
                    "memory": memory,
                    "inside": inside,
                    "here": here,
                    "encounter": encounter,
                }
                saves[row] = {
                    "row": row + 1,
                    "save": save,
                    "state": pack_state(state, player, ids),
                }
        if held is not None:
            held.finish()
        else:
            shutdown = native.close()
            converter.close()
            if shutdown.get("clean_exit") is not True or shutdown.get("runtime_errors"):
                raise ValueError("A native worker did not shut down cleanly; preserve it")
    finally:
        converter.stop()
        native.stop()
    shutil.rmtree(target)
    return saves


def resumed(job: dict[str, Any], saves: dict[int, dict[str, Any]] | None) -> dict[str, Any]:
    """The side job to submit: from its map row's save when there is one, else as declared."""
    row = job["start"].get("map_row")
    if saves is None or row is None or row not in saves:
        return job
    return {**job, "resume": saves[row]}


def failure_folder(job: dict[str, Any]) -> Path:
    return Path(str(job["out"])) / FAILURES / str(job["tag"])


def rename_earlier_failure(out: Path, tag: str) -> bool:
    """An earlier try's save-start failure for this game (a round stopped and played
    again), renamed ``<tag>-earlier[-n]`` beside it so the new try has its own folder."""
    folder = Path(out) / FAILURES / tag
    if not folder.exists():
        return False
    target = folder.with_name(f"{tag}-earlier")
    n = 1
    while target.exists():
        n += 1
        target = folder.with_name(f"{tag}-earlier-{n}")
    os.replace(folder, target)
    return True


def episode_from_save(job: dict[str, Any]) -> bytes:
    """A side game from its save, packed as ``entity_game.packed_episode`` packs it.

    If it fails, its probe folder is set aside and the declared job plays in full: the
    same game and record the round has without save starts."""
    from spireshift.entity_game import episode
    from spireshift.entity_round_games import pack

    result = episode(job)
    if result.get("status") == "failed" and "resume" in job:
        aside = failure_folder(job)
        rename_earlier_failure(Path(job["out"]), str(job["tag"]))
        aside.mkdir(parents=True)
        (aside / "failure.json").write_text(json.dumps(result, indent=1, default=str) + "\n")
        probe = Path(job["out"]) / "probes" / job["tag"]
        if probe.exists():
            os.replace(probe, aside / "probe")
        if "lent" not in job:  # main-v39: a lent deck exists only in the save
            result = episode({k: v for k, v in job.items() if k != "resume"})
    return pack(result)


def prefix_jobs(
    jobs: list[dict[str, Any]], label: str, token: str
) -> tuple[list[dict[str, Any]], dict[int, int]]:
    """One prefix job per source game with save starts, and each side job's prefix job.

    A side job takes part when it is a declared side kind with a map row; its source game's
    prefix job replays the longest of their prefixes and saves at each of their map rows."""
    groups: dict[str, list[int]] = {}
    for index, job in enumerate(jobs):
        start = job.get("start") or {}
        if (
            job.get("kind") in SIDE_KINDS
            and job.get("speedups")
            and start.get("map_row") is not None
        ):
            groups.setdefault(job["seed"], []).append(index)
    from spireshift.entity_choice_fast import SPEEDUPS_V2, SPEEDUPS_V3

    newer = (SPEEDUPS_V2, SPEEDUPS_V3)
    prefixes: list[dict[str, Any]] = []
    owner: dict[int, int] = {}
    for seed, members in groups.items():
        longest = max(members, key=lambda i: len(jobs[i]["start"]["recorded"]))
        base = jobs[longest]
        recorded = base["start"]["recorded"]
        for i in members:
            if jobs[i]["start"]["recorded"] != recorded[: len(jobs[i]["start"]["recorded"])]:
                raise ValueError("Side games of one source game have different prefixes")
        rows = sorted({int(jobs[i]["start"]["map_row"]) for i in members})
        prefixes.append(
            {
                "kind": "prefix",
                "seed": seed,
                "start": {"recorded": recorded},
                "map_rows": rows,
                "model_path": base["model_path"],
                "cycle_guard": base.get("cycle_guard", "v2"),
                # Whatever shapes the screens the source game was recorded with.
                **{k: base[k] for k in ("fight_rule", "damage_facts") if base.get(k)},
                **({"speedups": base["speedups"]} if base["speedups"] in newer else {}),
                "out": base["out"],
                "tag": f"{label}-prefix-{token}-{seed[-6:]}",
            }
        )
        for i in members:
            owner[i] = len(prefixes) - 1
    return prefixes, owner


class SaveStartDispatch:
    """Submits a round's jobs, side games from their source game's saves.

    Prefix jobs go first; every job without a prefix is submitted at once, in declared
    order; a side job is submitted when its prefix job returns (from the saves, or in full
    when that prefix job failed). Each declared job gets a future in declared order."""

    def __init__(
        self,
        pool: ProcessPoolExecutor,
        episode: Callable[[dict[str, Any]], Any],
        prefix: Callable[[dict[str, Any]], Any],
        from_save: Callable[[dict[str, Any]], Any] | None = None,
    ) -> None:
        self.pool, self.episode, self.prefix = pool, episode, prefix
        self.from_save = episode if from_save is None else from_save
        self.stats = {"prefix_jobs": 0, "from_saves": 0, "in_full": 0, "prefix_failed": 0}
        self.resumed: list[dict[str, Any]] = []  # jobs submitted from a save
        self.lock = threading.Lock()

    def fell_back(self) -> int:
        """Side games from saves that failed and were played again in full."""
        with self.lock:
            return sum(failure_folder(job).exists() for job in self.resumed)

    def submit(self, jobs: dict[int, dict[str, Any]], label: str) -> dict[int, Future[Any]]:
        """Futures for ``jobs`` ({declared index: job}), keyed by the same index."""
        order = sorted(jobs)
        listed = [jobs[i] for i in order]
        prefixes, owner = prefix_jobs(listed, label, os.urandom(4).hex())
        self.stats["prefix_jobs"] += len(prefixes)
        futures: dict[int, Future[Any]] = {}
        dependents: dict[int, list[tuple[int, Future[Any]]]] = {}
        prefix_futures = [self.pool.submit(self.prefix, p) for p in prefixes]
        for position, index in enumerate(order):
            if position in owner:
                proxy: Future[Any] = Future()
                proxy.set_running_or_notify_cancel()
                futures[index] = proxy
                dependents.setdefault(owner[position], []).append((index, proxy))
            else:
                futures[index] = self.pool.submit(self.episode, jobs[index])
        for p, future in enumerate(prefix_futures):
            members = dependents.get(p, [])
            future.add_done_callback(partial(self._prefix_done, members=members, jobs=jobs))
        return futures

    def _prefix_done(
        self,
        future: Future[Any],
        members: list[tuple[int, Future[Any]]],
        jobs: dict[int, dict[str, Any]],
    ) -> None:
        # Runs in the pool's result thread: hand the submissions to a thread of our own.
        threading.Thread(
            target=self._submit_members, args=(future, members, jobs), daemon=True
        ).start()

    def _submit_members(
        self,
        future: Future[Any],
        members: list[tuple[int, Future[Any]]],
        jobs: dict[int, dict[str, Any]],
    ) -> None:
        try:
            saves: dict[int, dict[str, Any]] | None = future.result()
        except Exception as error:
            saves = None
            print(f"A prefix job failed (its side games play in full): {error!r}", flush=True)
        if saves is None:
            with self.lock:
                self.stats["prefix_failed"] += 1
        for index, proxy in members:
            job = resumed(jobs[index], saves)
            from_save = "resume" in job
            with self.lock:
                self.stats["from_saves" if from_save else "in_full"] += 1
                if from_save:
                    self.resumed.append({"out": job["out"], "tag": job["tag"]})
            try:
                inner = self.pool.submit(self.from_save if from_save else self.episode, job)
            except Exception as error:  # the pool is shutting down
                proxy.set_exception(error)
                continue
            inner.add_done_callback(partial(_chain, proxy=proxy))


def _chain(inner: Future[Any], proxy: Future[Any]) -> None:
    # A stop cancels side games that never started (pool.shutdown(cancel_futures=True)).
    # The proxy must still finish, or the round's game writer waits for it forever.
    if inner.cancelled():
        proxy.set_exception(CancelledError("cancelled before it started"))
        return
    error = inner.exception()
    if error is not None:
        proxy.set_exception(error)
    else:
        proxy.set_result(inner.result())
