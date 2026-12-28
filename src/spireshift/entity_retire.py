"""Drop the bulky parts of runs that are done with, and never of one that can still go on.

Each run tidies itself while it plays (two rounds of game saves, twelve rounds of critic
history, save-start failure logs), but nothing tidied a run once a later version replaced it:
every main or control run kept its optimizer state, critic history, last round's game saves
and failed-game logs, about 3-5 GB per version. At the start of a run, this drops those bulky
parts from earlier runs. Their progress records, logs, weights and failure reasons stay.

A run is only touched when it is done with (main-v29's fix; before it, twelve idle hours were
enough, so starting a new run could delete a paused run's saved progress):

- it finished every round its plan declares, or
- it was retired by name: ``retired.json`` in its folder, written by a later plan's
  ``replaces`` or by ``entity_training retire``, or
- it cannot be resumed any more (rounds recorded, but no saved trainer state).

Whatever its state, a run stays whole while it is the current run or one the current run
starts from, while a run that has no saved state of its own yet would start again from it,
and while it was written to in the last twelve hours (it may still be running). A run this
module cannot read is left alone.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import time
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

RUN_NAME = re.compile(r"^(main|control|linux-control|diagnose)-v\d+[a-z0-9-]*$")
STATE = "trainer-state.pt"
BULKY = (
    STATE,
    "critic-history",
    "round-games",
    "round-games-set-aside",
    "probes",
    "probes-cut-off",
)
RECENT_SECONDS = 12 * 3600
RETIRED = "retired.json"


def size_of(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def newest_write(folder: Path) -> float:
    """The latest modification time among the run's top-level entries (and the folder)."""
    times = [folder.stat().st_mtime]
    times += [p.stat().st_mtime for p in folder.iterdir()]
    return max(times)


def retire(folder: Path, by: str, reason: str) -> bool:
    """Record that a run will not be resumed; False when it was already retired."""
    if not RUN_NAME.match(folder.name) or not folder.is_dir():
        raise ValueError(f"No run folder to retire: {folder.name}")
    marker = folder / RETIRED
    if marker.exists():
        return False
    stamps = newest_write(folder)
    marker.write_text(
        json.dumps(
            {
                "by": by,
                "reason": reason,
                "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "last_write_before": round(stamps, 1),
            },
            indent=1,
        )
        + "\n"
    )
    return True


def retirement(folder: Path) -> str | None:
    """Why the run was retired, or None."""
    try:
        note = json.loads((folder / RETIRED).read_text())
        return str(note["reason"])
    except FileNotFoundError:
        return None
    except (OSError, ValueError, KeyError, TypeError):
        return "its retirement note cannot be read"


def last_activity(folder: Path) -> float:
    """When the run itself last wrote (its retirement note does not count)."""
    marker = folder / RETIRED
    if marker.exists():
        try:
            before = float(json.loads(marker.read_text())["last_write_before"])
        except (OSError, ValueError, KeyError, TypeError):
            return newest_write(folder)
        return max([before, *(p.stat().st_mtime for p in folder.iterdir() if p != marker)])
    return newest_write(folder)


def rounds_done(folder: Path) -> int | None:
    """How many rounds the run recorded; None when its record cannot be read."""
    try:
        rounds = json.loads((folder / "progress.json").read_text())["rounds"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return len(rounds) if isinstance(rounds, list) else None


def why_kept(folder: Path, plan: Mapping[str, Any] | None) -> str | None:
    """Why an earlier run must stay whole; None when it is done with."""
    if (folder / RETIRED).exists():
        return None
    done = rounds_done(folder)
    if done is None:
        # Nothing recorded: an unreadable or unknown folder with a state is left alone.
        return "its record cannot be read" if (folder / STATE).exists() else None
    if done and not (folder / STATE).exists():
        return None  # it cannot be resumed any more
    if plan is None:
        return "its plan is not known"
    if done < int(plan["rounds"]):
        return f"it can be resumed after round {done} of {plan['rounds']}"
    return None


def sources(plan: Mapping[str, Any] | None) -> list[str]:
    """The names of the runs a plan starts from (state, weights and critic)."""
    origin = (plan or {}).get("continue_from") or {}
    areas = [origin.get("area"), (origin.get("state_from") or {}).get("area")]
    return [Path(a).name for a in areas if a]


def compact_earlier_runs(
    parent: Path,
    keep: Iterable[Path],
    plans: Mapping[str, Mapping[str, Any]],
    now: float | None = None,
    finished_check: str | None = None,
) -> tuple[list[str], int, dict[str, str]]:
    """Drop the bulky parts of runs in ``parent`` that are done with.

    ``plans`` gives each run name its plan (its rounds and what it starts from).
    ``finished_check`` names the current run's own control: finished, it is dropped
    without the twelve-hour wait. Returns (runs compacted, bytes, why others stayed)."""
    if not parent.is_dir():
        return [], 0, {}
    kept = {Path(k).resolve() for k in keep}
    clock = time.time() if now is None else now
    folders = [
        f
        for f in sorted(parent.iterdir())
        if f.is_dir() and not f.is_symlink() and RUN_NAME.match(f.name)
    ]
    # A run that has not saved a state of its own starts again from the runs it began with.
    needed = {
        name
        for f in folders
        if not (f / RETIRED).exists() and (f / "progress.json").exists()
        if not (f / STATE).exists() and not rounds_done(f)
        for name in sources(plans.get(f.name))
    }
    compacted: list[str] = []
    reasons: dict[str, str] = {}
    freed = 0
    for folder in folders:
        targets = [folder / name for name in BULKY if (folder / name).exists()]
        failures = folder / "save-start-failures"
        if failures.is_dir():
            targets += [p / "probe" for p in failures.iterdir() if (p / "probe").is_dir()]
        if not targets or folder.resolve() in kept:
            continue
        reason = why_kept(folder, plans.get(folder.name))
        if reason is None and folder.name in needed:
            reason = "another run would start again from it"
        idle = clock - last_activity(folder)
        if reason is None and idle < RECENT_SECONDS and folder.name != finished_check:
            reason = "it was written to in the last 12 hours"
        if reason is not None:
            reasons[folder.name] = reason
            continue
        for target in targets:
            freed += size_of(target)
            if target.is_dir() and not target.is_symlink():
                shutil.rmtree(target)
            else:
                target.unlink()
        compacted.append(folder.name)
    return compacted, freed, reasons


PROBE_ROUND = re.compile(r"^(?:dev-ema-)?r(\d{4})(?:-|$)")


def tidy_probes(out: Path, through_round: int) -> int:
    """Drop the game logs of rounds up to ``through_round`` from a run that is playing: the
    games it kept whole (nothing reads them back) and the failed ones, whose failure.json
    stays. Returns how many folders were tidied. Folders it does not know are left."""
    tidied = 0
    for area in (Path(out) / "probes", Path(out) / "probes-cut-off"):
        if not area.is_dir():
            continue
        for folder in sorted(area.iterdir()):
            named = PROBE_ROUND.match(folder.name)
            if not named or int(named[1]) > through_round or folder.is_symlink():
                continue
            if not folder.is_dir():
                continue
            if not (folder / "failure.json").exists():
                shutil.rmtree(folder)
                tidied += 1
                continue
            rest = [p for p in folder.iterdir() if p.name != "failure.json"]
            for path in rest:
                if path.is_dir() and not path.is_symlink():
                    shutil.rmtree(path)
                else:
                    path.unlink()
            tidied += bool(rest)
    return tidied


# The game host's Harmony patches go through MonoMod, which on macOS writes a copy of its
# exception helper library to /tmp (``mm-exhelper.dylib.XXXXXX``; TMPDIR is not used) in
# every game process and never deletes it. With ten workers that was about 40,000 copies a
# day, some 7 GB; macOS only empties /tmp of files older than three days, so 30+ GB stood.
MONOMOD_TMP = Path("/private/tmp") if Path("/private/tmp").is_dir() else Path("/tmp")
MONOMOD_HELPER = "mm-exhelper.dylib."
HELPER_AGE_SECONDS = 3600


def sweep_monomod_helpers(
    folder: Path = MONOMOD_TMP, older_than: float = HELPER_AGE_SECONDS, now: float | None = None
) -> tuple[int, int]:
    """Delete this user's MonoMod helper copies older than an hour; returns (files, bytes).

    A game process loads its copy when it starts, so an hour-old copy is either unused or
    already mapped (deleting a mapped library on macOS does not affect the process)."""
    if not folder.is_dir():
        return 0, 0
    clock = time.time() if now is None else now
    uid = os.getuid()
    files = freed = 0
    with os.scandir(folder) as entries:
        for entry in entries:
            if not entry.name.startswith(MONOMOD_HELPER):
                continue
            try:
                info = entry.stat(follow_symlinks=False)
                if (
                    not entry.is_file(follow_symlinks=False)
                    or info.st_uid != uid
                    or clock - info.st_mtime < older_than
                ):
                    continue
                os.unlink(entry.path)
            except OSError:
                continue  # gone already, or not ours to delete
            files += 1
            freed += info.st_size
    return files, freed
