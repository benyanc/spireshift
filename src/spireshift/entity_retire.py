"""Compact finished entity-learning runs so each new version does not leave gigabytes behind.

Each run tidies itself while it plays (two rounds of game saves, twelve rounds of critic
history, save-start failure logs), but nothing tidied a run once a later version replaced it:
every finished main or control run kept its optimizer state, critic history, last round's
game saves and failed-game logs, about 3-5 GB per version. At the start of a run, this drops
those four bulky parts from earlier runs. Their progress records, logs, weights and failure
reasons stay. The current run, the run it continues from and any run written to recently
(possibly still running) are left alone.
"""

from __future__ import annotations

import re
import shutil
import time
from collections.abc import Iterable
from pathlib import Path

RUN_NAME = re.compile(r"^(main|control|linux-control|diagnose)-v\d+[a-z0-9-]*$")
BULKY = ("trainer-state.pt", "critic-history", "round-games", "probes")
RECENT_SECONDS = 12 * 3600


def size_of(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def newest_write(folder: Path) -> float:
    """The latest modification time among the run's top-level entries (and the folder)."""
    times = [folder.stat().st_mtime]
    times += [p.stat().st_mtime for p in folder.iterdir()]
    return max(times)


def compact_earlier_runs(
    parent: Path, keep: Iterable[Path], now: float | None = None
) -> tuple[list[str], int]:
    """Drop the bulky parts of finished runs in ``parent``; returns (runs compacted, bytes)."""
    if not parent.is_dir():
        return [], 0
    kept = {Path(k).resolve() for k in keep}
    clock = time.time() if now is None else now
    compacted: list[str] = []
    freed = 0
    for folder in sorted(parent.iterdir()):
        if not folder.is_dir() or folder.is_symlink() or not RUN_NAME.match(folder.name):
            continue
        if folder.resolve() in kept or clock - newest_write(folder) < RECENT_SECONDS:
            continue
        targets = [folder / name for name in BULKY if (folder / name).exists()]
        failures = folder / "save-start-failures"
        if failures.is_dir():
            targets += [p / "probe" for p in failures.iterdir() if (p / "probe").is_dir()]
        if not targets:
            continue
        for target in targets:
            freed += size_of(target)
            if target.is_dir() and not target.is_symlink():
                shutil.rmtree(target)
            else:
                target.unlink()
        compacted.append(folder.name)
    return compacted, freed
