"""Refuse to start a SpireShift run when the disk is nearly full.

This module uses only the standard library. ``storage_retention install`` copies it into
the project's virtual environment with a ``.pth`` line, so every interpreter checks free
space at startup without any run script or pinned project file having to call it. Only
``python -m spireshift.<module>`` and ``python scripts/<name>.py`` from this checkout are
checked; storage tools, tests, linters and multiprocessing workers are left alone.
"""

from __future__ import annotations

import os
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path

DEFAULT_FLOOR_GIB = 30
OVERRIDE = "SPIRESHIFT_ALLOW_LOW_DISK"
EXIT_LOW_DISK = 75
EXEMPT_PREFIXES = ("spireshift.storage_",)
# Interpreter options that consume the following argument.
_WITH_VALUE = {"-W", "-X", "-Q"}


def target(argv: Sequence[str]) -> tuple[str, str] | None:
    """Return ("module", name) or ("script", path) for an interpreter command line."""
    args = list(argv[1:])
    i = 0
    while i < len(args):
        arg = args[i]
        if arg == "-m" and i + 1 < len(args):
            return ("module", args[i + 1])
        if arg.startswith("-m") and len(arg) > 2:
            return ("module", arg[2:])
        if arg in {"-c", "-"}:
            return None
        if arg.startswith("-c"):
            return None
        if arg in _WITH_VALUE:
            i += 2
            continue
        if arg.startswith("-"):
            i += 1
            continue
        return ("script", arg)
    return None


def applies(argv: Sequence[str], root: Path) -> bool:
    found = target(argv)
    if found is None:
        return False
    kind, value = found
    if kind == "module":
        return value.startswith("spireshift.") and not value.startswith(EXEMPT_PREFIXES)
    try:
        script = Path(value).resolve()
    except OSError:
        return False
    return script.suffix == ".py" and script.parent == (root / "scripts").resolve()


def message(free: int, floor_gib: int, root: Path) -> str:
    return (
        f"SpireShift storage guard: only {free / 2**30:.1f} GiB free, below the "
        f"{floor_gib} GiB floor. Free space before starting a run:\n"
        f"  {root}/.venv/bin/python -B -m spireshift.storage_retention plan\n"
        f"Set {OVERRIDE}=1 to start anyway."
    )


def check(argv: Sequence[str], root: Path, floor_gib: int = DEFAULT_FLOOR_GIB) -> str | None:
    """Return a refusal message, or None when the run may start."""
    if os.environ.get(OVERRIDE) == "1" or not applies(argv, root):
        return None
    try:
        free = shutil.disk_usage(root).free
    except OSError:
        return None
    if free >= floor_gib * 2**30:
        return None
    return message(free, floor_gib, root)


def startup(root: str, floor_gib: int = DEFAULT_FLOOR_GIB) -> None:
    """Interpreter-startup entry point used by the installed hook."""
    try:
        refusal = check(getattr(sys, "orig_argv", sys.argv), Path(root), floor_gib)
    except Exception:  # noqa: BLE001 - a guard bug must never break unrelated Python
        return
    if refusal is not None:
        sys.stderr.write(refusal + "\n")
        sys.stderr.flush()
        os._exit(EXIT_LOW_DISK)
