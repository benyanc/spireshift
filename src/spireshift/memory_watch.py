"""Where a training run's memory goes, sampled in the background; it never changes training.

A daemon thread samples, every few seconds, the learner's own memory and that of
every process it started (game workers and the game and converter they
start), grouped by process name, plus the machine's free memory and swap. Each process is
read both as resident memory and as its whole footprint, which also counts the
parts the system has compressed or swapped out. Each
report covers the time since the previous one: the highest learner memory, the
moment the learner and its processes together held the most (with the breakdown
at that moment), the most swap and the least free memory. The learner also marks
its memory at chosen points of a round, and at report time lists what it holds:
the model, the smoothed copy, the optimizer state, the C allocator's bytes in use
versus held from the system, and how many Python containers are alive.

Only memory is read. No random numbers are drawn, no tensors are touched from the
thread, and a failed sample is counted and skipped, so training results are the
same with or without it.
"""

from __future__ import annotations

import contextlib
import ctypes
import ctypes.util
import gc
import sys
import threading
import time
from typing import Any

import psutil
import torch

GIB = 1024**3
SAMPLE_SECONDS = 2.0


def gib(value: float) -> float:
    return round(value / GIB, 3)


def tensor_bytes(tensors: Any) -> int:
    total = 0
    for t in tensors:
        if isinstance(t, torch.Tensor):
            total += t.numel() * t.element_size()
    return total


def optimizer_bytes(optimizer: torch.optim.Optimizer) -> int:
    return sum(tensor_bytes(state.values()) for state in optimizer.state.values())


class _MacMallocStatistics(ctypes.Structure):
    _fields_ = [
        ("blocks_in_use", ctypes.c_uint),
        ("size_in_use", ctypes.c_size_t),
        ("max_size_in_use", ctypes.c_size_t),
        ("size_allocated", ctypes.c_size_t),
    ]


class _Mallinfo2(ctypes.Structure):
    _fields_ = [
        (name, ctypes.c_size_t)
        for name in (
            "arena",
            "ordblks",
            "smblks",
            "hblks",
            "hblkhd",
            "usmblks",
            "fsmblks",
            "uordblks",
            "fordblks",
            "keepcost",
        )
    ]


def allocator() -> dict[str, float] | None:
    """C heap bytes in use versus bytes the allocator holds from the system.

    A large gap means freed memory is kept by the allocator (and still counts as
    resident) rather than given back, which looks like growth but is not a leak.
    """
    try:
        if sys.platform == "darwin":
            libc = ctypes.CDLL(ctypes.util.find_library("c"))
            stats = _MacMallocStatistics()
            libc.malloc_zone_statistics(None, ctypes.byref(stats))  # None: all zones summed
            return {
                "in_use": gib(stats.size_in_use),
                "held": gib(stats.size_allocated),
                "most_in_use": gib(stats.max_size_in_use),
            }
        if sys.platform.startswith("linux"):
            libc = ctypes.CDLL(ctypes.util.find_library("c"))
            if not hasattr(libc, "mallinfo2"):
                return None
            libc.mallinfo2.restype = _Mallinfo2
            info = libc.mallinfo2()
            return {
                "in_use": gib(info.uordblks + info.hblkhd),
                "held": gib(info.arena + info.hblkhd),
            }
    except (OSError, AttributeError, TypeError):
        return None
    return None


def release_free_memory() -> float | None:
    """Hand memory the C allocator holds but no longer uses back to the system (GiB).

    Freed memory otherwise stays with the process and counts against the Mac's
    memory until it is reused. Nothing in use is touched.
    """
    try:
        libc = ctypes.CDLL(ctypes.util.find_library("c"))
        if sys.platform == "darwin":
            libc.malloc_zone_pressure_relief.restype = ctypes.c_size_t
            released = libc.malloc_zone_pressure_relief(None, ctypes.c_size_t(0))
            return gib(released)
        if sys.platform.startswith("linux") and hasattr(libc, "malloc_trim"):
            libc.malloc_trim(ctypes.c_size_t(0))
            return None  # glibc reports only whether something was released
    except (OSError, AttributeError, TypeError):
        return None
    return None


class _RusageInfoV0(ctypes.Structure):
    _fields_ = [
        ("uuid", ctypes.c_uint8 * 16),
        *(
            (name, ctypes.c_uint64)
            for name in (
                "user_time",
                "system_time",
                "pkg_idle_wkups",
                "interrupt_wkups",
                "pageins",
                "wired_size",
                "resident_size",
                "phys_footprint",
                "proc_start_abstime",
                "proc_exit_abstime",
            )
        ),
    ]


_LIBPROC: Any = None


def footprint(pid: int, resident: int) -> int:
    """A process's whole memory, including parts compressed or swapped out.

    Resident memory alone shrinks when the system squeezes a waiting process, so a
    learner that is mostly in swap looks small. On macOS this is the footprint that
    Activity Monitor shows as Memory; on Linux, resident plus swapped. Falls back to
    resident when neither can be read.
    """
    global _LIBPROC
    try:
        if sys.platform == "darwin":
            if _LIBPROC is None:
                _LIBPROC = ctypes.CDLL(ctypes.util.find_library("proc"))
            info = _RusageInfoV0()
            if _LIBPROC.proc_pid_rusage(pid, 0, ctypes.byref(info)) == 0:
                return int(info.phys_footprint)
        elif sys.platform.startswith("linux"):
            with open(f"/proc/{pid}/status") as status:
                for line in status:
                    if line.startswith("VmSwap:"):
                        return resident + int(line.split()[1]) * 1024
    except (OSError, AttributeError, TypeError, ValueError):
        pass
    return resident


class MemoryWatch:
    def __init__(self, every: float = SAMPLE_SECONDS) -> None:
        self.every = every
        self.process = psutil.Process()
        self.lock = threading.Lock()
        self.stopping = threading.Event()
        self.thread: threading.Thread | None = None
        self.marks: dict[str, dict[str, float]] = {}
        self.phase = "starting"  # what the learner is doing, set by the learner
        self.began = time.monotonic()
        self.reset()

    def reset(self) -> None:
        self.samples = 0
        self.failed_samples = 0
        self.learner_peak = 0
        self.learner_footprint_peak = 0
        self.learner_footprint_peak_phase: str | None = None
        self.together_peak = 0
        self.at_together_peak: dict[str, Any] = {}
        self.swap_peak = 0
        self.available_least: int | None = None

    def start(self) -> MemoryWatch:
        self.thread = threading.Thread(target=self.run, name="memory-watch", daemon=True)
        self.thread.start()
        return self

    def stop(self) -> None:
        self.stopping.set()
        if self.thread is not None:
            self.thread.join(timeout=10)

    def run(self) -> None:
        while not self.stopping.wait(self.every):
            self.sample()

    def sample(self) -> None:
        try:
            learner = self.process.memory_info().rss
            learner_whole = footprint(self.process.pid, learner)
            groups: dict[str, dict[str, int]] = {}
            for child in self.process.children(recursive=True):
                try:
                    name = child.name().lower() or "unnamed"
                    resident = child.memory_info().rss
                except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                    continue  # a game ending between listing and reading
                whole = footprint(child.pid, resident)
                group = groups.setdefault(
                    name, {"count": 0, "resident": 0, "footprint": 0, "largest": 0}
                )
                group["count"] += 1
                group["resident"] += resident
                group["footprint"] += whole
                group["largest"] = max(group["largest"], whole)
            system, swap = psutil.virtual_memory(), psutil.swap_memory()
        except Exception:  # noqa: BLE001 - logging must never stop training
            with self.lock:
                self.failed_samples += 1
            return
        children = sum(g["footprint"] for g in groups.values())
        with self.lock:
            self.samples += 1
            self.learner_peak = max(self.learner_peak, learner)
            if learner_whole > self.learner_footprint_peak:
                self.learner_footprint_peak = learner_whole
                self.learner_footprint_peak_phase = self.phase
            if learner_whole + children > self.together_peak:
                self.together_peak = learner_whole + children
                self.at_together_peak = {
                    "learner": gib(learner),
                    "learner_footprint": gib(learner_whole),
                    "processes": {
                        name: {
                            "count": g["count"],
                            "resident": gib(g["resident"]),
                            "footprint": gib(g["footprint"]),
                            "largest": gib(g["largest"]),
                        }
                        for name, g in sorted(groups.items(), key=lambda x: -x[1]["footprint"])
                    },
                    "swap_used": gib(swap.used),
                    "system_available": gib(system.available),
                }
            self.swap_peak = max(self.swap_peak, swap.used)
            if self.available_least is None or system.available < self.available_least:
                self.available_least = system.available

    def mark(self, point: str, released: float | None = None) -> None:
        """The learner's memory right now, under a name for this point of the round."""
        with contextlib.suppress(psutil.Error):
            resident = self.process.memory_info().rss
            self.marks[point] = {
                "resident": gib(resident),
                "footprint": gib(footprint(self.process.pid, resident)),
            }
            if released is not None:
                self.marks[point]["released"] = released

    def report(self, holdings: dict[str, Any] | None = None) -> dict[str, Any]:
        """Everything since the previous report, then start a new window."""
        self.sample()
        with self.lock:
            out: dict[str, Any] = {
                "seconds": round(time.monotonic() - self.began, 1),
                "samples": self.samples,
                "failed_samples": self.failed_samples,
                "learner_peak": gib(self.learner_peak),
                "learner_footprint_peak": gib(self.learner_footprint_peak),
                "learner_footprint_peak_phase": self.learner_footprint_peak_phase,
                "together_peak": gib(self.together_peak),
                "at_together_peak": self.at_together_peak,
                "swap_peak": gib(self.swap_peak),
                "system_available_least": None
                if self.available_least is None
                else gib(self.available_least),
                "system_total": gib(psutil.virtual_memory().total),
            }
            self.reset()
        out["learner_at"] = self.marks
        self.marks = {}
        self.began = time.monotonic()
        if holdings is not None:
            out["learner_holds"] = holdings
        return out


def learner_holdings(
    model: torch.nn.Module,
    ema: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    **counts: int,
) -> dict[str, Any]:
    """What the learner holds at the end of a round, read without changing anything."""
    return {
        "model": gib(tensor_bytes(model.parameters()) + tensor_bytes(model.buffers())),
        "ema": gib(tensor_bytes(ema.parameters()) + tensor_bytes(ema.buffers())),
        "optimizer": gib(optimizer_bytes(optimizer)),
        "allocator": allocator(),
        "python_containers": len(gc.get_objects()),
        **counts,
    }
