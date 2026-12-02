"""Where a training run's memory goes, sampled in the background; it never changes training.

A daemon thread samples, every few seconds, the learner's own resident memory and
that of every process it started (game workers and the game and converter they
start), grouped by process name, plus the machine's free memory and swap. Each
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


class MemoryWatch:
    def __init__(self, every: float = SAMPLE_SECONDS) -> None:
        self.every = every
        self.process = psutil.Process()
        self.lock = threading.Lock()
        self.stopping = threading.Event()
        self.thread: threading.Thread | None = None
        self.marks: dict[str, float] = {}
        self.began = time.monotonic()
        self.reset()

    def reset(self) -> None:
        self.samples = 0
        self.failed_samples = 0
        self.learner_peak = 0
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
            groups: dict[str, dict[str, int]] = {}
            for child in self.process.children(recursive=True):
                try:
                    name = child.name().lower() or "unnamed"
                    resident = child.memory_info().rss
                except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                    continue  # a game ending between listing and reading
                group = groups.setdefault(name, {"count": 0, "resident": 0, "largest": 0})
                group["count"] += 1
                group["resident"] += resident
                group["largest"] = max(group["largest"], resident)
            system, swap = psutil.virtual_memory(), psutil.swap_memory()
        except Exception:  # noqa: BLE001 - logging must never stop training
            with self.lock:
                self.failed_samples += 1
            return
        children = sum(g["resident"] for g in groups.values())
        with self.lock:
            self.samples += 1
            self.learner_peak = max(self.learner_peak, learner)
            if learner + children > self.together_peak:
                self.together_peak = learner + children
                self.at_together_peak = {
                    "learner": gib(learner),
                    "processes": {
                        name: {
                            "count": g["count"],
                            "resident": gib(g["resident"]),
                            "largest": gib(g["largest"]),
                        }
                        for name, g in sorted(groups.items(), key=lambda x: -x[1]["resident"])
                    },
                    "swap_used": gib(swap.used),
                    "system_available": gib(system.available),
                }
            self.swap_peak = max(self.swap_peak, swap.used)
            if self.available_least is None or system.available < self.available_least:
                self.available_least = system.available

    def mark(self, point: str) -> None:
        """The learner's resident memory right now, under a name for this point of the round."""
        with contextlib.suppress(psutil.Error):
            self.marks[point] = gib(self.process.memory_info().rss)

    def report(self, holdings: dict[str, Any] | None = None) -> dict[str, Any]:
        """Everything since the previous report, then start a new window."""
        self.sample()
        with self.lock:
            out: dict[str, Any] = {
                "seconds": round(time.monotonic() - self.began, 1),
                "samples": self.samples,
                "failed_samples": self.failed_samples,
                "learner_peak": gib(self.learner_peak),
                "together_peak": gib(self.together_peak),
                "at_together_peak": self.at_together_peak,
                "swap_peak": gib(self.swap_peak),
                "system_available_least": None
                if self.available_least is None
                else gib(self.available_least),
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
