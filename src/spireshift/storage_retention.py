"""Central artifact retention: label folders, prune finished studies, share source copies.

Commands (run from the checkout with its virtual environment):

  plan            read-only dry run; saves a plan listing every file it would delete
  apply PLAN_ID   delete exactly the reviewed plan's files, then share duplicate source copies
  lineage-capture record which artifact files the current model loaders read (kept forever)
  lineage-check   verify those files are unchanged
  label NAME L    set a retention label in configs/storage/retention-v1.toml
  install         install the startup free-space guard and the weekly sweep job
  sweep           weekly job: guard repair, lineage check, plan + apply, notify
  status          free space, guard/job state and the latest receipt

Only per-game ``*.jsonl.gz`` records inside sealed win/loss game folders of ``finished``
studies are ever deleted. Duplicate files under ``source-at-launch`` folders are replaced
by APFS clones of one copy: every path and byte stays identical, the space is shared.
"""

from __future__ import annotations

import argparse
import ctypes
import fcntl
import functools
import hashlib
import json
import os
import plistlib
import re
import shutil
import sqlite3
import subprocess
import sys
import time
import tomllib
from collections import defaultdict
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, cast

ROOT = Path(__file__).resolve().parents[2]
POLICY = Path("configs/storage/retention-v1.toml")
AREA = Path("artifacts/maintenance/retention")
LABELS = {"active", "frozen", "keep", "finished"}
PLAN_SCHEMA = "spireshift-retention-plan-v1"
RECEIPT_SCHEMA = "spireshift-retention-receipt-v1"
LINEAGE_SCHEMA = "spireshift-retention-lineage-v1"
AGENT = "com.spireshift.storage-retention"
HOOK_MODULE = "spireshift_storage_guard_hook"
SEALED_OUTCOMES = {"win", "loss"}
SNAPSHOT_DIR = "source-at-launch"


@dataclass(frozen=True)
class Policy:
    floor_gib: int
    min_age_seconds: float
    labels: dict[str, str]

    def label(self, rel: PurePosixPath) -> str | None:
        """Label of an artifacts-relative path: its longest labelled ancestor."""
        parts = rel.parts
        if parts and parts[0] == AREA.parts[1]:
            return "frozen"  # this tool's own records
        for n in range(len(parts), 0, -1):
            found = self.labels.get("/".join(parts[:n]))
            if found is not None:
                return found
        return None


def load_policy(root: Path) -> Policy:
    data = tomllib.loads((root / POLICY).read_text())
    labels = cast(dict[str, str], data.get("labels", {}))
    bad = {k: v for k, v in labels.items() if v not in LABELS}
    if bad:
        raise ValueError(f"Unknown retention labels: {bad}")
    return Policy(
        floor_gib=int(data.get("floor_gib", 30)),
        min_age_seconds=float(data.get("min_age_hours", 48)) * 3600,
        labels=dict(labels),
    )


def area(root: Path, *parts: str) -> Path:
    path = root / AREA / Path(*parts)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


@contextmanager
def locked(root: Path) -> Iterator[None]:
    with area(root, "retention.lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise SystemExit("Another retention pass is running") from error
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def write_json(path: Path, data: dict[str, Any]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")
    os.replace(tmp, path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def disk_bytes(st: os.stat_result) -> int:
    return int(getattr(st, "st_blocks", 0)) * 512 or st.st_size


def gib(n: float) -> str:
    return f"{n / 2**30:.2f} GiB"


# --- Lineage record -------------------------------------------------------------------


def _fight_curriculum_reads(root: Path) -> None:
    """Load the current model lineage exactly as the fight curriculum does."""
    from spireshift.engine_qualification import _sha_file
    from spireshift.native_a8_tactical_session import frozen
    from spireshift.native_fight_curriculum_v1 import METHOD
    from spireshift.native_normalization_inputs_v2 import context, load

    cfg = load(root)
    base = context(root, cfg)
    frozen(root, base)
    for p in (2, 3):
        _sha_file(root / cfg["workspace"] / "chunks" / f"fit-p{p}-{METHOD}-r064/shared.json")


LINEAGES: dict[str, Callable[[Path], None]] = {"fight-curriculum-v1": _fight_curriculum_reads}


def lineage_path(root: Path) -> Path:
    return area(root, "lineage-v1.json")


def capture_reads(root: Path, run: Callable[[], None]) -> tuple[set[str], set[str]]:
    """Files opened and folders listed under artifacts/ while ``run`` executes."""
    base = (root / "artifacts").resolve()
    files: set[str] = set()
    folders: set[str] = set()
    recording = [True]

    def relative(raw: object) -> str | None:
        if isinstance(raw, bytes):
            raw = os.fsdecode(raw)
        if not isinstance(raw, (str, os.PathLike)):
            return None
        try:
            rel = Path(os.path.abspath(os.fspath(raw))).relative_to(base)
        except ValueError:
            return None
        return rel.as_posix()

    def hook(event: str, args: tuple[Any, ...]) -> None:
        if not recording[0] or not args:
            return
        if event == "open":
            rel = relative(args[0])
            if rel is not None:
                files.add(rel)
        elif event in {"os.listdir", "os.scandir"}:
            rel = relative(args[0])
            if rel is not None:
                folders.add(rel)

    sys.addaudithook(hook)
    try:
        run()
    finally:
        recording[0] = False
    return files, folders


def lineage_capture(root: Path) -> dict[str, Any]:
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ.setdefault(name, "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    files: set[str] = set()
    folders: set[str] = set()
    for run in LINEAGES.values():
        got_files, got_folders = capture_reads(root, functools.partial(run, root))
        files |= got_files
        folders |= got_folders
    art = root / "artifacts"
    entries: dict[str, dict[str, Any]] = {
        rel: {"size": (art / rel).stat().st_size, "sha256": sha256(art / rel)}
        for rel in sorted(files)
        if (art / rel).is_file()
    }
    record = {
        "schema_version": LINEAGE_SCHEMA,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "lineages": sorted(LINEAGES),
        "files": entries,
        "folders": sorted(f for f in folders if (art / f).is_dir()),
        "bytes": sum(e["size"] for e in entries.values()),
    }
    write_json(lineage_path(root), record)
    return record


def lineage_load(root: Path) -> dict[str, Any]:
    path = lineage_path(root)
    if not path.exists():
        raise SystemExit(
            "No lineage record yet. Run: .venv/bin/python -B -m spireshift.storage_retention "
            "lineage-capture"
        )
    record = cast(dict[str, Any], json.loads(path.read_text()))
    if record.get("schema_version") != LINEAGE_SCHEMA:
        raise ValueError("Unknown lineage record format")
    return record


def lineage_problems(root: Path, record: dict[str, Any]) -> list[str]:
    art = root / "artifacts"
    problems = []
    for rel, entry in record["files"].items():
        path = art / rel
        if not path.is_file():
            problems.append(f"missing {rel}")
        elif path.stat().st_size != entry["size"] or sha256(path) != entry["sha256"]:
            problems.append(f"changed {rel}")
    problems += [f"missing folder {rel}" for rel in record["folders"] if not (art / rel).is_dir()]
    return problems


# --- Scanning --------------------------------------------------------------------------


@dataclass
class Scan:
    deletions: list[tuple[str, int, int, int]] = field(default_factory=list)
    kept_unsealed: list[str] = field(default_factory=list)
    snapshots: list[tuple[str, int, int]] = field(default_factory=list)
    folder_bytes: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    protected_skipped: int = 0


def sealed(chunk: Path) -> bool:
    """A game folder with a done record whose outcome is a genuine win or loss."""
    done = chunk / "done.json"
    try:
        data = json.loads(done.read_text())
    except (OSError, ValueError):
        return False
    if not isinstance(data, dict):
        return False
    result = data.get("result")
    return isinstance(result, dict) and result.get("outcome") in SEALED_OUTCOMES


def scan(root: Path, policy: Policy, protected: set[str], now: float) -> Scan:
    art = root / "artifacts"
    out = Scan()
    chunk_state: dict[str, bool] = {}
    for directory, dirs, names in os.walk(art):
        here = Path(directory)
        rel_dir = PurePosixPath(here.relative_to(art).as_posix())
        label = policy.label(rel_dir) if rel_dir.parts else None
        if label == "frozen":
            dirs.clear()
        top = rel_dir.parts[0] if rel_dir.parts else ""
        parts = rel_dir.parts
        chunk_rel: str | None = None
        if "chunks" in parts:
            i = len(parts) - 1 - parts[::-1].index("chunks")
            if i + 1 < len(parts):
                chunk_rel = "/".join(parts[: i + 2])
        for name in names:
            path = here / name
            try:
                st = path.lstat()
            except OSError:
                continue
            if not path.is_file() or path.is_symlink():
                continue
            out.folder_bytes[top or name] += disk_bytes(st)
            rel = (rel_dir / name).as_posix()
            old = now - st.st_mtime >= policy.min_age_seconds
            if SNAPSHOT_DIR in parts and label not in {"active", "frozen"} and old:
                out.snapshots.append((rel, st.st_size, disk_bytes(st)))
            if label != "finished" or chunk_rel is None or not name.endswith(".jsonl.gz"):
                continue
            if chunk_rel not in chunk_state:
                chunk = art / chunk_rel
                done = chunk / "done.json"
                chunk_state[chunk_rel] = (
                    sealed(chunk)
                    and done.exists()
                    and now - done.stat().st_mtime >= policy.min_age_seconds
                )
                if not chunk_state[chunk_rel]:
                    out.kept_unsealed.append(chunk_rel)
            if not chunk_state[chunk_rel] or not old:
                continue
            if rel in protected:
                out.protected_skipped += 1
                continue
            out.deletions.append((rel, st.st_size, st.st_mtime_ns, disk_bytes(st)))
    return out


# --- Source-copy sharing ----------------------------------------------------------------


def _clonefile() -> Callable[[bytes, bytes, int], int]:
    libc = ctypes.CDLL(None, use_errno=True)
    fn = libc.clonefile
    fn.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
    fn.restype = ctypes.c_int
    return cast(Callable[[bytes, bytes, int], int], fn)


def clones_supported() -> bool:
    """APFS clones (macOS ``clonefile``) back source-copy sharing; elsewhere copies stay as is."""
    try:
        _clonefile()
    except AttributeError:
        return False
    return True


def clone_over(canonical: Path, target: Path) -> None:
    """Replace ``target`` with an APFS clone of byte-identical ``canonical``."""
    st = target.stat()
    tmp = target.with_name(target.name + ".retention-clone")
    if _clonefile()(os.fsencode(canonical), os.fsencode(tmp), 1) != 0:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err), str(target))
    try:
        os.chmod(tmp, st.st_mode & 0o7777)
        os.utime(tmp, ns=(st.st_atime_ns, st.st_mtime_ns))
        if tmp.stat().st_size != st.st_size or sha256(tmp) != sha256(canonical):
            raise OSError(f"Clone check failed for {target}")
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)


def share_snapshots(root: Path, files: list[tuple[str, int, int]]) -> dict[str, int]:
    """Hash snapshot files (cached) and clone duplicates onto one copy per content."""
    art = root / "artifacts"
    db = sqlite3.connect(area(root, "snapshot-index.sqlite"))
    db.execute(
        "create table if not exists files (path text primary key, size integer, "
        "mtime_ns integer, ino integer, sha text, shared integer)"
    )
    cached = {
        row[0]: row[1:]
        for row in db.execute("select path, size, mtime_ns, ino, sha, shared from files")
    }
    groups: dict[str, list[tuple[str, bool]]] = defaultdict(list)
    by_size: dict[int, int] = defaultdict(int)
    for _, size, _ in files:
        by_size[size] += 1
    hashed = 0
    for rel, size, _ in files:
        if by_size[size] < 2:
            continue
        st = (art / rel).stat()
        row = cached.get(rel)
        if row and row[:3] == (st.st_size, st.st_mtime_ns, st.st_ino):
            digest, shared = str(row[3]), bool(row[4])
        else:
            digest, shared = sha256(art / rel), False
            hashed += 1
            db.execute(
                "insert or replace into files values (?, ?, ?, ?, ?, 0)",
                (rel, st.st_size, st.st_mtime_ns, st.st_ino, digest),
            )
        groups[digest].append((rel, shared))
    db.commit()
    cloned = saved = 0
    for digest, members in groups.items():
        if len(members) < 2:
            continue
        members.sort()
        canonical = art / members[0][0]
        for rel, shared in members[1:]:
            if shared:
                continue
            path = art / rel
            before = path.stat()
            clone_over(canonical, path)
            after = path.stat()
            db.execute(
                "insert or replace into files values (?, ?, ?, ?, ?, 1)",
                (rel, after.st_size, after.st_mtime_ns, after.st_ino, digest),
            )
            cloned += 1
            saved += disk_bytes(before)
            if cloned % 5000 == 0:
                db.commit()
                print(f"  shared {cloned} source copies", flush=True)
    db.commit()
    db.close()
    return {"hashed": hashed, "cloned": cloned, "estimated_bytes": saved}


def snapshot_estimate(root: Path, files: list[tuple[str, int, int]]) -> tuple[int, int]:
    """Copies not yet shared whose name and size repeat, and their on-disk bytes."""
    shared: set[str] = set()
    index = root / AREA / "snapshot-index.sqlite"
    if index.exists():
        with sqlite3.connect(index) as db:
            shared = {row[0] for row in db.execute("select path from files where shared = 1")}
    seen: set[tuple[str, int]] = set()
    count = total = 0
    for rel, size, blocks in sorted(files):
        key = (PurePosixPath(rel).name, size)
        if key in seen and rel not in shared:
            count += 1
            total += blocks
        seen.add(key)
    return count, total


# --- Plan / apply ----------------------------------------------------------------------


def make_plan(root: Path) -> dict[str, Any]:
    policy = load_policy(root)
    record = lineage_load(root)
    now = time.time()
    found = scan(root, policy, set(record["files"]), now)
    unlabelled = sorted(
        (
            {"name": name, "bytes": int(size)}
            for name, size in found.folder_bytes.items()
            if policy.label(PurePosixPath(name)) is None
        ),
        key=lambda row: -cast(int, row["bytes"]),
    )
    count, estimate = snapshot_estimate(root, found.snapshots)
    deletions = sorted(found.deletions)
    plan_id = hashlib.sha256(json.dumps(deletions).encode()).hexdigest()[:16]
    plan = {
        "schema_version": PLAN_SCHEMA,
        "plan_id": plan_id,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "free_bytes": shutil.disk_usage(root).free,
        "floor_gib": policy.floor_gib,
        "deletions": [[rel, size, mtime] for rel, size, mtime, _ in deletions],
        "deletion_bytes": sum(row[3] for row in deletions),
        "deletions_by_folder": _by_folder(deletions),
        "kept_unsealed_games": sorted(set(found.kept_unsealed)),
        "protected_lineage_files_kept": found.protected_skipped,
        "snapshot_files": len(found.snapshots),
        "snapshot_duplicates": count,
        "snapshot_estimate_bytes": estimate,
        "unlabelled_folders": unlabelled,
    }
    write_json(area(root, "plans", f"{plan_id}.json"), plan)
    return plan


def _by_folder(rows: list[tuple[str, int, int, int]]) -> dict[str, int]:
    out: dict[str, int] = defaultdict(int)
    for rel, _, _, blocks in rows:
        out["/".join(PurePosixPath(rel).parts[:2])] += blocks
    return dict(sorted(out.items()))


def apply_plan(root: Path, plan_id: str, share: bool = True) -> dict[str, Any]:
    if not re.fullmatch(r"[0-9a-f]{16}", plan_id):
        raise SystemExit("Plan IDs are 16 hex characters")
    plan = cast(dict[str, Any], json.loads(area(root, "plans", f"{plan_id}.json").read_text()))
    record = lineage_load(root)
    problems = lineage_problems(root, record)
    if problems:
        raise SystemExit("Lineage files changed; nothing deleted:\n  " + "\n  ".join(problems[:20]))
    protected = set(record["files"])
    policy = load_policy(root)
    art = root / "artifacts"
    free_before = shutil.disk_usage(root).free
    deleted: list[list[Any]] = []
    skipped: list[list[Any]] = []
    for rel, size, mtime in plan["deletions"]:
        path = art / rel
        chunk = _chunk_of(PurePosixPath(rel))
        reason = None
        if rel in protected:
            reason = "lineage"
        elif policy.label(PurePosixPath(rel)) != "finished":
            reason = "label changed"
        elif chunk is None or not sealed(art / chunk):
            reason = "not sealed"
        elif not path.is_file():
            reason = "missing"
        else:
            st = path.stat()
            if st.st_size != size or st.st_mtime_ns != mtime:
                reason = "changed"
        if reason:
            skipped.append([rel, reason])
            continue
        path.unlink()
        deleted.append([rel, size, mtime])
    sharing: dict[str, Any] = {}
    if share and not clones_supported():
        sharing = {"cloned": 0, "unsupported": "this system has no APFS clones (clonefile)"}
    elif share:
        found = scan(root, policy, protected, time.time())
        sharing = share_snapshots(root, found.snapshots)
    free_after = shutil.disk_usage(root).free
    receipt = {
        "schema_version": RECEIPT_SCHEMA,
        "plan_id": plan_id,
        "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "deleted": deleted,
        "skipped": skipped,
        "snapshot_sharing": sharing,
        "free_before": free_before,
        "free_after": free_after,
        "space_freed": free_after - free_before,
    }
    write_json(area(root, "receipts", f"{time.strftime('%Y%m%dT%H%M%S')}-{plan_id}.json"), receipt)
    return receipt


def _chunk_of(rel: PurePosixPath) -> str | None:
    parts = rel.parts
    if "chunks" not in parts:
        return None
    i = len(parts) - 1 - parts[::-1].index("chunks")
    return "/".join(parts[: i + 2]) if i + 2 < len(parts) else None


# --- Labels, install, sweep, status --------------------------------------------------------


def set_label(root: Path, name: str, label: str) -> None:
    if label not in LABELS:
        raise SystemExit(f"Label must be one of {sorted(LABELS)}")
    if not (root / "artifacts" / name).is_dir():
        raise SystemExit(f"No folder artifacts/{name}")
    path = root / POLICY
    text = path.read_text()
    line = f'"{name}" = "{label}"'
    pattern = re.compile(rf'^"{re.escape(name)}" = "[a-z]+"$', re.M)
    text = (
        pattern.sub(line, text) if pattern.search(text) else text.rstrip("\n") + "\n" + line + "\n"
    )
    path.write_text(text)
    load_policy(root)


def site_packages(root: Path) -> Path:
    found = sorted((root / ".venv/lib").glob("python3*/site-packages"))
    if not found:
        raise SystemExit("No project virtual environment found")
    return found[-1]


def install_guard(root: Path, floor_gib: int) -> Path:
    site = site_packages(root)
    source = (Path(__file__).with_name("storage_guard.py")).read_text()
    hook = source + f"\n\nstartup({str(root.resolve())!r}, {int(floor_gib)})\n"
    (site / f"{HOOK_MODULE}.py").write_text(hook)
    pth = site / "spireshift_storage_guard.pth"
    pth.write_text(f"import {HOOK_MODULE}\n")
    return pth


def guard_installed(root: Path) -> bool:
    try:
        site = site_packages(root)
    except SystemExit:
        return False
    return (site / "spireshift_storage_guard.pth").exists() and (
        site / f"{HOOK_MODULE}.py"
    ).exists()


def agent_path() -> Path:
    return Path.home() / "Library/LaunchAgents" / f"{AGENT}.plist"


def install_agent(root: Path) -> Path:
    log = area(root, "launchd.log")
    plist = {
        "Label": AGENT,
        "ProgramArguments": [
            str(root / ".venv/bin/python"),
            "-B",
            "-m",
            "spireshift.storage_retention",
            "sweep",
        ],
        "WorkingDirectory": str(root),
        "StartCalendarInterval": {"Weekday": 0, "Hour": 11, "Minute": 30},
        "StandardOutPath": str(log),
        "StandardErrorPath": str(log),
        "LowPriorityIO": True,
        "Nice": 10,
    }
    path = agent_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(plistlib.dumps(plist))
    domain = f"gui/{os.getuid()}"
    subprocess.run(["launchctl", "bootout", domain, str(path)], capture_output=True)
    subprocess.run(["launchctl", "bootstrap", domain, str(path)], check=True)
    return path


def notify(text: str) -> None:
    script = f'display notification {json.dumps(text)} with title "SpireShift storage"'
    subprocess.run(["osascript", "-e", script], capture_output=True)


def sweep(root: Path) -> dict[str, Any]:
    policy = load_policy(root)
    if not guard_installed(root):
        install_guard(root, policy.floor_gib)
    record = lineage_load(root)
    problems = lineage_problems(root, record)
    if problems:
        notify("Weekly cleanup skipped: model lineage files changed. Run lineage-check.")
        return {"status": "lineage_changed", "problems": problems[:20]}
    plan = make_plan(root)
    receipt = apply_plan(root, plan["plan_id"])
    flags = []
    big = [row for row in plan["unlabelled_folders"] if row["bytes"] >= 2**30]
    if big:
        flags.append(f"{len(big)} unlabelled folders over 1 GiB")
    free = shutil.disk_usage(root).free
    if free < policy.floor_gib * 2**30:
        flags.append(f"only {gib(free)} free")
    notify(
        f"Weekly cleanup freed {gib(max(receipt['space_freed'], 0))}."
        + (" Needs review: " + "; ".join(flags) if flags else "")
    )
    return {"status": "completed", "plan_id": plan["plan_id"], "flags": flags}


def latest_receipt(root: Path) -> dict[str, Any] | None:
    folder = root / AREA / "receipts"
    files = sorted(folder.glob("*.json")) if folder.exists() else []
    return cast(dict[str, Any], json.loads(files[-1].read_text())) if files else None


def status(root: Path) -> dict[str, Any]:
    receipt = latest_receipt(root)
    loaded = (
        subprocess.run(
            ["launchctl", "print", f"gui/{os.getuid()}/{AGENT}"], capture_output=True
        ).returncode
        == 0
    )
    return {
        "free": gib(shutil.disk_usage(root).free),
        "guard_installed": guard_installed(root),
        "weekly_job_loaded": loaded,
        "lineage_record": (root / AREA / "lineage-v1.json").exists(),
        "latest_receipt": None
        if receipt is None
        else {k: receipt[k] for k in ("plan_id", "finished", "space_freed")}
        | {"deleted_files": len(receipt["deleted"])},
    }


def print_plan(plan: dict[str, Any]) -> None:
    print(f"Plan {plan['plan_id']} (dry run, nothing deleted). Free now: {gib(plan['free_bytes'])}")
    print(
        f"Per-game records to delete: {len(plan['deletions'])} files, {gib(plan['deletion_bytes'])}"
    )
    for name, size in plan["deletions_by_folder"].items():
        print(f"  {gib(size):>10}  {name}")
    print(f"Failed/capped/unsealed games kept in full: {len(plan['kept_unsealed_games'])}")
    print(f"Lineage files kept: {plan['protected_lineage_files_kept']}")
    print(
        f"Duplicate source copies to share: {plan['snapshot_duplicates']} files, "
        f"about {gib(plan['snapshot_estimate_bytes'])} (less if already shared)"
    )
    print("Largest unlabelled folders (not touched; label them to include):")
    for row in plan["unlabelled_folders"][:15]:
        print(f"  {gib(row['bytes']):>10}  {row['name']}")
    print(
        f"\nTo apply: .venv/bin/python -B -m spireshift.storage_retention apply {plan['plan_id']}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="spireshift.storage_retention")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("plan")
    apply_cmd = sub.add_parser("apply")
    apply_cmd.add_argument("plan_id")
    apply_cmd.add_argument("--no-share", action="store_true")
    sub.add_parser("lineage-capture")
    sub.add_parser("lineage-check")
    label_cmd = sub.add_parser("label")
    label_cmd.add_argument("name")
    label_cmd.add_argument("label")
    install_cmd = sub.add_parser("install")
    install_cmd.add_argument("--guard-only", action="store_true")
    sub.add_parser("sweep")
    sub.add_parser("status")
    args = parser.parse_args(argv)
    root = ROOT
    if args.command == "plan":
        with locked(root):
            print_plan(make_plan(root))
    elif args.command == "apply":
        with locked(root):
            receipt = apply_plan(root, args.plan_id, share=not args.no_share)
        print(
            f"Deleted {len(receipt['deleted'])} files, skipped {len(receipt['skipped'])}; "
            f"shared {receipt['snapshot_sharing'].get('cloned', 0)} source copies. "
            f"Free space {gib(receipt['free_before'])} -> {gib(receipt['free_after'])}."
        )
    elif args.command == "lineage-capture":
        record = lineage_capture(root)
        print(
            f"Lineage record: {len(record['files'])} files ({gib(record['bytes'])}), "
            f"{len(record['folders'])} folders"
        )
    elif args.command == "lineage-check":
        problems = lineage_problems(root, lineage_load(root))
        print("Lineage files unchanged" if not problems else "\n".join(problems))
        return 1 if problems else 0
    elif args.command == "label":
        set_label(root, args.name, args.label)
        print(f"artifacts/{args.name} labelled {args.label}")
    elif args.command == "install":
        policy = load_policy(root)
        print(f"Startup guard: {install_guard(root, policy.floor_gib)}")
        if not args.guard_only:
            print(f"Weekly sweep (Sundays 11:30): {install_agent(root)}")
    elif args.command == "sweep":
        with locked(root):
            print(json.dumps(sweep(root)))
    elif args.command == "status":
        print(json.dumps(status(root), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
