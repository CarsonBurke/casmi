from __future__ import annotations

import argparse
import contextlib
import fcntl
import functools
import getpass
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

log = logging.getLogger(__name__)

BUDGET = 48 * 2**30
KEEP = 24 * 3600
EVERY = 6 * 3600
STAMP = ".pruned"
DEPTH = {"fxgraph": 3, "triton": 3, "aotautograd": 2, "precompiled_headers": 2}
EVENTS = frozenset({"open", "os.listdir", "os.scandir", "ctypes.dlopen"})

_stamped: set[str] = set()
_checked: set[str] = set()
_installed = False
_inside = threading.local()


def root() -> Path:
    d = os.environ.get("TORCHINDUCTOR_CACHE_DIR")
    return Path(os.path.abspath(_default_root() if d is None else d))


@functools.cache
def _default_root() -> str:
    try:
        user = getpass.getuser()
    except (KeyError, ModuleNotFoundError, OSError):
        user = f"uid_{os.getuid()}"
    return os.path.join(tempfile.gettempdir(), "torchinductor_" + re.sub(r'[\\/:*?"<>|]', "_", user))


def grant() -> int:
    n = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    with contextlib.suppress(KeyError, ValueError, OverflowError):
        n = min(n, int(float(os.environ["MLQ_CPUS"])))
    return max(1, n)


APPROVAL = "CASMI_LEAD_APPROVED"
SERVE_WORKERS = 2


def pool_size(asked: int, most: int | None = None) -> int:
    n = min(asked, grant())
    if most is not None and "MLQ_JOB_ID" in os.environ and not os.environ.get(APPROVAL):
        n = min(n, most)
    n = max(1, n)
    if n < asked:
        print(f"casmi: {asked} workers asked, {n} run (the job's CPU grant and the host's worker limit)",
              file=sys.stderr, flush=True)
    return n


def size_compile_pool() -> int:
    n = grant()
    asked = os.environ.get("TORCHINDUCTOR_COMPILE_THREADS", "")
    if asked.isdigit() and 0 < int(asked) <= n:
        n = int(asked)
    os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = str(n)
    if (config := sys.modules.get("torch._inductor.config")) is not None:
        config.compile_threads = n
    return n


def entry(parts: tuple[str, ...]) -> int:
    if not parts:
        return 0
    head = parts[0]
    return DEPTH.get(head, 2 if len(head) == 2 else 1 if head.startswith("tmp") else 0)


def _hook(event: str, args: tuple, _finalizing=sys.is_finalizing) -> None:
    if _finalizing():
        return
    if event not in EVENTS or getattr(_inside, "busy", False) or not args or not isinstance(path := args[0], (str, bytes, os.PathLike)):
        return
    _inside.busy = True
    try:
        path, base = os.fsdecode(path), str(root())
        if not path.startswith(base + os.sep):
            return
        if base not in _checked:
            _checked.add(base)
            try:
                maybe_prune(Path(base))
            except OSError as e:
                log.warning("compile cache prune not started: %s", e)
        parts = Path(path[len(base) + 1:]).parts
        if not (n := entry(parts)) or len(parts) < n or (key := os.path.join(base, *parts[:n])) in _stamped:
            return
        _stamped.add(key)
        with contextlib.suppress(OSError):
            os.utime(key)
    finally:
        _inside.busy = False


def track() -> None:
    global _installed
    if not _installed:
        _installed = True
        sys.addaudithook(_hook)


def maybe_prune(base: Path | None = None, every: float = EVERY) -> bool:
    base = base or root()
    if not base.is_dir():
        return False
    stamp = base / STAMP
    with open(base / f"{STAMP}.lock", "a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        if stamp.exists() and time.time() - stamp.stat().st_mtime < every:
            return False
        stamp.touch()
    idle = [*(["nice", "-n", "19"] if shutil.which("nice") else []), *(["ionice", "-c", "3"] if shutil.which("ionice") else [])]
    with open(base / f"{STAMP}.log", "a") as err:
        subprocess.Popen([*idle, sys.executable, os.path.abspath(__file__), "--root", str(base)],
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=err, start_new_session=True)
    return True


def _bytes(path: str) -> int:
    st = os.lstat(path)
    if not os.path.isdir(path) or os.path.islink(path):
        return st.st_blocks * 512
    total = st.st_blocks * 512
    with os.scandir(path) as it:
        for e in it:
            total += _bytes(e.path) if e.is_dir(follow_symlinks=False) else e.stat(follow_symlinks=False).st_blocks * 512
    return total


def entries(base: Path) -> list[tuple[float, int, str]]:
    out = []

    def walk(path: str, parts: tuple[str, ...]) -> None:
        with os.scandir(path) as it:
            for e in it:
                sub = (*parts, e.name)
                if not (n := entry(sub)):
                    continue
                if n == len(sub):
                    with contextlib.suppress(FileNotFoundError):
                        out.append((e.stat(follow_symlinks=False).st_mtime, _bytes(e.path), e.path))
                elif e.is_dir(follow_symlinks=False):
                    walk(e.path, sub)

    walk(str(base), ())
    return out


def prune(base: Path, budget: int = BUDGET, keep: float = KEEP, dry_run: bool = False) -> dict:
    t0 = now = time.time()
    found = sorted(entries(base))
    total = before = sum(b for _, b, _ in found)
    gone: set[str] = set()
    freed = 0
    trash = None
    try:
        for used, size, path in found:
            if total <= budget or now - used < keep:
                break
            try:
                if now - os.lstat(path).st_mtime < keep:
                    continue
                if not dry_run:
                    trash = trash or tempfile.mkdtemp(prefix=".trash-", dir=base)
                    os.rename(path, os.path.join(trash, str(len(gone))))
            except FileNotFoundError:
                pass
            total -= size
            freed += size
            gone.add(path)
    finally:
        if trash:
            shutil.rmtree(trash, ignore_errors=True)
    kept = [u for u, _, p in found if p not in gone]
    spared = sum(b for u, b, _ in found if now - u < keep)
    return {"root": str(base), "entries": len(found), "before_gib": round(before / 2**30, 2),
            "after_gib": round(total / 2**30, 2), "deleted": len(gone), "freed_gib": round(freed / 2**30, 2),
            "recent_gib": round(spared / 2**30, 2), "budget_gib": round(budget / 2**30, 2), "dry_run": dry_run,
            "oldest_kept_hours": round((now - min(kept)) / 3600, 1) if kept else None,
            "seconds": round(time.time() - t0, 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=None, help="the cache directory (default: Inductor's)")
    ap.add_argument("--budget-gib", type=float, default=BUDGET / 2**30)
    ap.add_argument("--keep-hours", type=float, default=KEEP / 3600)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    base = a.root or root()
    report = prune(base, int(a.budget_gib * 2**30), a.keep_hours * 3600, a.dry_run)
    if not a.dry_run:
        (base / STAMP).write_text(json.dumps(report) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
