"""Inductor's persistent compile cache (`TORCHINDUCTOR_CACHE_DIR`, one per user, shared by every job): each entry
stamped with its last use, and the least recently used pruned to a budget.

The cache grows without bound (12-25 GiB a day on 2026-11-21: an FX graph entry bundles its kernels' binaries, 12-23
MB each) on a disk that is about 90% full, and the disk is mounted noatime, so no file's access time says what is
still used. `track` records use instead, in every process that imports `casmi` (the package installs it, so no
compile site can forget it): each cache file the process opens, lists or loads sets its entry's mtime to now, once an
entry a process. That covers the FX graph and AOTAutograd entries a hit reads, the Triton kernel directories a hit
lists (`TritonBundler.read_and_emit`, before its kernels are loaded from native code, which raises no audit event),
compiled modules and autotune results opened from Python, and C++ kernels `dlopen`ed. An entry is the unit a hit reads
(`entry`) and the unit `prune` deletes, whole. A deleted entry costs one recompile on its next use, never a wrong
result: every key is a hash of its content, and a hit whose files went missing is a miss (Inductor rereads them and
recompiles on an `OSError`).

`prune` deletes the entries used longest ago until the cache holds at most `BUDGET` bytes, sparing every entry used
in the last `KEEP` seconds (a running job's, a queued arm's warm graphs) and any file outside the entry kinds below
(locks, Inductor's own small indexes). Leftover temporary directories of interrupted writes are entries too. An entry
is re-read just before it goes (one used since the scan stays) and is renamed out of the cache before it is deleted, so
a reader never sees half an entry. `track` starts `maybe_prune` on a process's first use of the cache (detached, idle
priority, at most once per `EVERY` seconds machine-wide); or run it here:

    python -m casmi.compile_cache [--budget-gib 48] [--keep-hours 24] [--dry-run]

One cache means a compile site does not set `TORCHINDUCTOR_CACHE_DIR` (nor `TRITON_CACHE_DIR`, which Inductor keeps
under it): keys hash content, so jobs from any worktree, snapshot or frozen source tree share entries, and a private
directory only recompiles what another job already built and escapes the pruning. The deliberate exceptions isolate on
purpose: the tests (a fresh cache each), the Kaggle rehearsal (`scripts/kaggle/local_e2e.sh`, Kaggle's cold start),
the frozen F0 step-4737 and A' caches beside their published archives (`casmi.one.fread.frozen_cache_dir`, the
`scripts/toys/challenge_*` scorers), and a benchmark that sets the variable through `scripts/omni/snap_submit.py`.

`size_compile_pool`, which `casmi` also calls on import, sizes Inductor's compile workers to the job's CPU grant
(`grant`).
"""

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

BUDGET = 48 * 2**30  # the cache's bytes after a prune: about two days of writes beside the reused working set
KEEP = 24 * 3600  # an entry used this recently is never pruned
EVERY = 6 * 3600  # seconds between prunes
STAMP = ".pruned"  # in the cache directory: its mtime the last prune's start or end, its text the last report
# The path components below the cache directory that name one entry, by its first component: an FX graph entry is
# fxgraph/<prefix>/<key>, a Triton kernel triton/<device>/<hash>, an AOTAutograd entry aotautograd/<key>, a kernel
# module, C++ kernel or autotune result <2-character prefix>/<file>.
DEPTH = {"fxgraph": 3, "triton": 3, "aotautograd": 2, "precompiled_headers": 2}
# The audit events (PEP 578) whose first argument is a path a cache hit reads.
EVENTS = frozenset({"open", "os.listdir", "os.scandir", "ctypes.dlopen"})

_stamped: set[str] = set()  # the entries this process has stamped
_checked: set[str] = set()  # the cache directories this process has offered a prune
_installed = False
_inside = threading.local()  # .busy inside the hook (this thread): its own opens (the prune lock) are not uses


def root() -> Path:
    """The cache directory this process's compiles use: Inductor's own resolution
    (`torch._inductor.runtime.cache_dir_utils.cache_dir`: `TORCHINDUCTOR_CACHE_DIR`, else `torchinductor_<user>` in
    the temporary directory), read again on each call (a job may set the variable after importing `casmi`) and
    without importing torch."""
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
    """The CPUs this process's job may use, at least 1: its affinity (mlq's cpuset for `--cpus`, a taskset, Kaggle's
    4), at most mlq's grant (`MLQ_CPUS`, fractional where it is a quota, not a cpuset; inherited by a process that
    left the job's cgroup for a scope of its own). Size worker pools from this, not `os.cpu_count()`, which counts the
    host's 24 whatever the grant. `CASMI_THREADS` is not a grant: it sizes each native pool (1 in the tests)."""
    n = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    with contextlib.suppress(KeyError, ValueError, OverflowError):
        n = min(n, int(float(os.environ["MLQ_CPUS"])))
    return max(1, n)


# scripts/host/casmi_admission.py's: the lead's approval for more workers than the host's limit, and an omni.serve's
# limit without it (the lead's brief of 2026-11-23: none of more than 2 workers while other jobs run).
APPROVAL = "CASMI_LEAD_APPROVED"
SERVE_WORKERS = 2


def pool_size(asked: int, most: int | None = None) -> int:
    """A worker pool's size: `asked`, at most the job's `grant` (which gpuscope and cpujob hold to the host's worker
    limit without the lead's approval) and, in an mlq job without that approval, at most `most`; at least 1. Says on stderr when it
    is fewer than asked: a pool wider than its CPUs only multiplies the job's memory, all of it under one cap."""
    n = min(asked, grant())
    if most is not None and "MLQ_JOB_ID" in os.environ and not os.environ.get(APPROVAL):  # the host's rule, not Kaggle's
        n = min(n, most)
    n = max(1, n)
    if n < asked:
        print(f"casmi: {asked} workers asked, {n} run (the job's CPU grant and the host's worker limit)",
              file=sys.stderr, flush=True)
    return n


def size_compile_pool() -> int:
    """Size Inductor's compile workers to the job's `grant`, or to fewer where the process asks for fewer
    (`TORCHINDUCTOR_COMPILE_THREADS` at or below the grant: the tests' conftest, the Kaggle T4 qualification's 2, the
    frozen FCP protocol's 2); a larger value is capped to the grant, as mlq caps the pools it sizes. Sets the
    variable, which torch reads when it imports its Inductor config and which subprocesses inherit, and the config
    itself if torch already imported it (without importing torch). Returns the size.

    The grant rather than a fixed 2. mlq learns a job's CPUs from its use (2 by default for a GPU job, raised when it
    starved), so a job compiles with the cores it holds: under the old fixed 2 a job granted 8 compiled 2 kernels at
    a time. A worker is cheap in memory, since its torch pages are shared copy-on-write: a cold GPU compile of a
    4-layer transformer's training step peaked at 1.31 GiB PSS with 1 worker and 1.66 GiB with 8 (2026-11-22, mlq
    23470; anon summed per process overstates it at 0.45 GiB a worker). What more workers buy depends on the graph:
    that small step compiled in 8.4 s with 1, 5.2 s with 2 and 5.4 s with 8, while omni's reads saved 48 s at 8
    (docs/briefs/2026-11-20/common.md) and the omni tests' cold compiles were most of their wall at 1."""
    n = grant()
    asked = os.environ.get("TORCHINDUCTOR_COMPILE_THREADS", "")
    if asked.isdigit() and 0 < int(asked) <= n:
        n = int(asked)
    os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = str(n)
    if (config := sys.modules.get("torch._inductor.config")) is not None:
        config.compile_threads = n
    return n


def entry(parts: tuple[str, ...]) -> int:
    """How many path components below the cache directory name an entry of the kind `parts` (a path's components
    there) is in, by its first; 0 for a path in no entry (a lock, an index, the cache directory itself). The path is
    in an entry where it has at least that many components, and is the entry where it has exactly that many."""
    if not parts:
        return 0
    head = parts[0]
    return DEPTH.get(head, 2 if len(head) == 2 else 1 if head.startswith("tmp") else 0)


def _hook(event: str, args: tuple, _finalizing=sys.is_finalizing) -> None:
    # An audit hook outlives the module: from interpreter shutdown on, this module's globals may already be None, so
    # the check is bound at definition and comes first (the cache needs no stamps once the process is exiting).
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
            except OSError as e:  # housekeeping never fails a compile
                log.warning("compile cache prune not started: %s", e)
        parts = Path(path[len(base) + 1:]).parts
        if not (n := entry(parts)) or len(parts) < n or (key := os.path.join(base, *parts[:n])) in _stamped:
            return
        _stamped.add(key)
        # Not there: this open creates it (its mtime is now anyway), or a prune took it meanwhile.
        with contextlib.suppress(OSError):
            os.utime(key)
    finally:
        _inside.busy = False


def track() -> None:
    """From now on, stamp each cache entry this process uses with the time (once a process an entry), the use
    `prune` orders by, and offer a prune on the first use (`maybe_prune`). A Python audit hook (PEP 578: `open`,
    `os.open` included, directory listings and `dlopen` report their path), so torch's caches need no patching; on a
    trace of omni's read graph it cost nothing measurable (data/tmp/omni2_20261121/ccache/hook_cost.py: 5.5 s
    traced with it, 6.3-6.8 s without). Idempotent; `casmi` calls it on import."""
    global _installed
    if not _installed:
        _installed = True
        sys.addaudithook(_hook)


def maybe_prune(base: Path | None = None, every: float = EVERY) -> bool:
    """Start `prune` on the cache directory (default `root`) in a detached idle-priority process unless one started
    in the last `every` seconds (the stamp's age, read and renewed under an exclusive lock, so of concurrent jobs one
    starts it). Runs this file by path, so the child needs nothing importable but the standard library; its errors go
    to `<STAMP>.log` in the cache directory. Returns whether this call started it."""
    base = base or root()
    if not base.is_dir():
        return False
    stamp = base / STAMP
    with open(base / f"{STAMP}.lock", "a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:  # another process is deciding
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
    """`path`'s disk use (allocated blocks), a directory's summed over its tree."""
    st = os.lstat(path)
    if not os.path.isdir(path) or os.path.islink(path):
        return st.st_blocks * 512
    total = st.st_blocks * 512
    with os.scandir(path) as it:
        for e in it:
            total += _bytes(e.path) if e.is_dir(follow_symlinks=False) else e.stat(follow_symlinks=False).st_blocks * 512
    return total


def entries(base: Path) -> list[tuple[float, int, str]]:
    """Every entry under `base` (`entry`): (last use, bytes, path)."""
    out = []

    def walk(path: str, parts: tuple[str, ...]) -> None:
        with os.scandir(path) as it:
            for e in it:
                sub = (*parts, e.name)
                if not (n := entry(sub)):
                    continue
                if n == len(sub):
                    with contextlib.suppress(FileNotFoundError):  # pruned or renamed meanwhile
                        out.append((e.stat(follow_symlinks=False).st_mtime, _bytes(e.path), e.path))
                elif e.is_dir(follow_symlinks=False):
                    walk(e.path, sub)

    walk(str(base), ())
    return out


def prune(base: Path, budget: int = BUDGET, keep: float = KEEP, dry_run: bool = False) -> dict:
    """Delete `base`'s least recently used entries until it holds at most `budget` bytes, none used in the last
    `keep` seconds (by the scan, and again just before each goes); the report (bytes before and after, entries
    deleted, the bytes `keep` spared, the oldest use kept in hours)."""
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
                if now - os.lstat(path).st_mtime < keep:  # used since the scan
                    continue
                if not dry_run:  # out of the cache whole, then deleted: no reader sees half an entry
                    trash = trash or tempfile.mkdtemp(prefix=".trash-", dir=base)
                    os.rename(path, os.path.join(trash, str(len(gone))))
            except FileNotFoundError:  # deleted meanwhile (a concurrent manual prune): its bytes are gone all the same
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
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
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
