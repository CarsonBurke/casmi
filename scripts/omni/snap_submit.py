"""Queue an mlq job against a frozen copy of this worktree's code, so a queued job tests exactly the code it was
planned against while anyone keeps landing CPU-tested changes in the live tree.

    snap_submit.py NAME LIMIT [--snapshot HASH] [--memory-max SIZE] [--compile-threads N] [--line LINE]
        [mlq submit options ...]
        -- COMMAND ...
    snap_submit.py --prune

The code (`FROZEN`: src, tests, scripts, configs, pyproject.toml, as git lists them) is copied to .snap/<hash>/ in
the worktree (gitignored). <hash> is the first 12 hex digits of a SHA-256 over the code's relative paths and
bytes, so an unchanged tree reuses its snapshot. The snapshot also holds `data` and `runs` as links to this
worktree's targets. Modules find them as ROOT / "data" from their own file (ROOT = parents[N]), relative data/ and
runs/ paths resolve, and outputs land where the live tree's would. The snapshots sit outside data/, so those links
make no cycle for anything that walks data/. The job runs with --cwd the snapshot and PYTHONPATH=<snapshot>/src
(ahead of the venv's editable install), so relative paths in COMMAND (tests/..., scripts/...) are the snapshot's.
A comparison chain (A against B, a sweep) passes one `--snapshot HASH` to every member: the first submit prints
it. As `scripts/e2s/submit.sh`: priority 2 unless given, output teed to .snap/logs/NAME.log, wall time and peak
RSS to .snap/rss.jsonl. Every submit is recorded in .snap/jobs.jsonl (job,
hash, time and the snapshot's `provenance`), and prunes first: a snapshot older than `KEEP` that no queued, held
or running job of the record uses is deleted. Inductor's caches key on graph content, not source path, so a first
compile in a new snapshot misses only for graphs whose content changed (job 20787: the same bytes at another path
hit every fx and aot entry, with prewarm unchanged). Jobs pass the same absolute per-user cache directory
across worktrees and snapshots. Set `TORCHINDUCTOR_CACHE_DIR` when a benchmark needs a separate cache.
Run from inside a snapshot (its own
scripts/omni/snap_submit.py), this script still freezes and records against the worktree that holds the snapshot
(`TREE`).

Provenance traces each result to a commit plus an exact patch. A snapshot is stamped when it is built: the
worktree's HEAD and a dirty flag go to WORKTREE.json, and a dirty tree also records the sha256 of its patch and
its untracked files. The patch itself is saved as WORKTREE.diff, a binary `git diff` from HEAD to the whole
working tree, untracked files included, so `git apply` on a checkout of HEAD rebuilds it. The stamp belongs to the
snapshot and not to the submit. A reuse (an unchanged tree, or `--snapshot HASH`) records the build's stamp,
because the live tree's HEAD and patch may have moved since (a checkpoint commit leaves the code and so the hash
alone). A build retries if the tree's HEAD or patch changed while it was copied.

Every job is capped, because the machine is shared and its swap is not a budget: at 22:01 on 2026-11-18
systemd-oomd killed mlqd with swap at 54 of 60 GB, while a writer slice compiled beside a 7 GB CPU build.
  - The command runs in its own `systemd-run --user --scope` with MemoryMax=SIZE (default `MEMORY_MAX`) and
    MemorySwapMax=0. A job past its cap is OOM-killed alone, instead of pushing the machine into swap, and
    scripts/chain_sf/rss.py reports the scope as the job's own (`dedicated`).
  - torch.compile's worker pool is set to N (default 2), not inherited from the submitting shell's environment.
  - The job's PATH starts with the venv's bin (`job_path`), so a bare `python` in COMMAND is the venv's.
    A job that needs more memory or workers says so on its own line."""

from __future__ import annotations

import getpass
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

_HOME = Path(__file__).resolve().parents[2]  # the worktree, or a snapshot of it at <worktree>/.snap/<hash>
TREE = _HOME.parents[1] if _HOME.parent.name == ".snap" else _HOME
FROZEN = ("src", "tests", "scripts", "configs", "pyproject.toml")
LINKS = ("data", "runs")
SNAP = TREE / ".snap"
KEEP = 24 * 3600  # seconds a snapshot no live job uses is kept
LIVE = {"queued", "held", "running"}
PYTHON = "/home/marvin/Documents/repositories/casmi/.venv/bin/python"
MEMORY_MAX = "16G"  # omni-family trainers peak at 10.6-12.6 GB anon (audit 2026-11-21); MemoryHigh reclaims cache below it
COMPILE_THREADS = 2


def job_path() -> str:
    """The job's PATH: the venv's bin first, so a bare `python` (COMMAND's, or one inside a `bash -c` or a
    `#!/usr/bin/env python` script) is the venv's interpreter, as in an activated shell, not the system's, which has
    none of the project's packages (invfast lost a batch to a missing numba, 2026-11-21)."""
    rest = [p for p in os.environ.get("PATH", "/usr/bin:/bin").split(os.pathsep) if p and p != str(Path(PYTHON).parent)]
    return os.pathsep.join([str(Path(PYTHON).parent), *rest])


def compiler_cache() -> Path:
    configured = os.environ.get("TORCHINDUCTOR_CACHE_DIR")
    return Path(configured or f"/var/tmp/torchinductor_{getpass.getuser()}").resolve()


def files() -> list[Path]:
    """The code's files as git sees them (tracked or untracked, never ignored, so caches stay out), relative to the
    worktree, in a fixed order. Freezing exactly git's view is what lets HEAD plus WORKTREE.diff rebuild a
    snapshot."""
    listed = git("ls-files", "--cached", "--others", "--exclude-standard", "-z", "--", *FROZEN).decode().split("\0")
    return sorted({Path(f) for f in listed if f and (TREE / f).is_file()})


def content_hash(paths: list[Path], base: Path) -> str:
    h = hashlib.sha256()
    for p in paths:
        h.update(str(p).encode() + b"\0" + (base / p).read_bytes() + b"\0")
    return h.hexdigest()[:12]


def git(*args: str, env: dict | None = None) -> bytes:
    return subprocess.run(["git", "-C", str(TREE), *args], capture_output=True, check=True,
                          env=None if env is None else os.environ | env).stdout


def provenance() -> tuple[dict, bytes]:
    """The worktree's HEAD, dirty flag and, if dirty, its patch from HEAD (with its sha256 and untracked files).
    The patch is staged into a throwaway index, so untracked files enter it as additions (as .gitignore allows)
    and the worktree's own index is untouched."""
    head = git("rev-parse", "HEAD").decode().strip()
    with tempfile.TemporaryDirectory() as d:
        index = {"GIT_INDEX_FILE": str(Path(d) / "index")}
        git("read-tree", "HEAD", env=index)
        git("add", "-A", env=index)
        patch = git("diff", "--cached", "--binary", "HEAD", env=index)
    record = {"head": head, "dirty": bool(patch)}
    if patch:
        untracked = git("ls-files", "--others", "--exclude-standard", "-z").decode().split("\0")
        record |= {"diff_sha256": hashlib.sha256(patch).hexdigest(), "untracked": sorted(filter(None, untracked))}
    return record, patch


def snapshot(tries: int = 3) -> Path:
    """This tree's snapshot, made and stamped if absent (built aside and renamed in, so concurrent submits never
    see half of one). The name hashes the copy, not the tree, so it always names what the snapshot holds. The stamp
    is taken on both sides of the copy and must agree, so the patch describes the copied code."""
    for _ in range(tries):
        paths = files()
        dst = SNAP / content_hash(paths, TREE)
        if dst.exists():
            os.utime(dst)  # in use again: its age (`prune`) counts from now
            return dst
        SNAP.mkdir(parents=True, exist_ok=True)
        tmp = Path(tempfile.mkdtemp(dir=SNAP, prefix=".build-"))
        tmp.chmod(0o755)
        record, patch = provenance()
        for p in paths:
            (tmp / p).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(TREE / p, tmp / p)
        dst = SNAP / content_hash(paths, tmp)
        if provenance() != (record, patch):  # the tree moved under the copy
            shutil.rmtree(tmp)
            continue
        for name in LINKS:
            (tmp / name).symlink_to((TREE / name).resolve())
        (tmp / "WORKTREE.json").write_text(json.dumps(record, indent=1) + "\n")
        if patch:
            (tmp / "WORKTREE.diff").write_bytes(patch)
        try:
            tmp.rename(dst)
        except OSError:  # another submit made the same snapshot first
            shutil.rmtree(tmp)
        return dst
    raise SystemExit(f"the tree kept changing during {tries} snapshot attempts")


def stamp(snap: Path) -> dict:
    """The provenance a snapshot was built with (`snapshot`)."""
    return json.loads((snap / "WORKTREE.json").read_text())


def state(job: int) -> str | None:
    out = subprocess.run(["mlq", "show", str(job), "--json"], capture_output=True, text=True)
    return json.loads(out.stdout)["state"] if out.returncode == 0 else None


def prune() -> list[str]:
    """Delete snapshots older than KEEP that no live job of the record uses (and stale half-built ones); returns
    their names."""
    if not SNAP.exists():
        return []
    record = SNAP / "jobs.jsonl"
    rows = [json.loads(x) for x in record.read_text().splitlines()] if record.exists() else []
    used = {r["hash"] for r in rows if state(r["job"]) in LIVE}
    now, gone = time.time(), []
    for d in SNAP.iterdir():
        if d.is_dir() and d.name != "logs" and d.name not in used and now - d.stat().st_mtime > KEEP:
            shutil.rmtree(d)
            gone.append(d.name)
    return gone


def memory_high(memory_max: str) -> str:
    """80% of a `--memory-max` size (24G, 6000M or bytes), in MiB: where the kernel starts reclaiming the scope's page
    cache (mmapped stores read through), so cache never pushes the job into its hard cap."""
    scale = {"K": 2**-10, "M": 1, "G": 2**10, "T": 2**20}
    unit = memory_max[-1].upper()
    mib = float(memory_max[:-1]) * scale[unit] if unit in scale else float(memory_max) / 2**20
    return f"{int(mib * 0.8)}M"


def submit(argv: list[str]) -> None:
    name, limit, rest = argv[0], argv[1], argv[2:]
    split = rest.index("--")
    opts, cmd = rest[:split], rest[split + 1 :]
    prune()  # first: what this submit uses is then never pruned under it
    if "--snapshot" in opts:
        i = opts.index("--snapshot")
        snap = SNAP / opts[i + 1]
        del opts[i : i + 2]
        if not snap.is_dir():
            raise SystemExit(f"no snapshot {snap.name} under {SNAP}")
        os.utime(snap)
    else:
        snap = snapshot()
    record = stamp(snap)
    memory_max, compile_threads = MEMORY_MAX, COMPILE_THREADS
    if "--memory-max" in opts:
        i = opts.index("--memory-max")
        memory_max = opts[i + 1]
        del opts[i : i + 2]
    line = "omni"  # the job is named casmi-LINE-NAME and its usage row LINE/NAME
    if "--line" in opts:
        i = opts.index("--line")
        line = opts[i + 1]
        del opts[i : i + 2]
    if "--compile-threads" in opts:
        i = opts.index("--compile-threads")
        compile_threads = int(opts[i + 1])
        del opts[i : i + 2]
    if "--priority" not in opts:
        opts += ["--priority", "2"]
    logs = SNAP / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    uid = os.getuid()
    cache = compiler_cache()
    # mlq-jobs.slice (scripts/host/mlq-jobs.slice) caps all GPU jobs' host memory together; without --slice the scope
    # would leave mlqd.service for the uncapped app.slice. MemoryHigh below the cap reclaims page cache before a kill.
    scope = ["systemd-run", "--user", "--scope", "--quiet", "--slice=mlq-jobs.slice", "-p", f"MemoryMax={memory_max}",
             "-p", f"MemoryHigh={memory_high(memory_max)}", "-p", "MemorySwapMax=0"]
    run = ['bash', '-c', f'set -o pipefail; export TORCHINDUCTOR_COMPILE_THREADS={compile_threads}; '
           '"$@" 2>&1 | tee -a "$0"', str(logs / f"{name}.log"),
           PYTHON, str(snap / "scripts/chain_sf/rss.py"), f"{line}/{name}", str(SNAP / "rss.jsonl"), "--", *scope, *cmd]
    out = subprocess.run(["mlq", "submit", "--json", "--name", f"casmi-{line}-{name}", "--time-limit", limit,
                          "--cwd", str(snap), "--env", f"PYTHONPATH={snap / 'src'}",
                          "--env", f"TORCHINDUCTOR_CACHE_DIR={cache}", "--env", f"PATH={job_path()}",
                          "--env", f"XDG_RUNTIME_DIR=/run/user/{uid}",
                          "--env", f"DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/{uid}/bus", *opts, "--", *run],
                         capture_output=True, text=True, check=True)
    job = json.loads(out.stdout)["id"]
    with open(SNAP / "jobs.jsonl", "a") as f:
        f.write(json.dumps({"job": job, "hash": snap.name, "name": name, "time": time.time(),
                            "compiler_cache": str(cache), **record}) + "\n")
    print(json.dumps({"job": job, "snapshot": snap.name, "cwd": str(snap), "log": str(logs / f"{name}.log"),
                      "compiler_cache": str(cache), "head": record["head"], "dirty": record["dirty"]}))


if __name__ == "__main__":
    if sys.argv[1:] == ["--prune"]:
        print(json.dumps({"pruned": prune()}))
    elif len(sys.argv) < 4 or "--" not in sys.argv:
        raise SystemExit(__doc__)
    else:
        submit(sys.argv[1:])
