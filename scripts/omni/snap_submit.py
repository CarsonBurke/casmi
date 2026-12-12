"""Queue an mlq job against a frozen copy of this worktree's code, so a queued job tests exactly the code it was
planned against while anyone keeps landing CPU-tested changes in the live tree.

    snap_submit.py NAME LIMIT --memory-max SIZE --vram GIB [--snapshot HASH] [--compile-threads N] [--line LINE]
        [--no-check] [--lead-approved REASON] [mlq submit options ...]
        -- COMMAND ...
    snap_submit.py --prune

The files in `FROZEN` are copied to .snap/<hash>/ in the worktree (gitignored).
This includes the image requirements used by local Kaggle rehearsals. <hash> is the first 12 hex digits of a SHA-256 over the code's relative paths and
bytes, so an unchanged tree reuses its snapshot. The snapshot also holds `data` and `runs` as links to this
worktree's targets. Modules find them as ROOT / "data" from their own file (ROOT = parents[N]), relative data/ and
runs/ paths resolve, and outputs land where the live tree's would. The snapshots sit outside data/, so those links
make no cycle for anything that walks data/. The job runs with --cwd the snapshot and PYTHONPATH=<snapshot>/src
(ahead of the venv's editable install), so relative paths in COMMAND (tests/..., scripts/...) are the snapshot's.
A comparison chain (A against B, a sweep) passes one `--snapshot HASH` to every member: the first submit prints
it. As `scripts/e2s/submit.sh`: priority 2 unless given; no --max-parallel-runs (mlq's controlled admission sizes concurrency), output teed to .snap/logs/NAME.log, wall time and peak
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

Every job declares its peak host memory and VRAM, and is admitted and capped by them, because the machine is
shared and its swap is not a budget: at 22:01 on 2026-11-18 systemd-oomd killed mlqd with swap at 54 of 60 GB,
while a writer slice compiled beside a 7 GB CPU build.
  - The command runs under scripts/host/gpuscope, which waits until the declarations fit beside the GPU jobs
    already running (host and VRAM budgets, oldest first) and then runs it in its own scope with MemoryMax=SIZE and
    MemorySwapMax=0. A job past its cap is OOM-killed alone, instead of pushing the machine into swap, and
    scripts/chain_sf/rss.py reports the scope as the job's own (`dedicated`) with its peaks against the
    declarations. The admission wait does not count against LIMIT (gpuscope raises the attempt's limit by it).
  - There are no default declarations. SIZE is both the admission charge and the hard cap, so any default is
    wrong for most jobs: at a trainer's 16G no second job fits in the 18 GB budget, and at the median job's 4G it
    kills every trainer (2026-11-21 audit of 123 scoped runs: anon peak median 3.4 GB, p90 7.0, omni trainers
    10.6-12.6; VRAM median 5.8 GiB, trainers 12-16, crosshead benches 24). Declare the predicted peak plus margin
    (SIZE about 1.25x the anon peak: MemoryHigh sits 5% below it), then the measured one.
  - torch.compile's worker pool is the job's CPU grant (mlq's `--cpus`, else the grant mlq learned; `casmi` sizes it
    on import, `casmi.compile_cache.size_compile_pool`). `--compile-threads N` asks for fewer.
  - The job's PATH starts with the venv's bin (`job_path`), so a bare `python` in COMMAND is the venv's.
  - A score (`python -m casmi.omni.evaluate score ...`) is checked before it is queued: the same command with
    `--check`, from the snapshot, under scripts/host/cpujob at the job's own memory declaration, makes every check
    the read makes before reading (tables, checkpoints, edge counts) on the host, and a failure refuses the submit.
    On 2026-11-22, 22957 and 22958 waited 9.7 h and then failed on an edge-count check that takes seconds on the
    CPU. `--no-check` skips it.
    A job that needs more memory or workers says so on its own line."""

from __future__ import annotations

import argparse
import getpass
import hashlib
import importlib.machinery
import importlib.util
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
FROZEN = ("src", "tests", "scripts", "configs", "pyproject.toml", "kaggle/image-requirements.txt")
LINKS = ("data", "runs")
SNAP = TREE / ".snap"
KEEP = 24 * 3600  # seconds a snapshot no live job uses is kept
LIVE = {"queued", "held", "running"}
PYTHON = "/home/marvin/Documents/repositories/casmi/.venv/bin/python"
GPUSCOPE = _HOME / "scripts/host/gpuscope"
DECLARE = ("declare the job's peak host memory and VRAM: --memory-max SIZE (anon peak plus at least 25%, e.g. 5G; the "
           "admission charge and the hard cap) and --vram GIB (as nvidia-smi counts it, 0 for no GPU). "
           "scripts/chain_sf/rss.py prints both peaks at the end of every job")


def gpuscope():
    """scripts/host/gpuscope as a module, to check declarations here rather than fail the job at its start."""
    loader = importlib.machinery.SourceFileLoader("gpuscope", str(GPUSCOPE))
    module = importlib.util.module_from_spec(importlib.util.spec_from_loader("gpuscope", loader))
    loader.exec_module(module)
    return module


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


CHECK_MEM_CAP = 8 * 1024  # MiB: the check holds the job's host side (tables, networks), never more


def is_score(cmd: list[str]) -> bool | None:
    """Whether COMMAND is a `casmi.omni.evaluate score` (`... -m casmi.omni.evaluate [options] score ...`); None when
    it names the module some other way this cannot read (inside a `bash -c` string, a script), so a score there is
    neither checked nor waved through unnoticed."""
    for i in range(len(cmd) - 1):
        if cmd[i : i + 2] == ["-m", "casmi.omni.evaluate"]:
            return "score" in cmd[i + 2 :]
    return None if any("casmi.omni.evaluate" in a or "casmi/omni/evaluate" in a for a in cmd) else False


def precheck(name: str, cmd: list[str], snap: Path, memory_max: str, mib: float, env: dict[str, str]) -> None:
    """A score's `--check` run as the job runs it (the snapshot's code and cwd, the job's environment), with no GPU
    visible, under the project's CPU admission at the job's memory declaration (`mib` of it), capped at
    `CHECK_MEM_CAP` (an mlq job, through cpujob, so it waits for room as any job does). A failure refuses the submit
    with the check's output's tail; a pass prints its plan. A snapshot from before `--check` is not checked."""
    if '"--check"' not in (snap / "src/casmi/models/omni/evaluate.py").read_text() or not (snap / "scripts/host/cpujob").exists():
        print(f"snap_submit: snapshot {snap.name} predates `score --check`; {name} is queued unchecked", file=sys.stderr)
        return
    mem = memory_max if mib <= CHECK_MEM_CAP else f"{CHECK_MEM_CAP}M"
    job = [str(snap / "scripts/host/cpujob"), "--mem", mem, "--threads", "2", "--name", f"check-{name}", "--", *cmd,
           "--check"]
    out = subprocess.run(job, cwd=snap, env=os.environ | env | {"CUDA_VISIBLE_DEVICES": ""}, capture_output=True, text=True)
    lines = (out.stdout + out.stderr).splitlines()
    if out.returncode:
        tail = "\n".join(lines[-25:])
        raise SystemExit(f"snap_submit: {name}'s score check failed (exit {out.returncode}), not queued "
                         f"(--no-check skips it):\n{tail}")
    plan = [x for x in lines if "check passed" in x or " | " in x]
    print("\n".join([f"snap_submit: {name}'s score check passed", *plan]), file=sys.stderr)


def take(opts: list[str], flag: str, default=None):
    """Remove `flag VALUE` or `flag=VALUE` from `opts` (so it isn't passed to mlq) and return VALUE, or `default` if
    absent."""
    for i, o in enumerate(opts):
        if o.startswith(f"{flag}="):
            del opts[i]
            return o.split("=", 1)[1]
        if o == flag:
            if i + 1 == len(opts):
                raise SystemExit(f"snap_submit: {flag} takes a value")
            value = opts[i + 1]
            del opts[i : i + 2]
            return value
    return default


def submit(argv: list[str]) -> None:
    name, limit, rest = argv[0], argv[1], argv[2:]
    split = rest.index("--")
    opts, cmd = rest[:split], rest[split + 1 :]
    memory_max, vram = take(opts, "--memory-max"), take(opts, "--vram")
    if memory_max is None or vram is None:
        raise SystemExit(f"snap_submit: {DECLARE}")
    line = take(opts, "--line", "omni")  # the job is named casmi-LINE-NAME and its usage row LINE/NAME
    compile_threads = take(opts, "--compile-threads")  # fewer workers than the grant; casmi caps more to it
    pool = "" if compile_threads is None else f"export TORCHINDUCTOR_COMPILE_THREADS={int(compile_threads)}; "
    skip_check = "--no-check" in opts
    if skip_check:
        opts.remove("--no-check")
    check = gpuscope()
    # The host's worker limit (scripts/host/casmi_admission.py): more than MAX_WORKERS CPUs needs the lead's OK, which
    # reaches the job as APPROVAL; gpuscope narrows a job without it to MAX_WORKERS whatever mlq grants.
    approved = take(opts, "--lead-approved")
    if (given := take(opts, "--cpus")) is not None:
        try:
            cpus = float(given)
        except ValueError:
            raise SystemExit("snap_submit: --cpus takes a number of CPUs") from None
        if (refused := check.admission.over_limit("--cpus", cpus, approved)) is not None:
            raise SystemExit(f"snap_submit: {refused}")
        opts += ["--cpus", given]
    try:
        check.mib(memory_max), check.vram_gib(vram)
    except argparse.ArgumentTypeError as e:
        raise SystemExit(f"snap_submit: {e}; {DECLARE}") from None
    try:  # gpuscope keeps the admission wait off this limit; one it can't parse it reads back from mlq
        own_limit = ["--time-limit", limit] if check.seconds(limit) else []
    except argparse.ArgumentTypeError:
        own_limit = []
    prune()  # first: what this submit uses is then never pruned under it
    if (given := take(opts, "--snapshot")) is not None:
        snap = SNAP / given
        if not snap.is_dir():
            raise SystemExit(f"no snapshot {snap.name} under {SNAP}")
        os.utime(snap)
    else:
        snap = snapshot()
    record = stamp(snap)
    env = {"PYTHONPATH": str(snap / "src"), "TORCHINDUCTOR_CACHE_DIR": str(compiler_cache()), "PATH": job_path()}
    if approved:
        env[check.admission.APPROVAL] = approved
    scored = is_score(cmd)
    if scored is None and not skip_check:
        raise SystemExit("snap_submit: COMMAND names casmi.omni.evaluate in a form the score check cannot read (a "
                         "`bash -c` string?); run it as `python -m casmi.omni.evaluate score ...`, or pass --no-check")
    if scored and not skip_check:
        precheck(name, cmd, snap, memory_max, check.mib(memory_max), env)
    if "--priority" not in opts:
        opts += ["--priority", "2"]
    # No --max-parallel-runs unless the caller gives one: under controlled admission mlq sizes concurrency from measured
    # headroom, and a fixed N would hold the job until the queue shrinks to N - 1.
    # mlq charges a command never measured its declarations, then its measured peaks; under controlled admission
    # gpuscope steps aside (MLQ_ADMISSION) and these are the job's only admission. --memory is also its cap.
    if (snap / "scripts/host/casmi_admission.py").exists() and "--vram" not in opts:
        opts += ["--vram", f"{vram}G"]
    if "--memory" not in opts:
        opts += ["--memory", memory_max]
    logs = SNAP / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    uid = os.getuid()
    cache = compiler_cache()
    # scripts/host/gpuscope admits the command by its declarations, then puts it in its own scope in mlq-jobs.slice
    # (which caps all GPU jobs' host memory together), named so the host's run-*.scope drop-in can't move it to
    # agents.slice; MemoryHigh reclaims page cache before a kill.
    declare_env = {}
    if "DECLARE_ENV" in ((snap / "scripts/host/gpuscope").read_text() if (snap / "scripts/host/gpuscope").exists()
                         else ""):
        # Through the environment, not argv: the job's argv is mlq's history key, and a rerun under another
        # declaration or LIMIT is then still the command mlq measured, charged its peak rather than the declaration.
        declare, declare_env = [], {"CASMI_GPUSCOPE_MEM": memory_max, "CASMI_GPUSCOPE_VRAM": vram,
                                    **({"CASMI_GPUSCOPE_TIME_LIMIT": limit} if own_limit else {})}
    elif (snap / "scripts/host/casmi_admission.py").exists():
        declare = ["--mem", memory_max, "--vram", vram, *own_limit]
    else:  # a `--snapshot` from before admission: its gpuscope takes --mem only, and the ledger counts it as unseen
        declare = ["--mem", memory_max]
        print(f"snap_submit: snapshot {snap.name} predates GPU admission; its job runs unadmitted", file=sys.stderr)
    scope = [str(snap / "scripts/host/gpuscope"), *declare, "--"]
    run = ['bash', '-c', f'set -o pipefail; {pool}'
           '"$@" 2>&1 | tee -a "$0"', str(logs / f"{name}.log"),
           PYTHON, str(snap / "scripts/chain_sf/rss.py"), f"{line}/{name}", str(SNAP / "rss.jsonl"), "--", *scope, *cmd]
    out = subprocess.run(["mlq", "submit", "--json", "--name", f"casmi-{line}-{name}", "--time-limit", limit,
                          "--cwd", str(snap),
                          *(x for k, v in {**env, **declare_env}.items() for x in ("--env", f"{k}={v}")),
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
