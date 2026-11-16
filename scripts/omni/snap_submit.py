"""Queue an mlq job against a frozen copy of this worktree's code, so a queued job tests exactly the code it was
planned against while anyone keeps landing CPU-tested changes in the live tree.

    snap_submit.py NAME LIMIT [--snapshot HASH] [mlq submit options ...] -- COMMAND ...
    snap_submit.py --prune

The code (`FROZEN`: src, tests, scripts, configs, pyproject.toml; caches excluded) is copied to .snap/<hash>/ in
the worktree (gitignored). <hash> is the first 12 hex digits of a SHA-256 over the code's relative paths and
bytes, so an unchanged tree reuses its snapshot. The snapshot also holds `data` and `runs` as links to this
worktree's targets. Modules find them as ROOT / "data" from their own file (ROOT = parents[N]), relative data/ and
runs/ paths resolve, and outputs land where the live tree's would. The snapshots sit outside data/, so those links
make no cycle for anything that walks data/. The job runs with --cwd the snapshot and PYTHONPATH=<snapshot>/src
(ahead of the venv's editable install), so relative paths in COMMAND (tests/..., scripts/...) are the snapshot's.
A comparison chain (A against B, a sweep) passes one `--snapshot HASH` to every member: the first submit prints
it. As `scripts/e2s/submit.sh`: priority 2 unless given, output teed to .snap/logs/NAME.log, wall time and peak
RSS to .snap/rss.jsonl, torch.compile's pool at 2 workers. Every submit is recorded in .snap/jobs.jsonl (job,
hash, time), and prunes first: a snapshot older than `KEEP` that no queued, held or running job of the record
uses is deleted. A first compile in a new snapshot misses inductor's cache (keyed by source path), so expect the
first step's compile to be cold. Run from inside a snapshot (its own scripts/omni/snap_submit.py), this script
still freezes and records against the worktree that holds the snapshot (`TREE`)."""

from __future__ import annotations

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
SKIP = {"__pycache__", ".pytest_cache", ".ruff_cache"}
SNAP = TREE / ".snap"
KEEP = 24 * 3600  # seconds a snapshot no live job uses is kept
LIVE = {"queued", "held", "running"}
PYTHON = "/home/marvin/Documents/repositories/casmi/.venv/bin/python"


def files() -> list[Path]:
    """The code's files, relative to the worktree, in a fixed order."""
    out = []
    for name in FROZEN:
        top = TREE / name
        if top.is_file():
            out.append(Path(name))
            continue
        for dirpath, dirnames, filenames in os.walk(top):
            dirnames[:] = sorted(d for d in dirnames if d not in SKIP)
            out += [Path(dirpath, f).relative_to(TREE) for f in sorted(filenames) if not f.endswith(".pyc")]
    return out


def content_hash(paths: list[Path]) -> str:
    h = hashlib.sha256()
    for p in paths:
        h.update(str(p).encode() + b"\0" + (TREE / p).read_bytes() + b"\0")
    return h.hexdigest()[:12]


def snapshot() -> Path:
    """This tree's snapshot, made if absent (built aside and renamed in, so concurrent submits never see half of
    one)."""
    paths = files()
    dst = SNAP / content_hash(paths)
    if dst.exists():
        os.utime(dst)  # in use again: its age (`prune`) counts from now
        return dst
    SNAP.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(dir=SNAP, prefix=".build-"))
    tmp.chmod(0o755)
    for p in paths:
        (tmp / p).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(TREE / p, tmp / p)
    for name in LINKS:
        (tmp / name).symlink_to((TREE / name).resolve())
    try:
        tmp.rename(dst)
    except OSError:  # another submit made the same snapshot first
        shutil.rmtree(tmp)
    return dst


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
    if "--priority" not in opts:
        opts += ["--priority", "2"]
    logs = SNAP / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    uid = os.getuid()
    run = ['bash', '-c', 'set -o pipefail; export TORCHINDUCTOR_COMPILE_THREADS="${TORCHINDUCTOR_COMPILE_THREADS:-2}"; '
           '"$@" 2>&1 | tee -a "$0"', str(logs / f"{name}.log"),
           PYTHON, str(snap / "scripts/chain_sf/rss.py"), f"omni/{name}", str(SNAP / "rss.jsonl"), "--", *cmd]
    out = subprocess.run(["mlq", "submit", "--json", "--name", f"casmi-omni-{name}", "--time-limit", limit,
                          "--cwd", str(snap), "--env", f"PYTHONPATH={snap / 'src'}",
                          "--env", f"XDG_RUNTIME_DIR=/run/user/{uid}",
                          "--env", f"DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/{uid}/bus", *opts, "--", *run],
                         capture_output=True, text=True, check=True)
    job = json.loads(out.stdout)["id"]
    with open(SNAP / "jobs.jsonl", "a") as f:
        f.write(json.dumps({"job": job, "hash": snap.name, "name": name, "time": time.time()}) + "\n")
    print(json.dumps({"job": job, "snapshot": snap.name, "cwd": str(snap), "log": str(logs / f"{name}.log")}))


if __name__ == "__main__":
    if sys.argv[1:] == ["--prune"]:
        print(json.dumps({"pruned": prune()}))
    elif len(sys.argv) < 4 or "--" not in sys.argv:
        raise SystemExit(__doc__)
    else:
        submit(sys.argv[1:])
