"""The lead's standing audit, one command: where the host CPU is going, and what work is stranded off main.

    python scripts/host/lead_audit.py            # both sections
    python scripts/host/lead_audit.py cpu        # CPU by worktree and root job, against the host's load
    python scripts/host/lead_audit.py branches   # per branch: commits not in main, commits of main it lacks, dirty files
    python scripts/host/lead_audit.py admission  # cpujob's jobs: declared memory against use now; the queue

Run it every lead cycle (AGENTS.md, "Lead"). CPU: every casmi job using more than a core should be one whose price
(CPU-s against its analytic minimum) the lead has seen; anything else is a question to its owner. Branches: an
established result or speedup that sits off main is a defect, as is a worktree far behind main's fixes. Admission:
cpujob admits by declaration, so a job holding a large declaration at a small fraction of it for long (over-declared,
or blocked on a lock or the network after admission) idles the pool for everyone waiting; ask its owner.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
HOME_REPOS = str(REPO.parent) + "/"


def _ps() -> dict[int, tuple[int, float, str]]:
    out = subprocess.run(["ps", "-eo", "pid=,ppid=,pcpu=,args="], capture_output=True, text=True, check=True).stdout
    procs = {}
    for line in out.splitlines():
        pid, ppid, pcpu, args = line.split(None, 3)
        procs[int(pid)] = (int(ppid), float(pcpu), args)
    return procs


def _cwd(pid: int) -> str:
    try:
        return os.readlink(f"/proc/{pid}/cwd")
    except OSError:
        return "?"


def _job(pid: int, procs: dict) -> tuple[int, str]:
    """The process a pool worker belongs to: the nearest ancestor that isn't a forkserver, resource tracker or
    compile worker (those are plumbing, the job is their parent)."""
    plumbing = ("multiprocessing.forkserver", "multiprocessing.resource_tracker", "compile_worker")
    while pid in procs and any(p in procs[pid][2] for p in plumbing):
        pid = procs[pid][0]
    return pid, procs.get(pid, (0, 0.0, "?"))[2]


def cpu() -> None:
    load = os.getloadavg()
    procs = _ps()
    by_tree: dict[str, float] = defaultdict(float)
    by_job: dict[tuple[str, int, str], float] = defaultdict(float)
    other = 0.0
    for pid, (_, pcpu, _) in procs.items():
        if pcpu < 1:
            continue
        cwd = _cwd(pid)
        if not cwd.startswith(str(REPO)):
            other += pcpu
            continue
        rel = cwd[len(str(REPO)):].lstrip("/")
        tree = rel.split("/")[1] if rel.startswith(".worktrees/") else (rel.split("/")[2] if rel.startswith("data/tmp/") else "main")
        jpid, jargs = _job(pid, procs)
        by_tree[tree] += pcpu
        by_job[(tree, jpid, jargs[:110])] += pcpu
    total = sum(by_tree.values())
    print(f"load {load[0]:.0f}/{load[1]:.0f}/{load[2]:.0f} on {os.cpu_count()} cores; casmi {total / 100:.1f} cores, "
          f"everything else {other / 100:.1f} cores (ps %CPU, lifetime-averaged per process)")
    for tree, c in sorted(by_tree.items(), key=lambda kv: -kv[1]):
        print(f"  {c / 100:5.1f}  {tree}")
    print("jobs over half a core:")
    for (tree, jpid, jargs), c in sorted(by_job.items(), key=lambda kv: -kv[1]):
        if c >= 50:
            print(f"  {c / 100:5.1f}  {tree:<14} {jpid:>8}  {jargs}")


def _git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True).stdout.strip()


def branches() -> None:
    trees = {}
    for block in _git("worktree", "list", "--porcelain").split("\n\n"):
        fields = dict(line.split(" ", 1) for line in block.splitlines() if " " in line)
        if "branch" in fields:
            trees[fields["branch"].removeprefix("refs/heads/")] = fields["worktree"]
    rows = []
    for branch in _git("for-each-ref", "--format=%(refname:short)", "refs/heads").splitlines():
        if branch == "main":
            continue
        ahead = int(_git("rev-list", "--count", "--no-merges", f"main..{branch}") or 0)
        behind = int(_git("rev-list", "--count", f"{branch}..main") or 0)
        last = _git("log", "-1", "--format=%cr", branch)
        tree = trees.get(branch)
        dirty = 0
        if tree and Path(tree).exists():
            status = subprocess.run(["git", "-C", tree, "status", "--porcelain", "--untracked-files=no"],
                                    capture_output=True, text=True).stdout
            dirty = len(status.splitlines())
        if ahead or dirty or tree:
            rows.append((ahead, behind, dirty, branch, last, tree is not None))
    print("branch: commits not in main / main commits it lacks / dirty tracked files / last commit")
    for ahead, behind, dirty, branch, last, has_tree in sorted(rows, key=lambda r: (-r[0], -r[2])):
        flag = "" if has_tree else "  (no worktree)"
        print(f"  {ahead:4d} ahead {behind:4d} behind {dirty:3d} dirty  {branch:<24} {last}{flag}")
    print("Unmerged perf, accuracy or bug-fix commits are the lead's to merge or reject; "
          "`git log main..BRANCH --oneline --no-merges` lists them.")


def admission() -> None:
    uid = os.getuid()
    try:
        state = json.loads(Path(f"/run/user/{uid}/casmi-cpujob/ledger.json").read_text())
    except (OSError, ValueError):
        print("cpujob ledger unreadable")
        return
    slice_ = Path(f"/sys/fs/cgroup/user.slice/user-{uid}.slice/user@{uid}.service/agents.slice/agents-casmi.slice")
    scopes = {}
    for d in slice_.glob("cpujob-*.scope"):
        try:
            stat = dict(line.split() for line in (d / "memory.stat").read_text().splitlines())
            scopes[d.name] = int(stat["anon"]) / 2**30
        except (OSError, ValueError, KeyError):
            continue
    now, running, waiting = time.time(), state.get("running", {}), state.get("waiting", {})
    held = sum(j["mem"] for j in running.values())
    used = 0.0
    print(f"cpujob: {len(running)} admitted ({held:.1f} GB declared), {len(waiting)} waiting "
          f"({sum(j['mem'] for j in waiting.values()):.0f} GB declared)")
    for j in sorted(running.values(), key=lambda j: -j["mem"]):
        # The unit is cpujob-<name>-<6 hex>; a name shared by two running jobs reads the larger.
        anon = max((a for u, a in scopes.items() if u.rsplit("-", 1)[0] == f"cpujob-{j['name']}"), default=None)
        used += anon or 0.0
        mins = (now - j["since"]) / 60
        flag = "  <- idle declaration?" if anon is not None and mins > 10 and anon < 0.25 * j["mem"] else ""
        print(f"  {j['name']:<32} {j.get('pool') or 'main':<5} {j['mem']:5.1f} GB declared, "
              f"{'?' if anon is None else f'{anon:.2f}'} GB anon now, {mins:4.0f} min since queued{flag}")
    print(f"  anon in use {used:.1f} of {held:.1f} GB held")
    for _, j in sorted(waiting.items()):  # tickets count up: oldest first, the order they are admitted in
        minutes = "" if j.get("minutes") is None else f", --minutes {j['minutes']:g}"
        print(f"  {j['name']:<32} wait  {j['mem']:5.1f} GB declared, {j['threads']} threads{minutes}, pid {j['pid']}, "
              f"{(now - j['since']) / 60:4.0f} min since queued")


if __name__ == "__main__":
    which = sys.argv[1:] or ["cpu", "admission", "branches"]
    for name in which:
        {"cpu": cpu, "admission": admission, "branches": branches}[name]()
        print()
