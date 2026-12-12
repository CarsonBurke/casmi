import json
import multiprocessing as mp
import resource
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from casmi.usage import GIB, Scope, Workers, cgroup, process

HELD = 300 * 2**20  # bytes each worker allocates and touches
BUSY = 0.3  # CPU seconds each worker burns

_BARRIER = None


def _init(barrier) -> None:
    global _BARRIER
    _BARRIER = barrier


def _task(_: int) -> dict:
    """Allocate HELD bytes and burn BUSY CPU seconds, holding the memory while the other worker holds its own."""
    held = np.ones(HELD // 8)
    start = time.process_time()
    while time.process_time() - start < BUSY:
        held[::4096] += 1.0
    _BARRIER.wait()  # both workers hold their memory now
    time.sleep(0.5)
    _BARRIER.wait()
    reading = process()
    del held
    return reading


@pytest.fixture(scope="module")
def pooled():
    ctx = mp.get_context("forkserver")
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    before = children.ru_utime + children.ru_stime
    with Scope(interval=0.05) as scope, ctx.Pool(2, _init, (ctx.Barrier(2, timeout=60),)) as pool:
        readings = pool.map(_task, range(2), chunksize=1)
        report = scope.report()
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    return readings, report, children.ru_utime + children.ru_stime - before


def test_worker_readings_count_each_worker(pooled):
    readings, _, children = pooled
    workers = Workers()
    for r in readings:
        workers.add(r)
    got = workers.report()
    assert got["workers"] == 2  # two workers: the barrier lets neither task finish alone
    assert got["cpu_s"] >= 2 * BUSY and got["largest_peak_rss_gb"] >= HELD / GIB
    assert all(r["peak_rss_gb"] >= HELD / GIB for r in readings)
    # The parent's RUSAGE_CHILDREN never waited for them (the forkserver's children): it missed their CPU.
    assert children < BUSY


def test_scope_counts_the_workers(pooled):
    readings, report, _ = pooled
    if report is None:
        pytest.skip("no cgroup v2 accounting here")
    # The cgroup holds the workers: its CPU covers theirs, and both held HELD at once (sampled every 0.05 s).
    assert report["cpu_s"] >= sum(r["cpu_s"] for r in readings) - 0.05
    assert report["anon_peak_gb"] - report["anon_start_gb"] >= 1.9 * HELD / GIB
    assert report["memory_peak_gb"] is None or report["memory_peak_gb"] >= report["anon_peak_gb"] * 0.99


def test_workers_keep_each_workers_last_reading():
    workers = Workers()
    for pid, cpu, rss in ((1, 1.0, 0.5), (2, 2.0, 1.5), (1, 3.0, 0.7)):
        workers.add({"pid": pid, "cpu_s": cpu, "peak_rss_gb": rss})
    assert workers.report() == {"workers": 2, "cpu_s": 5.0, "largest_peak_rss_gb": 1.5}


_ALLOCATE = f"""
import multiprocessing as mp, sys, time
sys.path.insert(0, {str(Path(__file__).parent.parent)!r})
from test_usage import _init, _task
if __name__ == "__main__":
    ctx = mp.get_context("forkserver")
    with ctx.Pool(2, _init, (ctx.Barrier(2, timeout=60),)) as pool:
        pool.map(_task, range(2), chunksize=1)
"""


def test_rss_wrapper_measures_the_scope_systemd_run_makes(tmp_path):
    """`scripts/chain_sf/rss.py` around `systemd-run --scope`: it watches the scope the command moved into (its
    forkserver workers included), not its own cgroup, and keeps the last sample once that scope has gone."""
    command = ["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=2G", sys.executable, "-c", _ALLOCATE]
    if shutil.which("systemd-run") is None or subprocess.run(
            ["systemd-run", "--user", "--scope", "-q", "true"], capture_output=True).returncode != 0:
        pytest.skip("no user systemd scopes here")
    wrapper = Path(__file__).parents[2] / "scripts" / "chain_sf" / "rss.py"
    out = tmp_path / "rss.jsonl"
    subprocess.run([sys.executable, str(wrapper), "test", str(out), "--", *command], check=True)
    record = json.loads(out.read_text())
    scope = record["scope"]
    assert record["exit"] == 0 and scope["dedicated"] and scope["cgroup"].endswith(".scope")
    assert scope["cgroup"] != str(cgroup())
    assert scope["cpu_s"] >= 2 * BUSY and scope["anon_peak_gb"] >= 1.9 * HELD / GIB
    # The command's own process is all RUSAGE_CHILDREN saw: neither worker's memory.
    assert record["largest_waited_rss_gb"] < HELD / GIB


def test_process_peak_is_the_childs_own_after_exec():
    """A child exec'd from a parent holding HELD bytes reports its own small peak, not the parent's (ru_maxrss
    survives execve; VmHWM does not)."""
    held = np.ones(HELD // 8)
    held[::512] += 1.0
    code = "import json; from casmi.usage import process; print(json.dumps(process()))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    del held
    assert json.loads(out)["peak_rss_gb"] < HELD / GIB / 2


def test_an_mlq_attempts_own_scope_is_dedicated_beside_a_sibling(tmp_path, monkeypatch):
    """mlqd makes one scope per attempt, so a process of the job beside the measuring one (the `| tee` of snap_submit's
    log) does not make it shared: 24146 read "SHARED cgroup" for its own tee (2026-11-23)."""
    from casmi.usage import dedicated
    scope = tmp_path / "mlq-77-19157-bee3b5e5.scope"
    scope.mkdir()
    (scope / "cgroup.stat").write_text("nr_descendants 0\nnr_dying_descendants 0\n")
    (scope / "cgroup.procs").write_text("1\n")  # init: neither this process's ancestor-free kin nor its descendant
    monkeypatch.delenv("MLQ_JOB_ID", raising=False)
    assert not dedicated(scope)
    monkeypatch.setenv("MLQ_JOB_ID", "78")
    assert not dedicated(scope)  # another job's scope
    monkeypatch.setenv("MLQ_JOB_ID", "77")
    assert dedicated(scope)
    (scope / "cgroup.stat").write_text("nr_descendants 1\n")
    assert not dedicated(scope)  # a child cgroup's processes are not in cgroup.procs
