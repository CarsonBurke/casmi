"""The persistent compile cache's use stamps and LRU prune (`casmi.compile_cache`), on a fake cache directory."""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

from casmi import compile_cache as cc


def put(base: Path, rel: str, size: int, age_h: float) -> Path:
    """A file of `size` bytes at `base/rel`, and its entry (`cc.entry`) last used `age_h` hours ago."""
    p = base / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(os.urandom(size))
    parts = Path(rel).parts
    top = base.joinpath(*parts[: cc.entry(parts)])
    t = time.time() - age_h * 3600
    for q in (p, top):
        os.utime(q, (t, t))
    return top


@pytest.mark.parametrize(("rel", "want"), [
    ("fxgraph/ab/fabkey/entry0", "fxgraph/ab/fabkey"),
    ("triton/0/HASH/kernel.cubin", "triton/0/HASH"),
    ("aotautograd/akey/entry", "aotautograd/akey"),
    ("b3/cb3kernel.py", "b3/cb3kernel.py"),
    ("b3/297b.best_config", "b3/297b.best_config"),
    ("precompiled_headers/c56.h.gch", "precompiled_headers/c56.h.gch"),
    ("tmpabc123/x.py", "tmpabc123"),
    ("locks/c2.lock", None),
    ("cache/3e47", None),
    (".pruned", None),
])
def test_each_cache_file_belongs_to_the_entry_a_hit_reads(rel, want):
    parts = Path(rel).parts
    n = cc.entry(parts)
    assert (str(Path(*parts[:n])) if n and len(parts) >= n else None) == want


def test_prune_deletes_the_least_recently_used_down_to_the_budget_and_spares_recent_use(tmp_path):
    old = put(tmp_path, "fxgraph/ab/fold/e", 40_000, 100)
    mid = put(tmp_path, "triton/0/MID/k.cubin", 40_000, 50)
    new = put(tmp_path, "aotautograd/anew/e", 40_000, 30)
    recent = put(tmp_path, "b3/crecent.py", 400_000, 2)  # over the budget alone, but used within `keep`
    lock = tmp_path / "locks" / "x.lock"
    lock.parent.mkdir()
    lock.write_text("")
    os.utime(lock, (0, 0))
    found = {p for _, _, p in cc.entries(tmp_path)}
    assert found == {str(p) for p in (old, mid, new, recent)}
    sizes = {p: b for _, b, p in cc.entries(tmp_path)}
    budget = sum(sizes.values()) - sizes[str(old)] - 1  # one entry too many: the oldest goes, then the next
    dry = cc.prune(tmp_path, budget, keep=24 * 3600, dry_run=True)
    assert dry["deleted"] == 2 and old.exists() and mid.exists()
    report = cc.prune(tmp_path, budget, keep=24 * 3600)
    assert report["deleted"] == 2 and not old.exists() and not mid.exists() and new.exists()
    report = cc.prune(tmp_path, 0, keep=24 * 3600)  # nothing left but recent use stays
    assert report["deleted"] == 1 and not new.exists() and recent.exists() and lock.exists()
    assert report["after_gib"] == report["recent_gib"]


@pytest.fixture
def tracked(tmp_path, monkeypatch):
    """The process's hook (`casmi` installs it on import) pointed at a fake cache under `tmp_path`, its stamps and
    prune offers fresh."""
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(cc, "_stamped", set())
    monkeypatch.setattr(cc, "_checked", set())
    offers = []
    monkeypatch.setattr(cc, "maybe_prune", lambda base=None, every=cc.EVERY: offers.append(base) or False)
    cc.track()  # idempotent: one hook a process
    return offers


def test_the_root_is_inductors(tmp_path, monkeypatch):
    from torch._inductor.runtime.cache_dir_utils import cache_dir

    monkeypatch.delenv("TORCHINDUCTOR_CACHE_DIR", raising=False)
    monkeypatch.setattr(cc.tempfile, "tempdir", str(tmp_path))
    cc._default_root.cache_clear()
    try:
        want = cc.root()
        assert str(want) == cache_dir()  # sets the variable, as Inductor does on its first compile
        assert cc.root() == want
    finally:
        cc._default_root.cache_clear()


def test_a_use_stamps_its_entry(tmp_path, tracked):
    """Reading any file of an entry, or listing an entry (a Triton bundle hit, before native code loads its
    kernels), renews the entry's mtime once a process, so `prune` orders by use; files outside every entry, and
    outside the cache, are left alone; the first use offers a prune."""
    entry = put(tmp_path, "fxgraph/ab/fkey/e", 10, 72)
    kernel = put(tmp_path, "triton/0/HASH/k.cubin", 10, 72)
    stale = put(tmp_path, "triton/0/OTHER/k", 10, 72)
    cc._stamped.clear()  # `put`'s own writes were uses
    before = entry.stat().st_mtime
    (entry / "e").read_bytes()
    os.listdir(kernel)
    assert entry.stat().st_mtime > before + 70 * 3600 and time.time() - kernel.stat().st_mtime < 3600
    assert time.time() - stale.stat().st_mtime > 70 * 3600
    assert cc._stamped == {str(entry), str(kernel)} and tracked == [tmp_path]


def test_a_housekeeping_failure_never_fails_the_open(tmp_path, monkeypatch, tracked):
    def broken(*a, **k):
        raise PermissionError("read-only cache")

    monkeypatch.setattr(cc, "maybe_prune", broken)
    entry = put(tmp_path, "aotautograd/akey/e", 10, 72)
    cc._stamped.clear()
    assert (entry / "e").read_bytes()
    assert cc._stamped == {str(entry)}


def test_prune_spares_an_entry_used_since_its_scan(tmp_path, monkeypatch):
    old = put(tmp_path, "fxgraph/ab/fold/e", 40_000, 100)
    used = put(tmp_path, "fxgraph/cd/fused/e", 40_000, 90)
    scan = cc.entries

    def scan_then_use(base):
        found = scan(base)
        os.utime(used)  # a job's hit between the scan and the delete
        return found

    monkeypatch.setattr(cc, "entries", scan_then_use)
    report = cc.prune(tmp_path, 0, keep=24 * 3600)
    assert report["deleted"] == 1 and not old.exists() and used.exists()
    assert not [p for p in tmp_path.iterdir() if p.name.startswith(".trash-")]


def test_a_prune_starts_once_a_period(tmp_path, monkeypatch):
    started = []
    monkeypatch.setattr(cc.subprocess, "Popen", lambda cmd, **kw: started.append(cmd))
    assert cc.maybe_prune(tmp_path, every=3600)
    assert not cc.maybe_prune(tmp_path, every=3600)
    t = time.time() - 7200
    os.utime(tmp_path / cc.STAMP, (t, t))
    assert cc.maybe_prune(tmp_path, every=3600)
    assert len(started) == 2 and started[0][-3:] == [cc.__file__, "--root", str(tmp_path)]


@pytest.mark.parametrize(("cpus", "mlq", "want"), [
    ({0, 1, 2, 3}, None, 4),  # the affinity alone: Kaggle's 4, a cpuset
    (set(range(24)), "2.5", 2),  # mlq's fractional grant is a quota over a wider cpuset
    (set(range(24)), "0.5", 1),  # at least one
    ({0, 1}, "8", 2),  # the cpuset bounds a larger declaration
    (set(range(6)), "junk", 6),  # an unreadable value is no grant
])
def test_the_grant_is_the_tighter_of_affinity_and_mlqs(monkeypatch, cpus, mlq, want):
    monkeypatch.setattr(cc.os, "sched_getaffinity", lambda pid: cpus)
    monkeypatch.setenv("CASMI_THREADS", "1")  # a native pool's size, not a grant
    if mlq is None:
        monkeypatch.delenv("MLQ_CPUS", raising=False)
    else:
        monkeypatch.setenv("MLQ_CPUS", mlq)
    assert cc.grant() == want


@pytest.mark.parametrize(("asked", "want"), [(None, 4), ("", 4), ("1", 1), ("2", 2), ("8", 4), ("0", 4), ("x", 4)])
def test_the_compile_pool_is_the_grant_or_fewer_where_asked(monkeypatch, asked, want):
    import torch._inductor.config as config

    monkeypatch.setattr(cc, "grant", lambda: 4)
    monkeypatch.setattr(config, "compile_threads", 17)
    if asked is None:
        monkeypatch.delenv("TORCHINDUCTOR_COMPILE_THREADS", raising=False)
    else:
        monkeypatch.setenv("TORCHINDUCTOR_COMPILE_THREADS", asked)
    assert cc.size_compile_pool() == want
    assert os.environ["TORCHINDUCTOR_COMPILE_THREADS"] == str(want) and config.compile_threads == want


@pytest.mark.parametrize("torch_first", [False, True])
def test_importing_casmi_sizes_inductors_pool_to_mlqs_grant(torch_first):
    """In a fresh interpreter, whichever of torch and casmi imports first: a job mlq granted 3 CPUs (and the pools
    sized 8, as the venv's casmi_threads.pth does outside mlq; native pools at 1, as in the tests) compiles with 3
    workers, and its children inherit 3: or fewer, where the runner's own cpuset (a cpujob's --threads 2) is smaller,
    since the grant is at most the affinity and a child cannot widen its cgroup's cpuset."""
    import subprocess
    import sys

    imports = "import torch._inductor.config as c; import casmi" if torch_first else "import casmi; import torch._inductor.config as c"
    code = f"{imports}; import os; print(c.compile_threads, os.environ['TORCHINDUCTOR_COMPILE_THREADS'])"
    env = os.environ | {"MLQ_CPUS": "3", "TORCHINDUCTOR_COMPILE_THREADS": "8", "CASMI_THREADS": "1"}
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    want = str(min(3, len(os.sched_getaffinity(0))))
    assert out.stdout.split() == [want, want]


@pytest.mark.parametrize(("asked", "most", "approved", "want"), [
    (8, None, False, 4),  # the grant bounds an explicit --workers 8
    (2, None, False, 2),
    (6, 2, False, 2),  # an omni.serve: 2 without the lead's approval
    (6, 2, True, 4),  # approved: the grant still bounds it
    (0, None, False, 1),
])
def test_a_pool_is_at_most_the_grant_and_the_unapproved_limit(monkeypatch, capsys, asked, most, approved, want):
    monkeypatch.setattr(cc, "grant", lambda: 4)
    monkeypatch.setenv("MLQ_JOB_ID", "7")
    if approved:
        monkeypatch.setenv(cc.APPROVAL, "lead ok")
    else:
        monkeypatch.delenv(cc.APPROVAL, raising=False)
    assert cc.pool_size(asked, most) == want
    assert ("workers asked" in capsys.readouterr().err) == (want < asked)



def test_outside_mlq_a_pool_is_bounded_by_the_grant_only(monkeypatch):
    """Kaggle runs omni.serve --workers 4 on its own 4 CPUs: the host's serve limit is not its."""
    monkeypatch.setattr(cc, "grant", lambda: 4)
    monkeypatch.delenv("MLQ_JOB_ID", raising=False)
    monkeypatch.delenv(cc.APPROVAL, raising=False)
    assert cc.pool_size(4, most=cc.SERVE_WORKERS) == 4


def test_the_audit_hook_stays_quiet_through_interpreter_shutdown():
    """The hook outlives its module: a path event raised while modules are torn down (here a finaliser that lists a
    directory as this module's globals are cleared) once raised from the hook ("argument of type 'NoneType' is not
    iterable", 14 times a suite), so the hook stands down once the interpreter is finalizing."""
    import subprocess
    import sys

    code = ("import os\nimport casmi.compile_cache as m\nclass D:\n    def __del__(self, _ls=os.listdir):\n"
            "        _ls('/')\nm._zz_keep = D()\n")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stderr == ""
