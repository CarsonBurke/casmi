"""scripts/host/capwatch: only a casmi job whose anon fills its own memory.max under sustained full pressure is due.
A job held at mlqd's lowered memory.high, one churning page cache at its cap, a transient, or another project's job
must never be."""
import json
import sqlite3
from importlib.machinery import SourceFileLoader
from importlib.util import module_from_spec, spec_from_loader
from pathlib import Path

_PATH = Path(__file__).resolve().parents[2] / "scripts/host/capwatch"
_spec = spec_from_loader("capwatch", SourceFileLoader("capwatch", str(_PATH)))
cw = module_from_spec(_spec)
_spec.loader.exec_module(cw)
G = 2 ** 30


def _scope(root: Path, slice_: str, name: str, *, current, cap, anon, file=0, full=0.0, high="max"):
    d = root / slice_ / name
    d.mkdir(parents=True)
    (d / "memory.current").write_text(f"{current}\n")
    (d / "memory.max").write_text(f"{cap}\n")
    (d / "memory.high").write_text(f"{high}\n")
    (d / "memory.stat").write_text(f"anon {anon}\nfile {file}\nshmem 0\n")
    (d / "memory.events").write_text("low 0\nhigh 5\nmax 1\noom 0\noom_kill 0\n")
    (d / "memory.pressure").write_text(f"some avg10={full:.2f} avg60=0.00 avg300=0.00 total=1\n"
                                       f"full avg10={full:.2f} avg60=0.00 avg300=0.00 total=1\n")


def test_only_anon_at_its_own_cap_under_full_pressure_thrashes(tmp_path):
    _scope(tmp_path, "mlqueue.slice", "mlq-1-10-aa.scope", current=int(2.84 * G), cap=3 * G, anon=int(2.8 * G), full=65,
           high=int(2.85 * G))  # reclaim holds it just under the memory.high mlqd sets at 0.95 of its cap
    _scope(tmp_path, "mlqueue.slice", "mlq-2-11-bb.scope", current=int(1.24 * G), cap=3 * G, anon=int(1.2 * G),
           full=65, high=int(1.28 * G))  # throttled at mlqd's lowered memory.high: the queue's shortage
    _scope(tmp_path, "mlqueue.slice", "mlq-3-12-cc.scope", current=int(5.9 * G), cap=6 * G, anon=1 * G,
           file=int(4.9 * G), full=70)  # page-cache churn of an mmapped store
    _scope(tmp_path, "mlq.slice/mlq-jobs.slice", "casmi-gpu-4-13.scope", current=int(7.9 * G), cap=8 * G,
           anon=int(7.5 * G), full=20)  # at its cap but not stalled
    _scope(tmp_path, "mlqueue.slice", "mlq-5-14-dd.scope", current=G, cap="max", anon=G, full=90)  # no cap
    rs = {r.job: r for r in cw.readings(tmp_path)}
    assert set(rs) == {1, 2, 3, 4}
    assert [j for j, r in sorted(rs.items()) if r.thrashing()] == [1]


def test_due_only_after_a_sustained_unbroken_run():
    hot = cw.Reading(job=1, unit="u", current=3 * G, max=3 * G, anon=3 * G, full=90)
    cool = cw.Reading(job=1, unit="u", current=3 * G, max=3 * G, anon=3 * G, full=5)
    w = cw.Watch()
    assert w.due(0, [hot]) == [] and w.due(cw.SUSTAIN_S - 1, [hot]) == []
    assert w.due(cw.SUSTAIN_S, [cool]) == []  # a break restarts the clock
    assert w.due(cw.SUSTAIN_S + 1, [hot]) == []
    assert w.due(2 * cw.SUSTAIN_S + 1, [hot]) == [hot]
    w.done.add("u")
    assert w.due(3 * cw.SUSTAIN_S, [hot]) == []  # acted on once


def test_only_this_repositorys_jobs(tmp_path):
    db = tmp_path / "mlq.db"
    with sqlite3.connect(db) as c:
        c.execute("create table jobs (id integer primary key, context text, cwd text)")
        c.execute("insert into jobs values (1, ?, '/x')", (json.dumps({"repository": "/repo/casmi"}),))
        c.execute("insert into jobs values (2, ?, '/y')", (json.dumps({"repository": "/repo/other"}),))
        c.execute("insert into jobs values (3, NULL, '/repo/casmi')")
        c.execute("insert into jobs values (4, 'null', '/repo/casmi')")  # older jobs' context is the JSON text null
    assert cw.ours(1, db, "/repo/casmi")
    assert not cw.ours(2, db, "/repo/casmi") and not cw.ours(3, db, "/repo/casmi") and not cw.ours(9, db, "/repo/casmi")
    assert cw.ours(4, db, "/repo/casmi") is False
    assert cw.ours(1, tmp_path / "missing" / "mlq.db", "/repo/casmi") is None  # unreadable: ask again


def test_a_failed_cancel_is_retried_and_logged(tmp_path, monkeypatch):
    monkeypatch.setattr(cw, "LOG", tmp_path / "capwatch.jsonl")
    r = cw.Reading(job=7, unit="u", current=3 * G, max=3 * G, anon=3 * G, full=90)

    def run(cmd, **kw):
        raise FileNotFoundError("mlq")

    monkeypatch.setattr(cw.subprocess, "run", run)
    assert cw.act(r, cancel=True) is False
    assert "FileNotFoundError" in json.loads((tmp_path / "capwatch.jsonl").read_text())["cancel_error"]
    assert cw.act(r, cancel=False) is True  # report only: done


def _reading(job=1, unit=None, *, current=G, cap=4 * G, refault=0, own=True):
    """`own`: it reclaims at its own limit as often as it refaults (else the host's reclaim took its pages)."""
    return cw.Reading(job=job, unit=unit or f"mlq-{job}-1-aa.scope", current=current, max=cap, anon=G // 2,
                      full=0.0, refault=refault, reclaims=refault if own else 0, path=Path(f"/nonexistent/{job}"))


def _run(guard, t, host, rs, mine=lambda job: True, gpu=lambda job: False):
    return [(a, getattr(x, "job", x)) for a, x, _ in guard.step(t, host, rs, mine, gpu)]


PAGES_PER_S = 200 * 2 ** 20 // cw.PAGE  # 200 MiB/s of refault reads, past DRIVE_MIN
HOT, CALM = cw.Host(io_full=40.0, mem_some=30.0), cw.Host(io_full=3.0, mem_some=20.0)


def test_host_pressure_is_read_from_psi(tmp_path):
    (tmp_path / "io").write_text("some avg10=69.00 avg60=1 avg300=1 total=1\nfull avg10=25.50 avg60=1 avg300=1 total=1\n")
    (tmp_path / "memory").write_text("some avg10=12.00 avg60=1 avg300=1 total=1\nfull avg10=9.00 avg60=1 avg300=1 "
                                     "total=1\n")
    host = cw.read_host(tmp_path)
    assert (host.io_full, host.mem_some) == (25.5, 12.0) and host.pressured()
    assert not cw.Host(io_full=4.0, mem_some=29.0).pressured()  # the host's idle: redact's swap, 3-4% io full
    assert cw.read_host(tmp_path / "missing") is None


def test_the_job_refaulting_at_its_cap_while_the_host_is_pressured_is_cancelled_then_a_cooldown(tmp_path):
    """23741 and 23793 refaulted at their caps (4142 and 16055 reclaims) while the host sat at io some 69%."""
    g = cw.Guard()
    at_cap = lambda t, job=1: _reading(job, current=int(3.8 * G), refault=int(t * PAGES_PER_S))
    small = lambda t: _reading(2, current=G, refault=int(t * PAGES_PER_S // 10))  # 20 MiB/s: no driver
    for t in range(0, int(cw.HOST_SUSTAIN_S), 5):
        assert _run(g, t, HOT, [at_cap(t), small(t)]) == []  # not yet sustained
    t = cw.HOST_SUSTAIN_S
    assert _run(g, t, HOT, [at_cap(t), small(t)]) == [("cancel", 1)]
    g.cancelled(t, at_cap(t).unit)
    t2 = t + cw.COOLDOWN_S
    for u in range(int(t) + 5, int(t2), 5):
        assert _run(g, u, HOT, [at_cap(u, job=3)]) == []  # COOLDOWN_S: PSI has to show the effect first
    assert _run(g, t2, HOT, [at_cap(t2, job=3)]) == [("cancel", 3)]


def test_a_driver_below_its_cap_is_frozen_then_thawed_and_rests_before_another_freeze():
    g = cw.Guard()
    grow = lambda t: _reading(5, current=G + int(t * 16 * 2 ** 20), refault=int(t * PAGES_PER_S))
    for t in range(0, int(cw.HOST_SUSTAIN_S), 5):
        _run(g, t, HOT, [grow(t)])
    t = cw.HOST_SUSTAIN_S
    assert _run(g, t, HOT, [grow(t)]) == [("freeze", 5)]
    g.frozen_now(t, grow(t))
    assert _run(g, t + 5, HOT, [grow(t + 5)]) == []  # one frozen at a time, for FREEZE_S
    t2 = t + cw.FREEZE_S
    assert _run(g, t2, HOT, [grow(t2)]) == [("thaw", grow(t2).unit)]
    g.thawed_now(t2, grow(t2).unit)
    assert _run(g, t2 + 5, HOT, [grow(t2 + 5)]) == []  # it runs FREEZE_S before it can be frozen again
    assert _run(g, t2 + cw.FREEZE_S, HOT, [grow(t2 + cw.FREEZE_S)]) == [("freeze", 5)]


def test_a_frozen_job_is_thawed_as_soon_as_the_host_calms_and_others_jobs_are_never_touched():
    g = cw.Guard()
    r = lambda t, job, k=1.0: _reading(job, refault=int(t * k * PAGES_PER_S))
    mine = lambda job: job != 7
    for t in range(0, int(cw.HOST_SUSTAIN_S), 5):
        assert _run(g, t, HOT, [r(t, 6, 2), r(t, 7)], mine) == []
    t = cw.HOST_SUSTAIN_S
    assert _run(g, t, HOT, [r(t, 6, 2), r(t, 7)], mine) == [("freeze", 6)]  # 7 drives too, but is another's
    g.frozen_now(t, r(t, 6, 2))
    assert _run(g, t + 5, CALM, [r(t + 5, 6, 2)], mine) == [("thaw", r(t, 6).unit)]
    g2 = cw.Guard()
    assert all(_run(g2, t, CALM, [r(t, 6)]) == [] for t in range(0, 120, 5))  # a calm host: nothing, however fast


def test_freezes_are_written_remembered_and_thawed_by_the_next_start(tmp_path, monkeypatch):
    monkeypatch.setattr(cw, "LOG", tmp_path / "capwatch.jsonl")
    monkeypatch.setattr(cw, "FROZEN", tmp_path / "frozen.json")
    scope = tmp_path / "mlq-5-1-aa.scope"
    scope.mkdir()
    (scope / "cgroup.freeze").write_text("0")
    g = cw.Guard()
    r = lambda t: cw.Reading(job=5, unit=scope.name, current=G, max=4 * G, anon=G, full=0.0,
                             refault=int(t * PAGES_PER_S), reclaims=t, path=scope)
    for t in range(0, int(cw.HOST_SUSTAIN_S) + 1, 5):
        cw.host_pass(g, t, HOT, [r(t)], lambda job: True, cancel=True)
    assert (scope / "cgroup.freeze").read_text() == "1"
    assert json.loads(cw.FROZEN.read_text()) == {scope.name: str(scope)}
    assert cw.thaw_left() == [scope.name]  # as a restarted capwatch does after a kill
    assert (scope / "cgroup.freeze").read_text() == "0" and not cw.FROZEN.exists()
    actions = [json.loads(line)["action"] for line in cw.LOG.read_text().splitlines()]
    assert actions == ["freeze"]


def test_readings_carry_the_refault_counters(tmp_path):
    _scope(tmp_path, "mlqueue.slice", "mlq-1-10-aa.scope", current=G, cap=3 * G, anon=G)
    d = tmp_path / "mlqueue.slice/mlq-1-10-aa.scope"
    (d / "memory.stat").write_text("anon 1\nfile 2\nshmem 0\nworkingset_refault_anon 3\nworkingset_refault_file 40\n")
    (r,) = cw.readings(tmp_path)
    assert r.refault == 43 and r.reclaims == 6 and r.path == d


def test_a_gpu_job_below_its_cap_is_never_frozen_and_is_cancelled_only_after_its_grace():
    """Freezing a GPU job mid-step would hold the card and break NCCL and CUDA-graph timing."""
    g = cw.Guard()
    r = lambda t: _reading(8, refault=int(t * PAGES_PER_S))
    gpu = lambda job: job == 8
    t = 0
    while t < cw.HOST_SUSTAIN_S + cw.GPU_GRACE_S:
        assert _run(g, t, HOT, [r(t)], gpu=gpu) == []
        t += 5
    assert _run(g, t, HOT, [r(t)], gpu=gpu) == [("cancel", 8)]
    g2 = cw.Guard()  # a calm spell restarts its grace
    for t in range(0, 100, 5):
        _run(g2, t, HOT, [r(t)], gpu=gpu)
    _run(g2, 100, CALM, [r(100)], gpu=gpu)
    assert g2.gpu_top is None


def test_an_unreadable_record_counts_as_a_gpu_job(tmp_path):
    db = tmp_path / "mlq.db"
    with sqlite3.connect(db) as c:
        c.execute("create table jobs (id integer primary key, vram_bytes integer)")
        c.execute("insert into jobs values (1, 0), (2, 8589934592), (3, NULL)")
    assert [cw.declares_vram(j, db) for j in (1, 2, 3, 9)] == [False, True, False, True]
    assert cw.declares_vram(1, tmp_path / "missing" / "mlq.db")


def test_a_victim_of_the_hosts_reclaim_and_a_job_behind_another_projects_are_left_alone():
    """Refaults without reclaim at the job's own limit are the host's doing (redact's swapped desktop drives memory
    some past 50 by itself); and when another project's job drives the most, no casmi job pays for it."""
    g = cw.Guard()
    for t in range(0, 90, 5):
        assert _run(g, t, HOT, [_reading(1, current=int(3.8 * G), refault=int(t * 3 * PAGES_PER_S), own=False)]) == []
    g = cw.Guard()
    for t in range(0, 90, 5):
        assert _run(g, t, HOT, [_reading(1, refault=int(t * PAGES_PER_S)), _reading(2, refault=int(t * 3 * PAGES_PER_S))],
                    mine=lambda job: job == 1) == []
